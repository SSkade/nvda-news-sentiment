"""
Sentiment scoring with three HuggingFace finance-tuned models.

Each model produces a continuous score in [-1, +1] computed as
P(positive) - P(negative) over its softmax outputs. Neutral probability
is implicit in the score's distance from the extremes, which is more
informative than discarding neutral predictions.

The information coefficient (IC) of each model — Pearson correlation
between the score and the next-bar return — is reported so the caller
can pick the most predictive model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


MODEL_REGISTRY: dict[str, str] = {
    "finbert":        "ProsusAI/finbert",
    "financialbert":  "ahmedrachid/FinancialBERT-Sentiment-Analysis",
    "distilroberta":  "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
}


@dataclass
class LoadedModel:
    name: str
    hf_id: str
    tokenizer: AutoTokenizer
    model: AutoModelForSequenceClassification
    label_map: dict[int, str]      # idx -> "positive" / "negative" / "neutral"


def _build_label_map(model: AutoModelForSequenceClassification) -> dict[int, str]:
    raw = model.config.id2label
    out = {}
    for idx, lbl in raw.items():
        l = str(lbl).lower()
        if "pos" in l:
            out[int(idx)] = "positive"
        elif "neg" in l:
            out[int(idx)] = "negative"
        else:
            out[int(idx)] = "neutral"
    return out


def load_models(names: list[str], device: str | None = None) -> list[LoadedModel]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    loaded: list[LoadedModel] = []
    for name in names:
        if name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {name}. Options: {list(MODEL_REGISTRY)}")
        hf_id = MODEL_REGISTRY[name]
        tok = AutoTokenizer.from_pretrained(hf_id)
        mdl = AutoModelForSequenceClassification.from_pretrained(hf_id).to(device).eval()
        loaded.append(
            LoadedModel(
                name=name,
                hf_id=hf_id,
                tokenizer=tok,
                model=mdl,
                label_map=_build_label_map(mdl),
            )
        )
    return loaded


def _build_texts(news: pd.DataFrame) -> list[str]:
    head = news["headline"].fillna("").astype(str)
    summ = news["summary"].fillna("").astype(str)
    return [
        (h + ". " + s).strip().strip(".") if s else h
        for h, s in zip(head, summ)
    ]


@torch.no_grad()
def _score_texts(loaded: LoadedModel, texts: list[str], batch_size: int = 32) -> np.ndarray:
    device = next(loaded.model.parameters()).device
    scores = np.empty(len(texts), dtype=np.float32)

    pos_idx = [i for i, l in loaded.label_map.items() if l == "positive"]
    neg_idx = [i for i, l in loaded.label_map.items() if l == "negative"]
    if not pos_idx or not neg_idx:
        raise RuntimeError(
            f"Model {loaded.name} has no positive/negative class: {loaded.label_map}"
        )
    pos_idx, neg_idx = pos_idx[0], neg_idx[0]

    for start in tqdm(range(0, len(texts), batch_size), desc=f"  {loaded.name}", leave=False):
        batch = texts[start:start + batch_size]
        enc = loaded.tokenizer(
            batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(device)
        logits = loaded.model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        scores[start:start + len(batch)] = probs[:, pos_idx] - probs[:, neg_idx]

    return scores


def score_news(
    news: pd.DataFrame,
    model_names: list[str] | None = None,
    cache_tag: str = "default",
    cache: bool = True,
    batch_size: int = 32,
) -> pd.DataFrame:
    """
    Returns the input DataFrame with one column per model: score_<model>.
    Scores are in [-1, +1] (P(pos) - P(neg)).
    """
    if model_names is None:
        model_names = list(MODEL_REGISTRY.keys())

    cache_path = DATA_DIR / f"sentiment_{cache_tag}.parquet"
    if cache and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        needed_cols = [f"score_{m}" for m in model_names]
        if all(c in cached.columns for c in needed_cols) and len(cached) == len(news):
            return cached

    if news.empty:
        out = news.copy()
        for m in model_names:
            out[f"score_{m}"] = pd.Series(dtype=np.float32)
        return out

    texts = _build_texts(news)
    out = news.copy().reset_index(drop=True)

    models = load_models(model_names)
    for lm in models:
        out[f"score_{lm.name}"] = _score_texts(lm, texts, batch_size=batch_size)

    if cache:
        out.to_parquet(cache_path)
    return out


def information_coefficient(
    scored_news: pd.DataFrame,
    forward_return_col: str,
    score_cols: list[str],
) -> pd.DataFrame:
    """
    Pearson IC between each model's score and the supplied forward return.
    Caller is responsible for computing the forward return upstream
    (typically: return between the entry bar and entry_bar + horizon).
    """
    rows = []
    for c in score_cols:
        sub = scored_news[[c, forward_return_col]].dropna()
        if len(sub) < 5:
            ic = np.nan
        else:
            ic = float(sub[c].corr(sub[forward_return_col]))
        rows.append({"model": c.replace("score_", ""), "ic": ic, "n": int(len(sub))})
    return pd.DataFrame(rows).sort_values("ic", ascending=False).reset_index(drop=True)


def select_best_model(ic_table: pd.DataFrame) -> str:
    if ic_table.empty or ic_table["ic"].dropna().empty:
        raise RuntimeError("Cannot select best model: empty IC table.")
    best_row = ic_table.dropna(subset=["ic"]).iloc[0]
    return str(best_row["model"])
