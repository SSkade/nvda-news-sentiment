# Estrategia Event-Driven sobre NVDA con Sentimiento NLP

Estrategia de trading intradiario event-driven sobre **NVIDIA Corporation (NVDA)** donde cada entrada es disparada por un titular de noticias financieras clasificado por un modelo NLP ajustado a finanzas (HuggingFace). La estrategia se ejecuta en dos granularidades paralelas (barras de 1 minuto y 1 hora) para discutir explícitamente el trade-off entre reactividad y robustez estadística.

> Proyecto Final — *Estrategia de Inversión*, Magíster en Finanzas Cuantitativas, UAI Santiago.

---

## Hipótesis y Motivación Económica

Las noticias específicas de una empresa generan *shocks informativos* que el mercado no absorbe instantáneamente. Si un modelo NLP ajustado al dominio financiero puede extraer la polaridad de esos shocks a partir de titulares y resúmenes, debería existir una ventana explotable — medida en minutos a horas — entre la publicación de la noticia y el descubrimiento completo del precio.

Referencias en las que se basa el diseño:

- Tetlock (2007), *Giving Content to Investor Sentiment* — JoF.
- Loughran & McDonald (2011), *When Is a Liability Not a Liability?* — JoF.
- Heston & Sinha (2017), *News vs Sentiment: Predicting Stock Returns from News Stories* — FAJ.

NVDA fue elegida por tres razones: cobertura mediática extrema durante el ciclo IA 2023–2025, alta volatilidad (la relación señal/ruido de los efectos noticiosos es más visible) y spreads bid-ask estrechos (los supuestos de costo de ejecución son creíbles).

---

## Metodología

### 1. Datos

| Flujo | Fuente | Ventana | Granularidad |
|-------|--------|---------|--------------|
| Precios | `yfinance` | últimos 29 días | barras de 1 minuto |
| Precios | `yfinance` | últimos ~2 años | barras de 1 hora |
| Noticias | `Finnhub` `company-news` | hasta 365 días (nivel gratuito) | timestamps a nivel de segundo |

Las barras y noticias se filtran al **horario regular de mercado estadounidense** (09:30–16:00 ET). Las noticias publicadas fuera de ese horario se descartan.

### 2. Puntaje de Sentimiento

Se evalúan tres modelos de HuggingFace:

- `ProsusAI/finbert`
- `ahmedrachid/FinancialBERT-Sentiment-Analysis`
- `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`

Cada titular (concatenado con el resumen, truncado a 256 tokens) se pasa por cada modelo. El puntaje continuo es:

$$s = P(\text{positivo}) - P(\text{negativo}) \in [-1, +1]$$

de modo que el contenido neutro queda cerca de cero en lugar de ser descartado.

El **coeficiente de información** de cada modelo se calcula contra el retorno futuro realizado entre la barra de la noticia y la barra `forward_horizon` pasos adelante:

$$\text{IC}_m = \mathrm{corr}\bigl(s_m,\; r_{t \rightarrow t+h}\bigr)$$

El modelo con mayor IC en muestra se selecciona por pipeline y se usa en el backtest.

### 3. Lógica de la Estrategia

Para cada evento noticiosos con puntaje $s$ alineado a la **siguiente** barra de precio (sin look-ahead):

| Condición | Acción |
|-----------|--------|
| $\lvert s\rvert < \tau_{\text{entrada}}$ | ignorar |
| $\lvert s\rvert \ge \tau_{\text{entrada}}$ | abrir un tramo de tamaño `tranche_size` × capital, en la dirección $\operatorname{signo}(s)$ |
| noticias en la misma dirección, tramos < `max_tranches` | **piramidar** (agregar un tramo) |
| noticias en dirección opuesta, $\lvert s\rvert \ge \tau_{\text{reversi\'on}}$ | cerrar forzosamente todos los tramos abiertos |

Cada tramo se cierra mediante una **regla progresiva basada en z-score**. Sea:

$$z_t = \frac{\text{dir} \cdot r_t}{\hat{\sigma}_t}$$

donde $\hat\sigma_t$ es la desviación estándar móvil de los log-retornos de las últimas `sigma_window_bars` barras (calculada estrictamente con datos pasados, sin look-ahead).

| Disparador | Acción |
|------------|--------|
| $z_t \ge z_{\text{parcial}}$ (= 1) y el tramo no ha sido cerrado parcialmente | cerrar 50% |
| $z_t \ge z_{\text{total}}$ (= 2) | cerrar 100% (toma de ganancias) |
| $z_t \le -z_{\text{stop}}$ | cerrar 100% (stop-loss) |
| `edad_barra >= holding_max_bars` | cerrar 100% (time-stop) |

Horizontes máximos:
- pipeline minuto → **2 horas** (120 barras).
- pipeline horario → **fin del día** (~7 barras).

### 4. Validación Walk-Forward

Los hiperparámetros $(\tau_{\text{entrada}}, z_{\text{stop}})$ se recalibran sobre una ventana deslizante:

| Pipeline | Entrenamiento | Prueba | Paso |
|----------|---------------|--------|------|
| Minuto   | 5 días | 1 día | 1 día |
| Horario  | 6 meses | 3 meses | 3 meses |

Una búsqueda en grilla maximiza el Sharpe en muestra; el par ganador se aplica a la ventana de prueba. Todos los retornos de prueba se concatenan en una única curva de equity fuera de muestra (OOS) continua.

### 5. Costos y Realismo de Ejecución

- Precio de entrada = **apertura de la siguiente barra** tras la noticia (rezago de ejecución de 1 barra completa, implementado con `searchsorted(side="right")`).
- Costo de transacción por lado: `cost_bps = 10` pb del nocional, cobrado sobre cada cambio en la exposición neta.
- Las noticias fuera del horario regular se descartan; no hay llenados en pre-market ni after-hours.

### 6. Benchmark y Métricas

Benchmark: **comprar y mantener NVDA** sobre la misma ventana OOS.

Se reportan para estrategia y benchmark:

- Retorno anualizado
- Volatilidad anualizada
- Ratio de Sharpe (sin tasa libre de riesgo, según especificación del curso)
- Ratio de Sortino
- Máxima caída (Max Drawdown)
- Ratio de Calmar
- Tasa de éxito y factor de beneficio (solo estrategia)

Factores de anualización:

$$\text{minuto} = 252 \times 390 = 98\,280, \qquad
\text{horario} = 252 \times 7 = 1\,764, \qquad
\text{diario} = 252.$$

---

## Estructura del Repositorio

```
nvda-news-sentiment/
├── main.py                          ← Pipeline completo (argparse)
├── requirements.txt
├── .env.example                     ← FINNHUB_API_KEY=
├── reports/
│   └── report.tex                   ← Informe final en LaTeX (español)
├── src/
│   ├── data_loader.py               ← Precios yfinance + noticias Finnhub
│   ├── sentiment.py                 ← 3 modelos HuggingFace, ranking por IC
│   ├── alignment.py                 ← Alineación noticia → próxima barra
│   ├── strategy.py                  ← Máquina de estados event-driven
│   ├── backtest.py                  ← Motor walk-forward + grilla de sensibilidad
│   ├── metrics.py                   ← Sharpe / Sortino / Calmar / DD
│   └── visualization.py             ← Todos los gráficos
├── data/                            ← Cachés Parquet (excluidos por .gitignore)
└── results/                         ← Gráficos y CSVs generados
```

---

## Instalación

```bash
git clone https://github.com/SSkade/nvda-news-sentiment.git
cd nvda-news-sentiment

python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Obtener una clave gratuita en https://finnhub.io
cp .env.example .env
# Editar .env y establecer FINNHUB_API_KEY
```

La primera ejecución descarga ~1,5 GB de pesos de modelos HuggingFace (almacenados en caché localmente después).

---

## Uso

```bash
# Correr ambos pipelines con los tres modelos (por defecto)
python main.py

# Solo un pipeline
python main.py --pipeline minute
python main.py --pipeline hourly

# Subconjunto de modelos
python main.py --models finbert,distilroberta

# Modo contrario (invertir señal — tradear contra el NLP)
python main.py --pipeline hourly --contrarian

# Prueba de data snooping (baraja los puntajes de noticias aleatoriamente)
python main.py --pipeline hourly --shuffle-news

# Stress test de costos
python main.py --cost-bps 20
```

---

## Resultados Generados

Después de ejecutar `main.py`, la carpeta `results/` contiene:

| Archivo | Contenido |
|---------|-----------|
| `01_price_with_news_<pipeline>.png` | Precio NVDA con marcadores de noticias |
| `02_sentiment_distribution_<pipeline>.png` | Histogramas de puntajes por modelo |
| `03_sentiment_vs_returns_<pipeline>.png` | Puntaje vs retorno futuro (scatter IC) |
| `04_model_comparison_<pipeline>.png` | Gráfico de barras IC por modelo |
| `05_equity_curves_<pipeline>.png` | Estrategia vs comprar y mantener (OOS) |
| `06_drawdown_<pipeline>.png` | Comparación de drawdowns |
| `07_walkforward_params_<pipeline>.png` | Hiperparámetros seleccionados por fold |
| `08_sensitivity_heatmap_<pipeline>.png` | Sharpe sobre grilla $(\tau_{\text{entrada}}, z_{\text{stop}})$ |
| `09_metrics_summary_<etiqueta>.png` | Tabla de métricas de rendimiento |
| `metrics_summary_<etiqueta>.csv` | Misma tabla, formato máquina |
| `trades_log_<etiqueta>.csv` | Registro de operaciones con motivo de salida |
| `walkforward_params_<etiqueta>.csv` | Hiperparámetros y Sharpe por fold |

Los sufijos `_contrarian` y `_shuffle` corresponden a los experimentos de robustez.

---

## Verificaciones de Robustez y Overfitting

### Problemas detectados y corregidos durante el desarrollo

| Problema | Corrección | Validación |
|----------|-----------|------------|
| **Data leakage** en alineación (`searchsorted side="left"` usaba precio del mismo bar) | Cambiado a `side="right"` (rezago estricto de 1 barra) | Reducción de operaciones en folds iniciales |
| **Data leakage** en volatilidad rolling | `.shift(1)` garantiza que $\hat\sigma_t$ usa solo barras anteriores a $t$ | Revisión de código |
| **Data snooping** en hiperparámetros | Walk-forward estricto: calibración solo dentro de ventana train | Brecha IS/OOS visible por fold |
| **Overfitting** de parámetros | Grilla pequeña (16 combinaciones); no se optimiza sobre OOS | Inestabilidad de parámetros documentada |

### Controles adicionales

- **Mapa de calor de sensibilidad** (gráfico 08): muestra si el Sharpe colapsa cuando se perturban $\tau_{\text{entrada}}$ y $z_{\text{stop}}$.
- **Prueba de barajado** (`--shuffle-news`): permuta los puntajes de sentimiento. El Sharpe OOS resultante debe ser estadísticamente indistinguible de cero; de lo contrario, existe look-ahead en el backtester.
- **Acuerdo entre tres modelos**: el gráfico 04 reporta IC para los tres modelos NLP. Si solo el modelo elegido tiene IC positivo, el resultado es frágil.

---

## Resultados Principales (Pipeline Horario, OOS)

| Métrica | Estrategia Direccional | Estrategia Contraria | Barajada | Comprar y Mantener |
|---------|----------------------|---------------------|----------|--------------------|
| Retorno anualizado | −2,73% | −12,22% | −6,75% | +83,55% |
| Volatilidad anualizada | 4,50% | 4,60% | 4,36% | 48,21% |
| Ratio de Sharpe | −0,593 | −2,811 | −1,579 | +1,500 |
| Máxima caída | −11,81% | −26,35% | −17,96% | −38,45% |
| **IC** | **−0,022** | **+0,022** | **≈ 0** | — |

**Hallazgo principal**: los tres modelos exhiben IC negativo — las noticias positivas predicen retornos negativos en NVDA (efecto *sell-the-news*). La señal es real (confirmada por la prueba de barajado), pero el mercado la incorpora antes de que pueda ser explotada con un rezago de ejecución de una barra horaria. Esto es consistente con la forma semi-fuerte de la Hipótesis de Mercados Eficientes para este activo.

---

## Limitaciones

- **Ventana del pipeline minuto**: yfinance solo sirve ~30 días de barras de 1 minuto. Los resultados de este pipeline son ilustrativos, no estadísticos.
- **Proveedor de noticias**: el nivel gratuito de Finnhub expone ~12 meses de noticias. Períodos más largos requerirían un feed de pago (Refinitiv, Bloomberg, RavenPack).
- **Sesgo de supervivencia del activo**: NVDA fue seleccionada ex-post por su rendimiento y cobertura excepcionales.
- **Fricción de venta en corto**: el simulador asume inventario prestable al mismo costo de ejecución que las posiciones largas.
- **Completitud de noticias**: Finnhub no incluye notas de analistas ni comunicados de prensa fuera de horario que mueven el precio durante la noche.

---

## Informe

El informe completo del proyecto en LaTeX se encuentra en [`reports/report.tex`](reports/report.tex). Incluye metodología, resultados, análisis de robustez y discusión académica. Para compilar:

```bash
cd reports
pdflatex report.tex
pdflatex report.tex   # segunda pasada para referencias cruzadas
```

O importar directamente a **Overleaf** desde GitHub (New Project → Import from GitHub).

---

## Referencias

- Tetlock, P. C. (2007). Giving Content to Investor Sentiment: The Role of Media in the Stock Market. *Journal of Finance*, 62(3).
- Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks. *Journal of Finance*, 66(1).
- Heston, S. L., & Sinha, N. R. (2017). News vs Sentiment: Predicting Stock Returns from News Stories. *Financial Analysts Journal*, 73(3).
- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. *arXiv:1908.10063*.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*.
- Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. *Journal of Finance*, 25(2).
- Malo, P. et al. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts. *JASIST*, 65(4).

---

## Proyecto Académico

**Magíster en Finanzas Cuantitativas — Universidad Adolfo Ibáñez, Santiago de Chile**
