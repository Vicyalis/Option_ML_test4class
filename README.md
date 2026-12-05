# Neural Modelling of the Implied Volatility Surface, with Greeks from Automatic Differentiation

[![English](https://img.shields.io/badge/lang-English-2f6fbb?style=flat-square)](README.md)
[![简体中文](https://img.shields.io/badge/lang-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-b8b8b8?style=flat-square)](README.zh-CN.md)

Machine learning course project.

## What This Does

Using the complete daily history of five option underlyings — the SSE 50 ETF and four others — from 2015 to 2026, a neural network is trained to learn the implied volatility surface. Automatic differentiation then extracts derivatives from that surface, producing a correction term that the classical Black-Scholes formula does not contain.

The headline result: the network is only 7% more accurate than a cubic polynomial (0.0639 against 0.0686), but it can be differentiated twice. The total-differential Delta it produces differs from the textbook Delta by 21.6% on average, and that term is identically zero in classical theory because classical theory assumes volatility is constant.

The full derivation, code and results are in the report, available in both languages:

- English: report/option_iv_surface_report_EN.pdf
- 中文：report/option_iv_surface_report_CN.pdf

## Layout

~~~text
option-ml-submit/
├── report/
│   ├── option_iv_surface_report_CN.pdf   Chinese version: derivation + code + results
│   └── option_iv_surface_report_EN.pdf   this document
├── code/                              25 scripts, numbered in execution order
├── results/
│   ├── figures/                       five result figures
│   └── logs/                          raw JSON/CSV behind every number
├── data/
│   ├── sample_panel.csv               5,195-row sample (full data: 874,886 rows)
│   └── SCHEMA.md                      field definitions and cleaning rules
└── README.md
~~~

## Environment

~~~text
numpy==2.5.4
pandas==3.1.1
scipy==1.18.1
matplotlib==3.11.2
scikit-learn==1.9.1
torch==2.15.0
lightgbm==4.7.0
~~~

## How to Run

The full pipeline needs network access to fetch the exchange data and takes about four minutes.

~~~bash
python code/fetch_history.py        # fetch all option risk indicators from 2015-02-09
python code/build_panel_full.py     # merge IV, Greeks and underlying prices into a panel
python code/p0_lock.py              # freeze data hashes and split dates
python code/p1b_baselines.py        # the five baseline models
python code/p2b_tune.py             # tune the network
python code/p3_svi.py               # SVI parametric surface
python code/p6_greeks.py            # three-way Greeks comparison
python code/p7_classify.py          # next-day IV direction classification
python code/p8_test.py              # test set (run once)
python code/p9_figures.py           # produce the five figures
~~~

To check the code against the sample only, point the loader in p1b_baselines.py at data/sample_panel.csv. The sample is far too small for the numbers to match the report; it exists to confirm the code runs.

## Key Results

### Model Comparison on Validation (77,430 rows)

| Model | RMSE | R² |
|---|---|---|
| Neural network | 0.06386 | 0.826 |
| Cubic polynomial | 0.06861 | 0.791 |
| LightGBM | 0.07099 | 0.777 |
| Linear regression | 0.09054 | 0.636 |
| SVR (RBF) | 0.09406 | 0.608 |
| Constant baseline | 0.16002 | −0.136 |

Errors are in volatility points. The gap between the network and the cubic polynomial is −0.00475, with a bootstrap 95% interval of [−0.00513, −0.00438]; none of a thousand resamples reverses it.

### Ablation

| Configuration | RMSE | Relative change |
|---|---|---|
| Full model | 0.06386 | — |
| Without level | 0.11311 | +77% |
| Without underlying embedding | 0.06638 | +3.9% |
| Linear target | 0.06638 | +3.9% |
| Log target | 0.07454 | +16.7% |
| Vega-weighted loss | 0.07669 | +20.1% |

### Own Implementation Against the Exchange's Published Values

The implied volatilities published by the exchange are fed into our own Black-Scholes code and the resulting Greeks compared with the official ones:

| Greek | Correlation | RMSE |
|---|---|---|
| Delta | 0.9999 | 0.0090 |
| Gamma | 0.9997 | 0.0217 |
| Vega | 0.9995 | 0.0125 |
| Theta | 0.9960 | 0.0219 |

### Test Set (unsealed once, at the protocol freeze)

| Model | RMSE | R² |
|---|---|---|
| Cubic polynomial | 0.0820 | 0.724 |
| LightGBM | 0.0850 | 0.703 |
| Neural network | 0.0871 | 0.689 |
| Constant baseline | 0.1870 | — |

The test scores belong to the models as they stood before optimisation. Every later adjustment was made on validation alone, and the test set was not unsealed a second time, so the final model has no test score. That is deliberate: looking again would turn every number in the earlier table into a selected one.

## Code Map

| File | Purpose |
|---|---|
| sse_data.py | exchange API wrapper, contract-code parsing, trading calendar |
| fetch_history.py | 14-thread concurrent fetch, one CSV per year, resumable |
| build_panel_full.py | merge IV, Greeks and underlying closes; compute k and tau |
| splits.py | single source of truth for cleaning and the time split |
| common.py | path constants, data loading, feature construction, metrics |
| bs.py | Black-Scholes pricing, analytic Greeks, Brent inversion |
| p0_lock.py | freeze data hashes and split points into logs/split.json |
| p1b_baselines.py | constant, linear, cubic polynomial, SVR, LightGBM |
| p2_mlp.py, p2b_tune.py | network definition, training, hyper-parameter search |
| p3_svi.py | SVI five-parameter fit per expiry |
| p6_greeks.py | three-way comparison: analytic, model, official |
| p7_classify.py | binary classification of next-day IV direction |
| p8_test.py | test-set evaluation, run once |
| p9_figures.py | generate the five result figures |
| p10_audit.py | leakage audit and sliced errors |
| p11 to p18 | optimisation loop: ablation, verification, bootstrap, screening, grid, regularisation, final selection, comparison |
| build_pdf.py | Markdown to PDF, used to build the report |

## Data Source

The Shanghai Stock Exchange publishes an option risk-indicator file each trading day.

~~~text
GET http://query.sse.com.cn/commonQuery.do
    ?isPagination=false&trade_date=YYYYMMDD
    &sqlId=SSE_ZQPZ_YSP_GGQQZSXT_YSHQ_QQFXZB_DATE_L&contractSymbol=
Referer: http://www.sse.com.cn/
~~~

It returns each contract's official implied volatility and the five Greeks. Using the official values rather than inverting prices ourselves preserves an external reference: if the whole pipeline were self-computed, an error in the implementation would have nothing to be checked against.

Coverage runs from 9 February 2015, the first trading day of SSE 50 ETF options, to 2 December 2026 — 2,870 trading days.

## Known Limitations

High volatility is systematically underestimated. Above IV = 0.36 the RMSE is 0.104 with a mean bias of −0.072, understating by seven points. This is regression to the mean; log targets, vega weighting and the ratio target each relieved it without fixing it.

The two STAR 50 underlyings carry four times the error of the 50 ETF. The cause is sample size — 6,000 rows against 200,000 — not the model.

The rate and dividend yield are held at r = 0.018 and q = 0, leaving a systematic bias of −0.0068 in Delta.
