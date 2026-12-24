# Registro de experimentos — `olist-delivery-mlops`

## Corte temporal (Fase 2)

Dataset: `data/processed/delivery_features.csv` (96,470 pedidos entregados, `2016-09` a `2018-08`).

| Split | Regla | Filas | % | Observaciones |
| --- | --- | ---: | ---: | --- |
| Train | `< 2018-05-01` | 71,118 | 73.7% | Incluye picos en 2017-11 (14.3%), 2018-02 (16.0%) y 2018-03 (21.4%) |
| Val | `2018-05-01` a `2018-06-30` | 12,845 | 13.3% | Incluye caída fuerte en 2018-06 (1.4%) |
| Test | `>= 2018-07-01` | 12,507 | 13.0% | 2018-07 (4.5%) y 2018-08 (10.4%) |

## Modelos (Fase 3)
## Modelos (Fase 3) — sin tuning

Tasa base en test (`>= 2018-07-01`): 7.48% (936 positivos / 12,507 pedidos).

| Modelo | CV PR-AUC | Train PR-AUC | Val PR-AUC | Overfit gap | Val thr | Val F1 | Test PR-AUC | Test ROC-AUC | Test P | Test R | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hist_gb_balanced | 0.2677 | 0.3312 | **0.1611** | 0.1701 | 0.5762 | 0.2267 | 0.1055 | 0.6070 | 0.0876 | 0.1667 | 0.1148 |
| lightgbm_balanced | 0.2696 | 0.3869 | 0.1564 | 0.2306 | 0.5362 | 0.2295 | 0.1111 | 0.6348 | 0.1113 | 0.2981 | 0.1621 |
| xgboost_balanced | 0.2713 | 0.4407 | 0.1543 | 0.2863 | 0.5103 | 0.2259 | 0.1014 | 0.5819 | 0.0985 | 0.2543 | 0.1420 |
| logreg_balanced | 0.1983 | 0.1990 | 0.1464 | **0.0526** | 0.6691 | 0.2321 | 0.1011 | 0.5960 | 0.0939 | 0.3771 | 0.1503 |
| lightgbm_smote | 0.2752 | 0.3926 | 0.0959 | 0.2968 | 0.1079 | 0.1622 | 0.1137 | 0.6280 | 0.1020 | 0.5118 | 0.1701 |

**Hallazgo:** Brecha fuerte entre CV interna (~0.27) y futuro (`val`/`test` ~0.10–0.16), atribuible a deriva temporal (picos en 2017-11, 2018-02 y 2018-03; valle en 2018-06) y a que las features disponibles al momento de compra no capturan cuellos de botella del transportista ni eventos externos.

## Modelos (Fase 3) — Tuning con Optuna y regularización fuerte

Objetivo: maximizar `val_pr_auc` (30 trials por modelo, sin tocar `test`).

| Modelo | Train PR-AUC | Val PR-AUC | Overfit gap | Val thr | Val F1 | Test PR-AUC | Test ROC-AUC | Test P | Test R | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lightgbm_tuned | 0.2915 | **0.1830** | 0.1085 | 0.5720 | 0.2521 | **0.1185** | **0.6458** | 0.0932 | 0.2639 | 0.1378 |
| hist_gb_tuned | 0.2756 | 0.1821 | **0.0935** | 0.5416 | 0.2554 | 0.1085 | 0.6072 | 0.0870 | 0.2788 | 0.1327 |

**Decisión:** se promueve `lightgbm_tuned` (umbral `0.5720`) a la Fase 4 (MLflow) por liderar `val_pr_auc`, `test_pr_auc` y `test_roc_auc`.