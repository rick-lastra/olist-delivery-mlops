# `olist-delivery-mlops`

> Plataforma de Machine Learning end-to-end y de grado de producción diseñada sobre el ecosistema Olist Brazilian E-Commerce (que consolida más de 96,000 pedidos reales entregados entre septiembre de 2016 y agosto de 2018). Integración del ciclo de vida completo de MLOps: desde la ingesta estructurada en bases de datos relacionales y la extracción estricta de variables sin fugas de información (zero-leakage), hasta el versionado de artefactos con MLflow, despliegue desacoplado mediante una API REST en FastAPI, contenerización con Docker Compose, orquestación y automatización de tareas en entornos Linux, y validación continua mediante flujos de Integración Continua (CI).

![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688)
![MLflow](https://img.shields.io/badge/MLflow-2.19.0-0194E2)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)
![CI](https://img.shields.io/badge/GitHub%20Actions-ruff%20%7C%20pytest%20%7C%20docker-2088FF)

---

## 1. Resumen Ejecutivo y Tabla de contenidos

### Resumen Ejecutivo
1. **Clasificación binaria (`is_late`)**: predicción de riesgo de retraso en entrega utilizando únicamente información disponible al momento de la compra (*strict zero-leakage*).
2. **Forecasting diario**: predicción del volumen diario de pedidos con *rolling-origin backtesting* comparando un baseline estacional ingenuo de 7 días contra LightGBM con lags, medias móviles y feriados de Brasil.
3. **Stack MLOps containerizado**: PostgreSQL 16 (vistas SQL con CTEs y *window functions*), MLflow 2.19 (Tracking + Model Registry con alias `@production`), FastAPI con validación Pydantic, Docker Compose, automatización Linux (`bash`/`cron`) y CI en GitHub Actions.

### Tabla de contenidos
- [1. Resumen Ejecutivo y Tabla de contenidos](#1-resumen-ejecutivo-y-tabla-de-contenidos)
- [2. Guía Rápida (FAQ)](#2-guía-rápida-faq)
- [3. Arquitectura](#3-arquitectura)
- [4. Estructura del repositorio](#4-estructura-del-repositorio)
- [5. Stack tecnológico](#5-stack-tecnológico)
- [6. Pipeline de datos y features (sin leakage)](#6-pipeline-de-datos-y-features-sin-leakage)
- [7. Análisis exploratorio y deriva temporal](#7-análisis-exploratorio-y-deriva-temporal)
- [8. Resultados experimentales](#8-resultados-experimentales)
- [9. Inicio rápido con Docker Compose](#9-inicio-rápido-con-docker-compose)
- [10. Ejecución local paso a paso](#10-ejecución-local-paso-a-paso)
- [11. Referencia de la API REST](#11-referencia-de-la-api-rest)
- [12. Automatización Linux (scripts y cron)](#12-automatización-linux-scripts-y-cron)
- [13. Calidad de código, pruebas y CI](#13-calidad-de-código-pruebas-y-ci)
- [14. Decisiones técnicas relevantes](#14-decisiones-técnicas-relevantes)
- [15. Evidencias de Observabilidad](#15-evidencias-de-observabilidad)
- [16. Contacto y créditos](#16-contacto-y-créditos)

---

## 2. Guía Rápida (FAQ)

| Pregunta | Respuesta |
| --- | --- |
| **¿Por dónde empiezo?** | Clona el repositorio, configura el archivo `.env` y ejecuta `docker compose up -d --build`. |
| **¿Cómo ejecuto las pruebas unitarias?** | Activa el entorno virtual e ingresa `make test` (ejecuta 20 pruebas con `pytest`). |
| **¿Cómo reentreno los modelos de ML?** | Ejecuta el script completo con `bash scripts/run_pipeline.sh` o mediante Docker con `docker compose --profile train run --rm trainer`. |
| **¿Dónde veo la documentación de la API?** | Con la API corriendo (`docker compose up`), abre en tu navegador `http://localhost:8000/docs` (Swagger UI). |
| **¿Cómo accedo al registro de MLflow?** | Visita `http://localhost:5000` en tu navegador para ver métricas, parámetros y artefactos registrados. |

---

## 3. Arquitectura

```mermaid
flowchart TD
    subgraph Data["Capas de Datos y Almacenamiento"]
        A["CSVs Crudos\n(9 tablas Olist)"] -->|"COPY"| B[("PostgreSQL 16\n(:5432)")]
        B --> C["Vista SQL\nfeatures.v_delivery_dataset\n(CTEs / Window Functions)"]
        C --> D["data/processed/delivery_features.csv\n(18 features pre-compra)"]
    end

    subgraph ML["Pipeline de Machine Learning (MLflow 2.19)"]
        D --> E["Clasificación\ntrain.py & tune.py\n(LightGBM / Optuna / SMOTE)"]
        E --> F["MLflow Tracking & Registry\n(:5000)\n@production (v1)"]
        
        D --> G["Forecasting Diario\nforecast.py\n(Baseline 7d vs LightGBM + Feriados)"]
    end

    subgraph API["Servicio y Consumo"]
        F -.->|"Artefactos / Modelo"| H["FastAPI REST API\n(:8000)"]
        G -.->|"forecast_model.joblib"| H
        
        Client["Clientes / API Client\n(httpx)"] -->|"GET /health\nGET /v1/model/info\nPOST /v1/predict\nGET /v1/forecast"| H
    end

    style B fill:#336791,stroke:#fff,stroke-width:2px,color:#fff
    style F fill:#0194E2,stroke:#fff,stroke-width:2px,color:#fff
    style H fill:#009688,stroke:#fff,stroke-width:2px,color:#fff
    style Client fill:#2496ED,stroke:#fff,stroke-width:2px,color:#fff
```

---

## 4. Estructura del repositorio

```text
olist-delivery-mlops/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Lint (ruff), pytest y build de imagen Docker
├── client/
│   └── api_client.py                    # Cliente HTTP (httpx) de ejemplo
├── data/
│   ├── raw/                             # CSVs originales de Olist (ignorado en git)
│   └── processed/                       # delivery_features.csv generado
├── docs/
│   ├── ADRs/                            # Decisiones de arquitectura
│   ├── experiments.md                   # Registro de cortes y experimentos
│   ├── model_comparison.csv             # Tabla comparativa de Fase 3 sin tuning
│   ├── optuna_tuning.csv                # Resultados del tuning con Optuna
│   └── forecast_backtest.csv            # Resultados del backtesting rolling-origin
├── scripts/
│   ├── eda_summary.py                   # Resumen EDA reproducible y tabla mensual
│   ├── run_pipeline.sh                  # Reentrenamiento y registro completo
│   ├── backup_db.sh                     # Respaldo comprimido de PostgreSQL
│   └── cron.example                     # Ejemplos de programación semanal/diaria
├── sql/
│   └── 03_select_delivery_dataset.sql   # Extracción ordenada desde features.v_delivery_dataset
├── src/
│   └── olist_ml/
│       ├── api/
│       │   ├── errors.py                # Excepciones y handlers HTTP (422 / 500 / 503)
│       │   ├── main.py                  # Aplicación FastAPI y lifespan
│       │   └── schemas.py               # Esquemas Pydantic v2 de entrada/salida
│       ├── data/
│       │   └── db.py                    # Motor SQLAlchemy y helper query_to_dataframe
│       ├── features/
│       │   └── build_features.py        # Features derivadas, guardas de leakage y split temporal
│       ├── models/
│       │   ├── evaluate.py              # Métricas desbalanceadas y búsqueda de umbral F1
│       │   ├── forecast.py              # Forecasting diario, feriados Brasil y backtesting
│       │   ├── register_mlflow.py       # Tracking, artefactos y alias @production
│       │   ├── train.py                 # Comparativa de 5 candidatos con CV interna
│       │   └── tune.py                  # Optuna con regularización fuerte
│       └── utils/
│           ├── config.py                # Configuración con pydantic-settings (.env)
│           └── logging_config.py        # Logging estructurado
├── tests/
│   ├── test_api.py                      # Endpoints, validaciones y manejo de errores
│   ├── test_features.py                 # Guardas de leakage, divisiones por cero y split temporal
│   ├── test_forecast.py                 # sMAPE, calendario continuo y lags sin fuga
│   ├── test_mlflow_registry.py          # Helpers de registro y matriz de confusión
│   └── test_models.py                   # Selección de umbral y matriz de confusión
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile                           # Imagen Python 3.11-slim + libgomp1 (API / trainer)
├── Dockerfile.mlflow                    # Imagen MLflow 2.19.0 + psycopg2-binary
├── docker-compose.yml                   # Orquestación: postgres, mlflow, api, trainer (profile)
├── Makefile                             # Atajos: format, lint, test
└── pyproject.toml                       # Dependencias y configuración de ruff/pytest
```

---

## 5. Stack tecnológico

| Capa | Herramientas |
| --- | --- |
| **Base de datos y SQL** | PostgreSQL 16 (`postgres:16-alpine`), SQLAlchemy, `psycopg` v3 (app), `psycopg2-binary` (servidor MLflow) |
| **Ingeniería de datos / ML** | Python 3.11, pandas, NumPy, scikit-learn, LightGBM, XGBoost, imbalanced-learn (`SMOTE`), Optuna |
| **MLOps y tracking** | MLflow 2.19.0 (`--serve-artifacts` + Model Registry con aliases) |
| **API e inferencia** | FastAPI, Pydantic v2, Uvicorn, `httpx` |
| **Infraestructura y CI** | Docker, Docker Compose, bash, `cron`, GitHub Actions, `ruff`, `pytest`, `joblib` |

---

## 6. Pipeline de datos y features (sin leakage)

La extracción parte de la vista SQL `features.v_delivery_dataset`, construida sobre las **9 tablas** de Olist cargadas en PostgreSQL con `COPY`. El módulo `src/olist_ml/features/build_features.py` aplica una verificación estricta (`assert_no_leakage`) que falla si aparece cualquiera de las columnas post-compra prohibidas:

- `order_delivered_customer_date`
- `order_delivered_carrier_date`
- `order_approved_at`
- `review_score`
- `review_creation_date`
- `review_answer_timestamp`

### Las 18 features de entrada (`FEATURE_COLS`)

| Categoría | Features |
| --- | --- |
| **Calendario y promesa** | `estimated_delivery_days`, `purchase_dow`, `purchase_month`, `purchase_hour`, `is_weekend` |
| **Pedido y precio** | `n_items`, `n_sellers`, `total_price`, `total_freight`, `freight_ratio` |
| **Logística física** | `total_weight_g`, `weight_per_item`, `total_volume_cm3`, `density_g_cm3` |
| **Geografía** | `same_state`, `haversine_km` |
| **Histórico previo del vendedor** | `seller_prev_orders`, `seller_prev_late_rate` |

- `freight_ratio`, `weight_per_item` y `density_g_cm3` se protegen contra división por cero devolviendo `NaN`, imputados posteriormente dentro del `Pipeline` con `SimpleImputer(strategy="median")`.
- En el EDA se detectaron únicamente **16 valores nulos** en `density_g_cm3`.

---

## 7. Análisis exploratorio y deriva temporal

El script `python scripts/eda_summary.py` evidenció una **deriva temporal marcada** en la tasa mensual de retrasos (`is_late`):

- **Cola inicial muy dispersa (2016):** `2016-09` (1 pedido), `2016-10` (265 pedidos, 1.13% late), `2016-12` (1 pedido).
- **Picos de retraso:** `2017-11` (**14.31%** en 7,288 pedidos), `2018-02` (**15.99%** en 6,555 pedidos) y `2018-03` (**21.36%** en 7,003 pedidos).
- **Valle atípico:** `2018-06` (**1.36%** en 6,096 pedidos).
- **Repunte final:** `2018-08` (**10.39%** en 6,351 pedidos).

### División temporal estricta

| Split | Regla de corte | Pedidos | % del total | Tasa `is_late` |
| --- | --- | ---: | ---: | ---: |
| **Train** | `< 2018-05-01` | 71,118 | 73.7% | 8.79% |
| **Val** | `2018-05-01` ≤ t < `2018-07-01` | 12,845 | 13.3% | 4.97% |
| **Test** | `>= 2018-07-01` | 12,507 | 13.0% | 7.48% (936 positivos) |

> Un split aleatorio habría mezclado los picos de `2017-11`/`2018-02`/`2018-03` dentro de validación y prueba, ocultando la deriva real del problema.

---

## 8. Resultados experimentales

### 1. Clasificación base sin tuning (Fase 3)

Se evaluaron 5 candidatos usando `Pipeline` + `ColumnTransformer` (sin fuga de datos), `StratifiedKFold(n_splits=3)` **solo dentro de train** y selección de umbral maximizando F1 **solo en validación**:

| Modelo | CV PR-AUC (std) | Train PR-AUC | Val PR-AUC | Overfit gap | Val thr | Val F1 | Test PR-AUC | Test ROC-AUC | Test P | Test R | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hist_gb_balanced` | 0.2677 (0.0057) | 0.3312 | **0.1611** | 0.1701 | 0.5762 | 0.2267 | 0.1055 | 0.6070 | 0.0876 | 0.1667 | 0.1148 |
| `lightgbm_balanced` | 0.2696 (0.0038) | 0.3869 | 0.1564 | 0.2306 | 0.5362 | 0.2295 | 0.1111 | 0.6348 | 0.1113 | 0.2981 | 0.1621 |
| `xgboost_balanced` | 0.2713 (0.0070) | 0.4407 | 0.1543 | 0.2863 | 0.5103 | 0.2259 | 0.1014 | 0.5819 | 0.0985 | 0.2543 | 0.1420 |
| `logreg_balanced` | 0.1983 (0.0045) | 0.1990 | 0.1464 | **0.0526** | 0.6691 | 0.2321 | 0.1011 | 0.5960 | 0.0939 | 0.3771 | 0.1503 |
| `lightgbm_smote` | 0.2752 (0.0085) | 0.3926 | 0.0959 | 0.2968 | 0.1079 | 0.1622 | 0.1137 | 0.6280 | 0.1020 | 0.5118 | 0.1701 |

### 2. Tuning con Optuna y regularización fuerte (Fase 3)

Se optimizaron `lightgbm_tuned` y `hist_gb_tuned` (30 trials por modelo, semilla fija `42`) maximizando exclusivamente **`val_pr_auc`**, con árboles menos profundos (`max_depth` 3–6), mayor `min_child_samples`/`min_samples_leaf` (40–250) y penalizaciones L1/L2 fuertes:

| Modelo | Train PR-AUC | Val PR-AUC | Overfit gap | Val thr | Val F1 | Test PR-AUC | Test ROC-AUC | Test P | Test R | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`lightgbm_tuned`** | 0.2915 | **0.1830** | 0.1085 | **0.5720** | 0.2521 | **0.1185** | **0.6458** | 0.0932 | 0.2639 | 0.1378 |
| `hist_gb_tuned` | 0.2756 | 0.1821 | **0.0935** | 0.5416 | 0.2554 | 0.1085 | 0.6072 | 0.0870 | 0.2788 | 0.1327 |

**Impacto de la regularización:**
- `lightgbm_tuned` redujo el `overfit_gap` de **`0.2306` a `0.1085`** (-0.1221), elevó `val_pr_auc` de **`0.1564` a `0.1830`** (+0.0266) y mejoró `test_pr_auc` (`0.1185` vs `0.1111`) y `test_roc_auc` (`0.6458` vs `0.6348`).
- `hist_gb_tuned` redujo el `overfit_gap` de **`0.1701` a `0.0935`** (-0.0766) y subió `val_pr_auc` a **`0.1821`**.
- **Lectura honesta:** sobre una tasa base de `7.48%` en test, el lift de ranking es moderado (~1.58× en PR-AUC), lo que refleja tanto la deriva temporal como el hecho de que al momento de compra no se observan cuellos de botella del transportista ni eventos externos. El umbral seleccionado en validación (`0.5720`) **no** se reajustó sobre test.

### 3. Matrices de confusión en test (12,507 pedidos)

| Modelo | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |
| `hist_gb_balanced` | 9,946 | 1,625 | 780 | 156 |
| `lightgbm_balanced` | 9,344 | 2,227 | 657 | 279 |
| `xgboost_balanced` | 9,392 | 2,179 | 698 | 238 |
| `logreg_balanced` | 8,163 | 3,408 | 583 | 353 |
| `lightgbm_smote` | 7,353 | 4,218 | 457 | 479 |
| **`lightgbm_tuned`** | **9,168** | **2,403** | **689** | **247** |
| `hist_gb_tuned` | 8,833 | 2,738 | 675 | 261 |

### 4. Registro en MLflow (Fase 4)

- **Experimento:** `olist-delivery-late`
- **Modelo registrado:** `olist-delivery-classifier` **v1** con alias **`@production`**
- **Run ID:** `882cbe68ed034cbf81652ebb2c08e823`
- **Artefactos versionados:** `evaluation/confusion_matrix_test.json`, `metadata/tuned_metadata.json`, `reports/model_comparison.csv`, `reports/optuna_tuning.csv` y firma del modelo (`infer_signature`).

### 5. Forecasting diario — rolling-origin backtesting (Fase 7)

Serie agregada diariamente desde **`2017-01-01`** rellenando días sin ventas con `0`. Features construidas estrictamente con `shift(1)` (sin leakage): `dow`, `month`, `day`, `is_weekend`, `is_br_holiday` (feriados nacionales fijos + Black Friday + Carnaval), `lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_mean_7`, `roll_mean_28` y `roll_std_7`.

Evaluación en **4 ventanas consecutivas de 14 días**:

| Split | `train_end` | Ventana de test | `naive_7d` MAE | `naive_7d` sMAPE | `lgbm` MAE | `lgbm` sMAPE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `2018-07-04` | `2018-07-05` → `2018-07-18` | 48.57 | 28.05% | 61.86 | 35.45% |
| 2 | `2018-07-18` | `2018-07-19` → `2018-08-01` | 58.29 | 28.76% | 80.54 | 29.93% |
| 3 | `2018-08-01` | `2018-08-02` → `2018-08-15` | 43.07 | 17.35% | **24.33** | **8.72%** |
| 4 | `2018-08-15` | `2018-08-16` → `2018-08-29` | 110.43 | 64.51% | **74.44** | **55.15%** |
| **Promedio** | — | — | **65.09** | **34.67%** | **60.29** | **32.31%** |

En promedio, **LightGBM** supera al baseline estacional `naive_7d` en **-4.80 puntos de MAE** y **-2.36 pp de sMAPE**, destacando especialmente en agosto de 2018 (splits 3 y 4) cuando cambia la tendencia de volumen.

---

## 9. Inicio rápido con Docker Compose

```bash
git clone https://github.com/rick-lastra/olist-delivery-mlops.git
cd olist-delivery-mlops
cp .env.example .env

# Levantar PostgreSQL, MLflow y FastAPI
docker compose up -d --build
docker compose ps
```

Servicios levantados:

| Servicio | Puerto | URL / Descripción |
| --- | ---: | --- |
| `postgres` | `5432` | Base de datos PostgreSQL 16 (`olist_ml`) |
| `mlflow` | `5000` | MLflow Tracking & Registry UI (`http://localhost:5000`) |
| `api` | `8000` | FastAPI (`http://localhost:8000`, Swagger UI en `/docs`) |
| `trainer` | — | Job opcional bajo profile `train` para reentrenamiento |

### Ejecutar el pipeline completo dentro de Docker (profile `train`)

```bash
docker compose --profile train run --rm trainer
```

---

## 10. Ejecución local paso a paso

```bash
# 1. Crear entorno virtual e instalar dependencias en modo editable
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Generar dataset de features desde PostgreSQL y ver resumen EDA
python -m olist_ml.features.build_features
python scripts/eda_summary.py

# 3. Clasificación base + tuning Optuna
python -m olist_ml.models.train
python -m olist_ml.models.tune

# 4. Registro del modelo campeón en MLflow (@production)
python -m olist_ml.models.register_mlflow

# 5. Entrenamiento y backtesting del modelo de forecasting
python -m olist_ml.models.forecast

# 6. Probar el stack con el cliente Python
python client/api_client.py
```

---

## 11. Referencia de la API REST

| Método | Ruta | Descripción |
| --- | --- | --- |
| `GET` | `/health` | Estado del servicio y si el modelo `@production` está cargado |
| `GET` | `/v1/model/info` | Nombre del modelo, alias, umbral y lista de 18 features |
| `POST` | `/v1/predict` | Predicción individual de retraso |
| `POST` | `/v1/predict/batch` | Predicción en lote (1 a 500 registros) |
| `GET` | `/v1/forecast?horizon=14` | Pronóstico diario de pedidos (`horizon` entre 1 y 30) |

### Manejo de errores

- **`422 Unprocessable Entity`** (`validation_error`): payload inválido según esquemas Pydantic.
- **`503 Service Unavailable`** (`model_unavailable`): modelo o artefactos de forecasting no cargados.
- **`500 Internal Server Error`** (`internal_server_error`): excepción interna no controlada.

### Ejemplos con `curl`

```bash
# Health check y metadata del modelo
curl -s http://localhost:8000/health | python -m json.tool
curl -s http://localhost:8000/v1/model/info | python -m json.tool

# Predicción individual
curl -s -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "estimated_delivery_days": 18.0,
    "purchase_dow": 2,
    "purchase_month": 8,
    "purchase_hour": 14,
    "is_weekend": 0,
    "n_items": 1,
    "n_sellers": 1,
    "total_price": 120.0,
    "total_freight": 24.5,
    "freight_ratio": 0.204,
    "total_weight_g": 800.0,
    "weight_per_item": 800.0,
    "total_volume_cm3": 3200.0,
    "density_g_cm3": 0.25,
    "same_state": 0,
    "haversine_km": 650.0,
    "seller_prev_orders": 12,
    "seller_prev_late_rate": 0.08
  }' | python -m json.tool

# Forecasting diario (próximos 7 días)
curl -s "http://localhost:8000/v1/forecast?horizon=7" | python -m json.tool
```

---

## 12. Automatización Linux (scripts y cron)

- **`scripts/run_pipeline.sh`**: ejecuta secuencialmente `build_features` → `train` → `tune` → `register_mlflow`.
- **`scripts/backup_db.sh`**: genera un respaldo comprimido `.sql.gz` de PostgreSQL en `backups/`.
- **`scripts/cron.example`**:
  ```cron
  # Reentrenamiento semanal (domingos 03:00 AM)
  0 3 * * 0 cd /home/rick/olist-delivery-mlops && docker compose --profile train run --rm trainer >> logs/pipeline.log 2>&1

  # Respaldo diario de PostgreSQL (02:00 AM)
  0 2 * * * cd /home/rick/olist-delivery-mlops && bash scripts/backup_db.sh >> logs/backup.log 2>&1
  ```

---

## 13. Calidad de código, pruebas y CI

```bash
make format    # ruff check --fix y ruff format
make lint      # verificación estática con ruff
make test      # 20 pruebas unitarias con pytest (sin requerir MLflow encendido)
```

El workflow **`.github/workflows/ci.yml`** se ejecuta en cada `push` y `pull_request` a `main`:
1. **`lint-and-test`**: instala el paquete con dependencias `[dev]`, corre `ruff check`, `ruff format --check` y `pytest`.
2. **`docker-build`**: construye la imagen Docker de la API (`Dockerfile`) tras pasar lint y tests.

---

## 14. Decisiones técnicas relevantes

1. **`psycopg2-binary` en MLflow vs `psycopg` v3 en la app:** MLflow 2.19 con `psycopg` v3 generó un error de cast en PostgreSQL (`operator does not exist: integer = character varying` en `experiments.experiment_id`). Se aisló el servidor MLflow en `Dockerfile.mlflow` con `psycopg2-binary>=2.9,<2.10` (`postgresql+psycopg2://`), manteniendo `psycopg` v3 en la aplicación.
2. **`--serve-artifacts` en MLflow:** permite que el cliente en WSL y el contenedor `api` suban y descarguen artefactos por HTTP sin depender de rutas compartidas en el host.
3. **`libgomp1` en `Dockerfile`:** librería de sistema requerida por `lightgbm` sobre `python:3.11-slim`.
4. **Inyección de dependencias en `create_app()`:** facilita probar la API con un modelo falso en `tests/test_api.py` sin levantar MLflow ni PostgreSQL.
5. **Reproducibilidad y artefactos fuera de Git:** `data/raw/`, `artifacts/`, `backups/` y `logs/` están ignorados en `.gitignore`; los reportes numéricos (`docs/*.csv`) sí se versionan.

---

## Notas de despliegue en la nube

La imagen `Dockerfile` es compatible con servicios de contenedores administrados (Azure Container Apps, Google Cloud Run o Railway):

- Apunta `DATABASE_URL` y `MLFLOW_TRACKING_URI` a instancias gestionadas.
- Monta o sincroniza `artifacts/` (o descarga los artefactos de forecasting desde Object Storage en startup) para servir `/v1/forecast` y el umbral de decisión.
- Expón el puerto `8000` y configura el *health probe* en `GET /health`.

---

## 15. Evidencias de Observabilidad

- **GitHub Actions CI/CD:** Automatización de pruebas unitarias (`pytest`), análisis estático (`ruff`) y construcción de imágenes Docker (`docker-build`) en cada evento de `push` o `pull_request` a la rama `main`.
  
  *(Ejecución exitosa del pipeline de CI en GitHub Actions)*
  ![GitHub Actions CI](docs/capturas/CI_GitHub_Actions.png)

- **MLflow Tracking & Registry:** Interfaz gráfica web disponible en `http://localhost:5000` para auditar parámetros, curvas PR-AUC / ROC-AUC, tiempos de entrenamiento y el alias `@production` del modelo de clasificación.
  
  *(Panel de experimentos y tracking en MLflow)*
  ![MLflow Experiments](docs/capturas/mlflow_experiments_list.png)

  *(Gestión de versiones y alias `@production` en el Registry)*
  ![MLflow Model Registry](docs/capturas/mlflow_model_registry.png)

- **FastAPI OpenAPI / Swagger UI:** Documentación interactiva y validación automática de esquemas en `http://localhost:8000/docs` con redirección automática de códigos de error HTTP (`422`, `503`, `500`).
  
  ![FastAPI Swagger Docs](docs/capturas/fastapi_swagger_docs.png)

  *(Respuesta `200 OK` del endpoint `GET /v1/forecast?horizon=3` en Swagger UI)*
  ![FastAPI Forecast Response](docs/capturas/api_forecast_response.png)

- **Contenedores y Docker Compose:** Orquestación de servicios en ejecución (`postgres`, `mlflow`, `api`).
  
  ![Docker Compose Status](docs/capturas/docker_compose_status.png)

- **Logs Estructurados:** Trazabilidad en consola y archivos de log mediante el módulo centralizado de configuración de logging (`src/olist_ml/utils/logging_config.py`).

---

## 16. Contacto y Créditos

**Autor**: Ricardo Alejandro Lastra Dueñas

**Caso de Uso**: Sistema predictivo de control logístico y estimación de demanda para e-commerce, orientado a la mitigación proactiva de retrasos en entregas y a la planificación operativa de inventario mediante modelos de Machine Learning en producción (MLOps). 

**Fecha**: Diciembre 2026