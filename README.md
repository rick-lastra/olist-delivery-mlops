# `olist-delivery-mlops`

> Plataforma MLOps end-to-end sobre **Olist Brazilian E-Commerce** (+96,000 pedidos reales): **clasificación de retrasos sin *data leakage*** y **forecasting diario de demanda** con PostgreSQL 16, LightGBM, Optuna, MLflow Model Registry (`@production`), FastAPI, Docker Compose, automatización Linux y CI en GitHub Actions.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![LightGBM & Optuna](https://img.shields.io/badge/Models-LightGBM%20%2B%20Optuna-2E7D32)
![MLflow 2.19](https://img.shields.io/badge/MLflow-2.19.0%20Registry-0194E2?logo=mlflow&logoColor=white)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-336791?logo=postgresql&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/GitHub%20Actions-ruff%20%7C%20pytest%20%7C%20docker-2088FF?logo=githubactions&logoColor=white)

---

## 1. Resumen ejecutivo e impacto de negocio

En e-commerce, anticipar qué pedidos tienen alto riesgo de retraso **al momento exacto de la compra** (sin filtrar información post-envío) y proyectar el volumen diario de órdenes permite priorizar soporte proactivo, ajustar promesas de entrega y planificar capacidad operativa. Este repositorio consolida el ciclo de vida MLOps completo sobre más de **96,000 pedidos reales de Olist** (septiembre 2016 – agosto 2018) en una arquitectura containerizada con dos modelos productivos servidos desde una única API REST versionada.

### Resumen de resultados verificados

| Caso de uso | Modelo campeón | Validación | Resultado clave | Mejora vs. referencia |
| :--- | :--- | :--- | :--- | :--- |
| **Clasificación de retrasos (`is_late`)** | `lightgbm_tuned` (`@production` v1) | Split temporal estricto (`>= 2018-07-01`, 12,507 pedidos) | **Val PR-AUC `0.1830`** · **Test PR-AUC `0.1185`** · **Test ROC-AUC `0.6458`** | **-0.1221** en `overfit_gap` (`0.2306` → `0.1085`) y +0.0266 Val PR-AUC vs. sin tuning |
| **Forecasting diario de pedidos** | `lgbm` (lags `shift(1)` + feriados BR) | *Rolling-origin backtesting* (4 ventanas × 14 días) | **MAE `60.29`** · **sMAPE `32.31%`** | **-4.80 MAE** y **-2.36 pp sMAPE** vs. baseline `naive_7d` (`65.09` / `34.67%`) |

### Tabla de contenidos
- [1. Resumen ejecutivo e impacto de negocio](#1-resumen-ejecutivo-e-impacto-de-negocio)
- [2. Guía rápida (FAQ)](#2-guía-rápida-faq)
- [3. Arquitectura del sistema](#3-arquitectura-del-sistema)
- [4. Stack tecnológico y estructura del repositorio](#4-stack-tecnológico-y-estructura-del-repositorio)
- [5. Decisiones de ingeniería y trade-offs](#5-decisiones-de-ingeniería-y-trade-offs)
- [6. Evaluación, resultados y comparativa](#6-evaluación-resultados-y-comparativa)
- [7. Evidencia de ejecución y observabilidad (`docs/capturas/`)](#7-evidencia-de-ejecución-y-observabilidad-docscapturas)
- [8. Requisitos previos y cómo reproducir paso a paso](#8-requisitos-previos-y-cómo-reproducir-paso-a-paso)
- [9. Interfaz de uso y contrato de entrada/salida](#9-interfaz-de-uso-y-contrato-de-entradasalida)
- [10. Despliegue, CI/CD, monitoreo y gobernanza](#10-despliegue-cicd-monitoreo-y-gobernanza)
- [11. Autor y créditos](#11-autor-y-créditos)

---

## 2. Guía rápida (FAQ)

| Pregunta | Respuesta |
| :--- | :--- |
| **¿Por dónde empiezo?** | Clona el repo, copia `.env.example` a `.env` y ejecuta `docker compose up -d --build`. |
| **¿Cómo reentreno los modelos de ML?** | Ejecuta `bash scripts/run_pipeline.sh` en local o mediante Docker con `docker compose --profile train run --rm trainer`. |
| **¿Cómo corro las pruebas unitarias y linter?** | Con el entorno virtual activo, ejecuta `make format`, `make lint` y `make test` (20 pruebas con `pytest` sin requerir MLflow ni BD encendidos). |
| **¿Dónde veo la documentación de la API?** | Con el stack arriba, abre `http://localhost:8000/docs` (Swagger UI). |
| **¿Dónde consulto MLflow Tracking y Model Registry?** | Abre `http://localhost:5000` (modelo `olist-delivery-classifier` alias `@production`). |
| **¿Dónde están las tablas experimentales y cortes?** | En [`docs/experiments.md`](docs/experiments.md), [`docs/model_comparison.csv`](docs/model_comparison.csv), [`docs/optuna_tuning.csv`](docs/optuna_tuning.csv) y [`docs/forecast_backtest.csv`](docs/forecast_backtest.csv). |

---

## 3. Arquitectura del sistema

```mermaid
flowchart TD
    subgraph Data["Capas de Datos y Almacenamiento"]
        A["CSVs Crudos<br/>(9 tablas Olist)"] -->|"COPY"| B[("PostgreSQL 16<br/>(:5432)")]
        B --> C["Vista SQL<br/>features.v_delivery_dataset<br/>(CTEs / Window Functions)"]
        C --> D["data/processed/delivery_features.csv<br/>(18 features pre-compra)"]
    end

    subgraph ML["Pipeline de Machine Learning (MLflow 2.19)"]
        D --> E["Clasificación<br/>train.py & tune.py<br/>(LightGBM / Optuna / SMOTE)"]
        E --> F["MLflow Tracking & Registry<br/>(:5000)<br/>@production (v1)"]

        D --> G["Forecasting Diario<br/>forecast.py<br/>(Baseline 7d vs LightGBM + Feriados)"]
    end

    subgraph API["Servicio y Consumo"]
        F -.->|"Artefactos / Modelo"| H["FastAPI REST API<br/>(:8000)"]
        G -.->|"forecast_model.joblib"| H

        Client["Clientes / API Client<br/>(httpx)"] -->|"GET /health<br/>GET /v1/model/info<br/>POST /v1/predict · /batch<br/>GET /v1/forecast"| H
    end

    style B fill:#336791,stroke:#fff,stroke-width:2px,color:#fff
    style F fill:#0194E2,stroke:#fff,stroke-width:2px,color:#fff
    style H fill:#009688,stroke:#fff,stroke-width:2px,color:#fff
    style Client fill:#2496ED,stroke:#fff,stroke-width:2px,color:#fff
```

---

## 4. Stack tecnológico y estructura del repositorio

### Stack tecnológico

| Capa | Tecnologías | Propósito |
| :--- | :--- | :--- |
| **Base de datos y SQL** | PostgreSQL 16 (`postgres:16-alpine`), SQLAlchemy, `psycopg` v3 (app), `psycopg2-binary` (servidor MLflow) | Ingesta masiva `COPY` y vistas analíticas con CTEs y *window functions* |
| **Datos y modelado ML** | Python 3.11, pandas, NumPy, scikit-learn, LightGBM, XGBoost, `imbalanced-learn` (`SMOTE`), Optuna | Feature engineering *zero-leakage*, clasificación desbalanceada y forecasting temporal |
| **MLOps y versionado** | MLflow 2.19.0 (`--serve-artifacts` + Model Registry con aliases) | Tracking de experimentos, firmas (`infer_signature`) y promoción `@production` |
| **API e inferencia** | FastAPI, Pydantic v2, Uvicorn, `httpx` | Endpoints REST versionados `/v1/`, manejo de errores y cliente Python |
| **Infraestructura y CI** | Docker, Docker Compose (con profile `train`), bash, `cron`, GitHub Actions, `ruff`, `pytest` | Contenerización reproducible, reentrenamiento/backup automatizados y CI |

### Estructura del repositorio

```text
olist-delivery-mlops/
├── .github/workflows/
│   └── ci.yml                          # CI: ruff check/format, pytest y docker-build
├── artifacts/
│   ├── confusion_matrix_test.json      # Matriz de confusión versionada en test
│   ├── forecast_history.json           # Historial compacto de referencia para forecasting
│   ├── model_metadata.json             # Metadata del clasificador campeón
│   └── tuned_metadata.json             # Hiperparámetros y métricas de Optuna
├── client/
│   └── api_client.py                   # Cliente HTTP (httpx) de ejemplo
├── docs/
│   ├── experiments.md                  # Registro de cortes y experimentos
│   ├── model_comparison.csv            # Comparativa Fase 3 sin tuning
│   ├── optuna_tuning.csv               # Resultados del tuning con Optuna
│   ├── forecast_backtest.csv           # Resultados de backtesting rolling-origin
│   └── capturas/                       # Evidencias de CI, MLflow, Swagger y Docker
├── scripts/
│   ├── eda_summary.py                  # Resumen EDA reproducible y deriva mensual
│   ├── run_pipeline.sh                 # Reentrenamiento y registro completo
│   ├── backup_db.sh                    # Respaldo comprimido (.sql.gz) de PostgreSQL
│   └── cron.example                    # Programación semanal (train) y diaria (backup)
├── sql/
│   ├── 01_schema_raw.sql               # Esquema relacional de las 9 tablas Olist
│   ├── 02_views_features.sql           # Vista analítica features.v_delivery_dataset
│   └── 03_select_delivery_dataset.sql  # Extracción ordenada de las 18 features
├── src/olist_ml/
│   ├── api/                            # main.py (lifespan), schemas.py, errors.py
│   ├── data/                           # db.py (SQLAlchemy) y loader.py (COPY)
│   ├── features/                       # build_features.py (guardas anti-leakage + split temporal)
│   ├── models/                         # train.py, tune.py, evaluate.py, forecast.py, register_mlflow.py
│   └── utils/                          # config.py (pydantic-settings) y logging_config.py
├── tests/                              # test_api, test_features, test_forecast, test_loader, test_mlflow_registry, test_models, test_smoke
├── Dockerfile                          # Imagen Python 3.11-slim + libgomp1 (API / trainer)
├── Dockerfile.mlflow                   # Imagen MLflow 2.19.0 + psycopg2-binary
├── docker-compose.yml                  # postgres, mlflow, api y trainer (--profile train)
├── Makefile                            # Atajos: format, lint, test
├── pyproject.toml
├── .dockerignore
├── .env.example
└── .gitignore
```

*(Los datos crudos `data/raw/`, binarios `*.joblib`, respaldos `backups/` y `logs/` quedan excluidos de Git.)*

---

## 5. Decisiones de ingeniería y trade-offs

- **Estrategia *zero-leakage* verificada por código:** `src/olist_ml/features/build_features.py` aplica `assert_no_leakage` bloqueando cualquier columna post-compra (`order_delivered_customer_date`, `order_delivered_carrier_date`, `order_approved_at`, `review_score`, `review_creation_date`, `review_answer_timestamp`). En las **18 features pre-compra** (`FEATURE_COLS`: calendario/promesa, pedido/precio, logística física, geografía e histórico previo del vendedor), los cocientes (`freight_ratio`, `weight_per_item`, `density_g_cm3`) se protegen contra división por cero y se imputan dentro del `Pipeline` con `SimpleImputer(strategy="median")` (en el EDA solo aparecieron 16 nulos en `density_g_cm3`).
- **División temporal estricta frente a deriva real:** `scripts/eda_summary.py` evidenció deriva fuerte en la tasa mensual de retrasos — picos en `2017-11` (`14.31%`), `2018-02` (`15.99%`) y `2018-03` (`21.36%`), valle atípico en `2018-06` (`1.36%`) y repunte en `2018-08` (`10.39%`). Por ello se definió corte cronológico estricto (**Train** `< 2018-05-01`: 71,118 pedidos / 8.79%; **Val** `2018-05-01` a `2018-07-01`: 12,845 / 4.97%; **Test** `>= 2018-07-01`: 12,507 / 7.48%) en lugar de un split aleatorio que ocultaría la deriva.
- **Regularización fuerte con Optuna y selección de umbral solo en validación:** ante el `overfit_gap` inicial en modelos de árboles, se optimizaron `lightgbm_tuned` y `hist_gb_tuned` (30 trials, semilla `42`) maximizando `val_pr_auc` con menor profundidad (`max_depth` 3–6), mayor `min_child_samples`/`min_samples_leaf` (40–250) y penalización L1/L2, fijando el umbral (`0.5720`) sin reajustar sobre test.
- **Aislamiento de `Dockerfile.mlflow` (`psycopg2-binary` + `--serve-artifacts`):** MLflow 2.19 con `psycopg` v3 producía un error de cast en PostgreSQL (`integer = character varying`); aislar el servidor MLflow con `psycopg2-binary` y `--serve-artifacts` desacopla la app (`psycopg` v3) y permite servir artefactos por HTTP entre WSL y Docker.
- **Contenedor liviano y testabilidad desacoplada:** `Dockerfile` instala `libgomp1` (requerido por LightGBM en `python:3.11-slim`), separa el entrenamiento bajo `--profile train` y utiliza inyección de dependencias en `create_app()` para ejecutar `pytest` sin levantar MLflow ni PostgreSQL.

---

## 6. Evaluación, resultados y comparativa

### 6.1 Clasificación base sin tuning (5 candidatos · `StratifiedKFold(3)` solo en train)

| Modelo | CV PR-AUC (std) | Train PR-AUC | Val PR-AUC | Overfit gap | Val thr | Val F1 | Test PR-AUC | Test ROC-AUC | Test P | Test R | Test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hist_gb_balanced` | 0.2677 (0.0057) | 0.3312 | **0.1611** | 0.1701 | 0.5762 | 0.2267 | 0.1055 | 0.6070 | 0.0876 | 0.1667 | 0.1148 |
| `lightgbm_balanced` | 0.2696 (0.0038) | 0.3869 | 0.1564 | 0.2306 | 0.5362 | 0.2295 | 0.1111 | 0.6348 | 0.1113 | 0.2981 | 0.1621 |
| `xgboost_balanced` | 0.2713 (0.0070) | 0.4407 | 0.1543 | 0.2863 | 0.5103 | 0.2259 | 0.1014 | 0.5819 | 0.0985 | 0.2543 | 0.1420 |
| `logreg_balanced` | 0.1983 (0.0045) | 0.1990 | 0.1464 | **0.0526** | 0.6691 | 0.2321 | 0.1011 | 0.5960 | 0.0939 | 0.3771 | 0.1503 |
| `lightgbm_smote` | 0.2752 (0.0085) | 0.3926 | 0.0959 | 0.2968 | 0.1079 | 0.1622 | 0.1137 | 0.6280 | 0.1020 | 0.5118 | 0.1701 |

### 6.2 Tuning con Optuna y regularización fuerte

| Modelo | Train PR-AUC | Val PR-AUC | Overfit gap | Val thr | Val F1 | Test PR-AUC | Test ROC-AUC | Test P | Test R | Test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`lightgbm_tuned`** | 0.2915 | **0.1830** | 0.1085 | **0.5720** | 0.2521 | **0.1185** | **0.6458** | 0.0932 | 0.2639 | 0.1378 |
| `hist_gb_tuned` | 0.2756 | 0.1821 | **0.0935** | 0.5416 | 0.2554 | 0.1085 | 0.6072 | 0.0870 | 0.2788 | 0.1327 |

**Matriz de confusión en Test (`lightgbm_tuned`, 12,507 pedidos, umbral `0.5720`):** `TN = 9,168` · `FP = 2,403` · `FN = 689` · `TP = 247` *(detalle de todos los candidatos en [`docs/experiments.md`](docs/experiments.md))*.

**Registro en MLflow:** experimento `olist-delivery-late`, modelo `olist-delivery-classifier` **v1** con alias **`@production`** (`Run ID: 882cbe68ed034cbf81652ebb2c08e823`) y firma `infer_signature`.

### 6.3 Forecasting diario — *rolling-origin backtesting* (4 ventanas × 14 días)

Serie diaria continua desde `2017-01-01` con features estrictas `shift(1)` (`dow`, `month`, `day`, `is_weekend`, `is_br_holiday` con feriados nacionales + Black Friday + Carnaval, `lag_1/7/14/28`, `roll_mean_7/28`, `roll_std_7`):

| Split | `train_end` | Ventana de test | `naive_7d` MAE | `naive_7d` sMAPE | `lgbm` MAE | `lgbm` sMAPE |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| 1 | `2018-07-04` | `2018-07-05` → `2018-07-18` | 48.57 | 28.05% | 61.86 | 35.45% |
| 2 | `2018-07-18` | `2018-07-19` → `2018-08-01` | 58.29 | 28.76% | 80.54 | 29.93% |
| 3 | `2018-08-01` | `2018-08-02` → `2018-08-15` | 43.07 | 17.35% | **24.33** | **8.72%** |
| 4 | `2018-08-15` | `2018-08-16` → `2018-08-29` | 110.43 | 64.51% | **74.44** | **55.15%** |
| **Promedio** | — | — | **65.09** | **34.67%** | **60.29** | **32.31%** |

### Lectura honesta de resultados y limitaciones
- **Clasificación:** sobre una tasa base de `7.48%` en test, `lightgbm_tuned` ofrece un *lift* de ranking moderado (~`1.58×` en PR-AUC). Esto refleja honestamente dos límites del dominio: la marcada deriva temporal de 2018 y el hecho de que al momento de la compra no existen señales de cuellos de botella del transportista ni eventos externos.
- **Forecasting:** LightGBM supera al baseline `naive_7d` en promedio (-4.80 MAE, -2.36 pp sMAPE), brillando en cambios de tendencia (agosto 2018), aunque en ventanas estables (splits 1–2) el baseline estacional sigue siendo muy competitivo.

---

## 7. Evidencia de ejecución y observabilidad (`docs/capturas/`)

### CI/CD en GitHub Actions (`ruff`, `pytest` y `docker-build`)
![GitHub Actions CI](docs/capturas/CI_GitHub_Actions.png)

### MLflow Tracking y Model Registry (`@production`)
![MLflow Experiments](docs/capturas/mlflow_experiments_list.png)
![MLflow Model Registry](docs/capturas/mlflow_model_registry.png)

### API REST en acción (Swagger UI y respuesta `/v1/forecast`)
![FastAPI Swagger Docs](docs/capturas/fastapi_swagger_docs.png)
![FastAPI Forecast Response](docs/capturas/api_forecast_response.png)

### Infraestructura y stack Docker Compose
![Docker Compose Status](docs/capturas/docker_compose_status.png)

---

## 8. Requisitos previos y cómo reproducir paso a paso

### Requisitos previos
- **Sistema operativo:** Linux o WSL2 Ubuntu con `bash` y `make`.
- **Contenedores:** Docker y Docker Compose v2 (`docker compose`).
- **Python (ejecución local):** Python `3.11+` y librería de sistema `libgomp1` (`sudo apt-get install -y libgomp1`) para LightGBM/XGBoost.
- **Datos:** CSVs originales de Olist en `data/raw/` (requeridos solo si deseas recargar PostgreSQL o reentrenar desde cero).

### Inicio rápido con Docker Compose

```bash
git clone https://github.com/rick-lastra/olist-delivery-mlops.git
cd olist-delivery-mlops
cp .env.example .env

# Levantar PostgreSQL (:5432), MLflow (:5000) y FastAPI (:8000)
docker compose up -d --build
docker compose ps

# (Opcional) Ejecutar el pipeline completo de reentrenamiento dentro de Docker
docker compose --profile train run --rm trainer
```

### Ejecución local y validación de calidad

```bash
# 1. Crear entorno virtual e instalar dependencias en modo editable
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Features sin leakage desde PostgreSQL y resumen EDA
python -m olist_ml.features.build_features
python scripts/eda_summary.py

# 3. Clasificación base + tuning Optuna + registro en MLflow (@production) + forecasting
python -m olist_ml.models.train
python -m olist_ml.models.tune
python -m olist_ml.models.register_mlflow
python -m olist_ml.models.forecast

# 4. Verificación de calidad y cliente HTTP
make format
make lint
make test
python client/api_client.py
```

---

## 9. Interfaz de uso y contrato de entrada/salida

### Endpoints expuestos (`http://localhost:8000`)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | Estado del servicio y verificación de carga del modelo `@production` |
| `GET` | `/v1/model/info` | Nombre del modelo, alias, umbral (`0.5720`) y lista de 18 features |
| `POST` | `/v1/predict` | Predicción individual de probabilidad de retraso |
| `POST` | `/v1/predict/batch` | Predicción por lote (1 a 500 registros) |
| `GET` | `/v1/forecast?horizon=14` | Pronóstico diario de pedidos (`horizon` entre 1 y 30 días) |

**Manejo de errores estandarizado:** `422 Unprocessable Entity` (`validation_error`), `503 Service Unavailable` (`model_unavailable`) y `500 Internal Server Error` (`internal_server_error`).

### Ejemplos de consumo con `curl`

```bash
# Health check y metadata
curl -s http://localhost:8000/health | python -m json.tool
curl -s http://localhost:8000/v1/model/info | python -m json.tool

# Predicción individual de retraso (18 features pre-compra)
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

## 10. Despliegue, CI/CD, monitoreo y gobernanza

- **CI automatizado (`.github/workflows/ci.yml`):** en cada `push` y `pull_request` a `main`, ejecuta `lint-and-test` (`ruff check`, `ruff format --check`, `pytest`) y `docker-build` de la imagen de inferencia.
- **Automatización operativa en Linux:** incluye [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) (`build_features → train → tune → register_mlflow`), [`scripts/backup_db.sh`](scripts/backup_db.sh) (respaldo `.sql.gz`) y [`scripts/cron.example`](scripts/cron.example) para reentrenamiento semanal (domingos 03:00) y backup diario (02:00).
- **Proyección a Cloud (costo-consciente):** `Dockerfile` es compatible directamente con **Azure Container Apps** (vía `ghcr.io` con *scale-to-zero*), Google Cloud Run o Railway, externalizando `DATABASE_URL` y `MLFLOW_TRACKING_URI`, montando/sincronizando los artefactos de forecasting y apuntando el *health probe* a `GET /health`.
- **Trazabilidad experimental:** historial completo de cortes y experimentos en [`docs/experiments.md`](docs/experiments.md) y logs estructurados en `src/olist_ml/utils/logging_config.py`.
- **Siguientes pasos de evolución:**
  1. Incorporar una `docs/MODEL_CARD.md` ejecutiva y reporte periódico de *data/concept drift* (Evidently 0.7) dado el fuerte cambio de régimen observado en 2018.
  2. Agregar un Quality Gate en CI sobre `artifacts/tuned_metadata.json` y `docs/forecast_backtest.csv` antes de promover un nuevo `@production`.
  3. Publicar la imagen Docker en `ghcr.io` para despliegue continuo *scale-to-zero*.

---

## 11. Autor y créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:** Sistema predictivo de control logístico (riesgo de retrasos sin leakage) y estimación diaria de demanda para e-commerce con ciclo MLOps end-to-end
- **Fecha:** Diciembre 2026
