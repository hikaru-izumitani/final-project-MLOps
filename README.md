# Final Project for MLOps

## Training

The model predicts the probability that an SBA 7(a) small-business loan is charged off (PD, probability of default), using only information known when the loan is approved.

### 1. Data

1. Download `SBAnational.csv` from [Kaggle: Should This Loan be Approved or Denied?](https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied) (Li, Mickel & Taylor, 2018, *Journal of Statistics Education*).
2. Put it at `data/SBAnational.csv`. The `data/` folder is git-ignored (the file is about 170 MB).

### 2. Run

```bash
# terminal 1
uv run mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db

# terminal 2
uv run python -m final_project_mlops.training.select_sba_model     # compare candidates, register the best
uv run python -m final_project_mlops.training.generate_sba_model   # add the SHAP explainer and UMAP embedding
```

| Step | Script | Registers |
|---|---|---|
| Model selection (like `hw4.py`) | `training/select_sba_model.py` | `sba-default` |
| Explainer and embedding (like `generate_regression_model.py`) | `training/generate_sba_model.py` | `sba-default-explainer`, `sba-default-umap` |

The second step prints the `MODELS` entry for the API config.

### 3. Data preparation (`training/sba.py`)

- **Years:** approval FY 1990–2009. Earlier years have few, selectively surviving records; later loans had too little time to default before the data was compiled.
- **Time-based split:** train FY 1990–2002 · validation 2003–2004 (choose the model) · test 2005–2006 (score the winner once) · replay 2007–2009 (sent to the API later to show drift in Arize, saved to `data/sba_replay.csv`).
- **12 features:** number of employees, new business, jobs created and retained, franchise, urban/rural, revolving line of credit, LowDoc program, approved amount, SBA-guaranteed share, bank in the same state, NAICS sector.
- **Leakage removed:** charge-off date and amount, balance, disbursement date and amount, and `Term`. `Term` is described as the loan term, but 84% of paid-in-full loans have a round term (60, 84, 120, 240 months …) against 8% of charged-off loans; on its own it reaches ROC-AUC 0.86. With `Term`, validation ROC-AUC was 0.96; without it, 0.66.

### 4. Model selection

Four candidates are each logged as a nested MLflow run under a parent run `selection` (experiment `sba-default-selection`). The winner has the highest validation PR-AUC; runs within 0.002 are tied and the lower Brier score wins. Accuracy and F1 at threshold 0.5 are logged for reference only: with about 17% defaults overall, predicting "always repays" already scores over 80% accuracy.

| Candidate | Valid PR-AUC | Valid Brier | Valid ROC-AUC |
|---|---|---|---|
| Logistic regression | 0.191 | 0.141 | 0.573 |
| Random forest | 0.250 | 0.135 | 0.658 |
| HistGradientBoosting (default) | 0.275 | 0.133 | 0.658 |
| **HistGradientBoosting (deeper)** ✔ | **0.275** | **0.133** | **0.660** |

Selected model on the test years (FY 2005–2006): ROC-AUC 0.636, PR-AUC 0.400, Brier 0.231.

**Drift:** the default rate rises from 6.7% in the training years to 16.4% (validation), 30.1% (test) and 39.1% (replay, Great Recession). The model's mean predicted PD on the test years is 13.1% against an actual 30.1%, so it underestimates risk as conditions worsen. This is what the Arize monitoring is meant to catch.

### 5. Tests

```bash
uv run pytest tests/training/test_generate_sba_model.py -v
```

They use synthetic rows with the same columns as `SBAnational.csv`, so neither the real data nor an MLflow server is needed (CI runs them too).

## Running the API with background tasks (Celery + Redis)

Scoring stays in the HTTP request (milliseconds). SHAP, the UMAP embedding and the
Arize upload are CPU-heavy or slow, so a Celery worker runs them in the background,
with Redis as the broker (task queue) and the result backend (task states).

```
POST /predict --> score --> save --> chord( [SHAP, UMAP] ) --> monitor (Arize)
                                          ^ Redis queue, run by the Celery worker
```

Start each process in its own terminal, from the project folder:

```bash
brew install redis && brew services start redis     # once; `redis-cli ping` -> PONG
uv run mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db
uv run celery -A final_project_mlops.celery_app worker --pool=threads --concurrency=4 -l info
uv run fastapi dev src/final_project_mlops/main.py
```

The worker is ready when it logs `ready.` and `worker warm-up ... ok`.
Use `--pool=threads` (or `solo`) on macOS. The default `prefork` pool, which forks
child processes, is the one that enforces task time limits; on Linux it works
because the models are loaded in each child after forking (forking a process that
already loaded UMAP/OpenMP aborts).

| Call | Response |
|---|---|
| `POST /v1/{model}/version/{v}/predict` (default `block=true`) | `201`, waits for SHAP and the embedding; full record plus `tasks` |
| `POST ...?block=false` | `202` at once with the label and `tasks` (task ids); SHAP/embedding are `null` |
| `GET /tasks/{task_id}` | `PENDING` / `STARTED` / `RETRY` / `SUCCESS` / `FAILURE` (always `200`) |
| `GET /predictions/{id}` | the stored record, with SHAP and embedding once the tasks finished |

Task ids are `<prediction_id>-explanation`, `-embedding` and `-monitoring`.
Transient errors (MLflow or the database unreachable) are retried 3 times with
exponential backoff; domain errors (e.g. no explainer configured) fail at once.
Retries are safe because each task skips work that is already stored.

Settings (`.env`): `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` (default
`redis://localhost:6379/0`), `BLOCK_TIMEOUT_SECONDS` (default 30), and
`TASKS_EAGER=true` to run the tasks inside the API without Redis or a worker
(the test suite and CI run this way).

## LLM explanation (Groq)

`GET /predictions/{id}/explainer` returns the stored prediction plus `summary`,
`nearest_predictions`, `differences`, `comparison` and a fixed `disclaimer`.
Set `GROQ_API_KEY` in `.env` (without it the endpoint answers `503`).

Design: **code computes, the LLM explains.**
- Nearest predictions: Euclidean distance between UMAP coordinates of the **same
  model version** (UMAP preserves neighbourhoods by distance; cosine similarity is
  returned for reference only). Score and feature differences are computed by code.
- The LLM (Groq `openai/gpt-oss-120b`, JSON mode, `reasoning_effort=low`) receives
  only that pre-formatted data. Every number, feature name and "Neighbor N" in its
  answer is checked against the data: an unverifiable summary is regenerated once
  and then rejected (`502`); unverifiable bullets are replaced by code-written ones.
- No free text from users reaches the prompt (features are numbers), the label comes
  from the model, and the LLM is told not to approve or deny.
- Errors: `404` unknown id, `409` SHAP/embedding still running, `502` LLM failed or
  unverifiable, `503` not configured, `504` timeout (`LLM_TIMEOUT_SECONDS`).
- The endpoint is `async`: requests waiting for the LLM do not block others.

```bash
GROQ_LIVE_API_KEY=$GROQ_API_KEY uv run pytest tests/test_groq_live.py -v -s   # real Groq call
```

## uv
https://docs.astral.sh/uv/#installation


uv add packagename

exception
uv add --dev ruff
uv add --dev pytest
uv add --dev pytest-cov

## ruff
uv run ruff check . --fix

## uv yaml
https://docs.astral.sh/uv/guides/integration/github/#publishing-to-pypi

## Generate MLflow Model
https://mlflow.org/docs/latest/ml/getting-started/running-notebooks/

## fastapi
https://fastapi.tiangolo.com/#installation

## pytest
https://docs.pytest.org/en/stable/

## sonarqube
https://github.com/marketplace/actions/official-sonarqube-scan


## SQLAlchemy
https://docs.sqlalchemy.org/en/21/index.html

https://docs.sqlalchemy.org/en/21/orm/quickstart.html

## SBA datasets
Dataset (used for training): https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied

Example notebook: https://www.kaggle.com/code/larsen0966/should-this-loan-be-approved-or-denied
