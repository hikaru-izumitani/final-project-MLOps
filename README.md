# Final Project for MLOps

An inference API for SBA 7(a) small-business loans: it predicts the probability that
a loan is charged off, explains each prediction with SHAP and an LLM, and monitors
the model in production with Arize.

https://github.com/user-attachments/assets/b061f9ca-3456-44af-a6f8-745bea0c41d1


| Part | Tools |
|---|---|
| Training, model registry | scikit-learn, MLflow |
| Explainability | SHAP (per-feature contributions), UMAP (3-D embedding) |
| API | FastAPI, hexagonal architecture (ports and adapters), SQLAlchemy + SQLite |
| Background work | Celery with Redis |
| LLM explanation | Groq (`openai/gpt-oss-120b`) through the OpenAI SDK |
| Monitoring | Arize |
| Quality | pytest, ruff, mypy, GitHub Actions, SonarQube Cloud |

Contents: [Architecture](#architecture) · [Setup](#setup) · [Training](#training) ·
[Running the API](#running-the-api) · [Tests and CI](#tests-and-ci)

## Architecture

### Ports and adapters

The domain (`src/final_project_mlops/domain/`) is plain Python: dataclasses, use
cases (services) and ports (`typing.Protocol`). It imports no framework. Adapters
implement the ports, and `bootstrap.py` (the composition root) plugs them in, so
any external system can be replaced, and faked in tests, without touching the domain.

```mermaid
flowchart LR
    client(["Client / Swagger UI"])

    subgraph inbound["Inbound adapters"]
        api["HTTP API<br/>routes, controller, schemas"]
        worker["Celery worker<br/>adapters/tasks.py"]
    end

    subgraph domain["Domain: pure Python, no frameworks"]
        services["Services<br/>use cases"]
        models["Models<br/>dataclasses"]
        ports["Ports<br/>Protocols"]
    end

    subgraph outbound["Outbound adapters"]
        mlflowgw["MlflowGateway"]
        repo["SqlPredictionRepository"]
        queue["CeleryTaskQueue"]
        arizegw["ArizeGateway"]
        groq["LLMGateway"]
    end

    mlflow[("MLflow<br/>model registry")]
    sqlite[("SQLite")]
    redis[("Redis")]
    arize[("Arize")]
    groqapi[("Groq API")]

    client --> api
    api --> services
    worker --> services
    services --> models
    services --> ports
    mlflowgw -. implements .-> ports
    repo -. implements .-> ports
    queue -. implements .-> ports
    arizegw -. implements .-> ports
    groq -. implements .-> ports
    mlflowgw --> mlflow
    repo --> sqlite
    queue --> redis
    redis --> worker
    arizegw --> arize
    groq --> groqapi
```

### Prediction flow

The label is computed in the request. SHAP and UMAP are CPU-heavy, so they run in a
Celery worker, in parallel (a chord). Monitoring waits for both, so Arize always
receives the complete record.

```mermaid
flowchart TD
    post["POST /v1/{model}/version/{v}/predict"] --> score["Score and save<br/>in the request, milliseconds"]
    score --> chord["Queue a Celery chord in Redis"]
    score -- "block=false" --> r202(["202 with label and task ids"])
    chord --> shap["SHAP task<br/>Celery worker"]
    chord --> umap["UMAP task<br/>Celery worker"]
    shap --> monitor["Monitor task<br/>complete record to Arize"]
    umap --> monitor
    shap -. "block=true waits for both" .-> r201(["201 with SHAP and embedding"])
    umap -.-> r201

    classDef api fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef bg fill:#E1F5EE,stroke:#0F6E56,color:#085041
    class post,score,r202,r201 api
    class chord,shap,umap,monitor bg
```

### LLM explanation flow

Code computes, the LLM explains. The LLM receives only numbers that code has
already computed, and every number, feature name and neighbour it mentions is
checked against that data before anything is returned.

```mermaid
flowchart TD
    get["GET /predictions/{id}/explainer"] --> nearest["Find nearest predictions<br/>code: UMAP distance, same model version"]
    nearest --> context["Build grounded context<br/>code: numbers pre-formatted"]
    context --> llm["Write the explanation<br/>Groq LLM"]
    llm --> verify{"Verify against context<br/>code: numbers, names, neighbors"}
    verify -- "unsupported: retry once" --> llm
    verify -- "still unsupported" --> r502(["502 rejected"])
    verify -- "verified" --> fill["Fill missing bullets<br/>code: one per neighbor"]
    fill --> r200(["200 prediction + summary, neighbors, differences"])

    classDef code fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef llmc fill:#FAECE7,stroke:#993C1D,color:#712B13
    class nearest,context,verify,fill code
    class llm,r502 llmc
```

## Setup

### 1. Requirements

| Tool | Why | Install |
|---|---|---|
| Git | Clone the repository | `xcode-select --install` on macOS |
| uv | Python, virtual environment and dependencies | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `brew install uv` |
| Python 3.13 | Set in `.python-version` | Downloaded by uv when missing |
| Redis | Task queue for the Celery worker (API only) | `brew install redis` |

### 2. Clone and install

```bash
git clone https://github.com/hikaru-izumitani/final-project-MLOps.git
cd final-project-MLOps
uv sync                      # creates .venv and installs all dependencies, incl. pytest and ruff
uv run pytest -q             # optional check: runs without MLflow, Redis or API keys
```

Run every command below from this folder, with `uv run` in front: it uses the
project's virtual environment, so there is nothing to activate.

### 3. Configure

```bash
cp .env.example .env         # git-ignored; every setting has a default
```

Fill in the keys you need:

| Variable in `.env` | Needed for | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | `GET /predictions/{id}/explainer` (otherwise `503`) | https://console.groq.com/keys |
| `ARIZE_API_KEY`, `ARIZE_SPACE_ID` | Monitoring (otherwise it is switched off) | Arize: Settings → Account Settings → API Keys; Space settings |

Training needs no keys. Next: get the data and train the model ([Training](#training)),
then start the API ([Running the API](#running-the-api)).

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

## Running the API

### 1. Before you start

- [Setup](#setup) is done (`uv sync`, `.env`).
- Redis is running: `brew services start redis`, then `redis-cli ping` → `PONG`.
- The models are registered in MLflow (see [Training](#training)). Which model
  versions the API serves is set in `src/final_project_mlops/config.py` (`MODELS`):
  only versions listed there are loaded.

### 2. Start the services

Use three terminals, all from the project folder (Redis already runs as a
background service). Start them in this order.

```bash
# terminal 1: MLflow tracking server and model registry (http://127.0.0.1:8080)
uv run mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db

# terminal 2: Celery worker (SHAP, UMAP and Arize upload)
# --concurrency=1: see "Worker concurrency" under Background tasks
# OMP_NUM_THREADS=1: see "Performance" below
OMP_NUM_THREADS=1 uv run celery -A final_project_mlops.celery_app worker --pool=threads --concurrency=1 -l info

# terminal 3: the API (http://127.0.0.1:8000)
OMP_NUM_THREADS=1 uv run fastapi dev src/final_project_mlops/main.py
```

- The worker is ready when it logs `ready.` and `worker warm-up sba-default:2 ok`.
- The API is ready when it logs `Application startup complete.` At startup it loads
  every configured model, explainer and UMAP model (warm-up), so the first request
  is as fast as the others.
- Check `http://127.0.0.1:8000/health`: `warm_up` lists the loaded models and
  `monitoring` shows whether Arize is on.
- Without Redis, set `TASKS_EAGER=true` in `.env`: the tasks then run inside the
  API process and the worker is not needed.
- Start the API and the worker with `OMP_NUM_THREADS=1`. Without it, every
  one-row prediction starts an OpenMP thread per CPU core, and parallel requests
  fight over the CPU (see [Performance](#9-performance)). It only changes speed,
  not results.

### 3. Debug in an IDE

Swagger UI is only a browser sending HTTP, so breakpoints hit when you Execute a
request, as long as the debugger is attached to the process that serves it.

Do not debug `fastapi dev`. It starts a reloader parent and a child, and the
debugger usually attaches to the parent, so breakpoints in the request never fire.
Run without reload instead. From a terminal, in the project folder:

```bash
uv run fastapi run src/final_project_mlops/main.py --host 127.0.0.1 --port 8000
```

`run` by itself is not a command. In PyCharm it is only the parameter field:
interpreter `.venv`, working directory the project folder, module name `fastapi`,
parameters `run src/final_project_mlops/main.py --host 127.0.0.1 --port 8000`.
Debug that configuration, then open **http://127.0.0.1:8000/docs** and Execute.
VS Code or Cursor can launch the same `uv run fastapi run ...` command under the
debugger.

Start the other services first, the same way as in [Start the services](#2-start-the-services):

- **MLflow** has to be up, with the models registered, to step through a prediction.
  Without it the API still starts (`warm_up` marks the models `skipped`) and
  `/docs` opens, but `POST /predict` answers `503`.
- **Redis and the Celery worker** have to be up to step through queueing and to
  run SHAP and UMAP in the background. The API debugger stops only in the request
  process (through `enqueue_enrichment`). To stop inside `EnrichmentService`,
  either debug the worker process itself, or set `TASKS_EAGER=true` in `.env` so
  the tasks run in the API process and the worker is not needed.

### 4. Try it in Swagger UI

Open **http://127.0.0.1:8000/docs**. For each endpoint: open it, click
**Try it out**, fill in the fields, then **Execute**.

1. **Predict.** `POST /v1/{model_name}/version/{model_version}/predict` with
   `model_name` = `sba-default`, `model_version` = `2`. The request body is already
   filled with an example loan. The response (`201`) has `label`, `score`,
   `shap_values`, `embeddings` and `tasks`. Copy its `id`.
2. **Predict without waiting.** Same call with `block` = `false`: the response is
   `202` at once, with the label but `shap_values` and `embeddings` still `null`.
3. **Follow a task.** `GET /tasks/{task_id}` with one of the ids in `tasks`, e.g.
   `<id>-explanation`: `PENDING` → `STARTED` → `SUCCESS`.
4. **Read a prediction.** `GET /predictions/{prediction_id}`: the stored record,
   with SHAP values and the embedding once the tasks have finished.
5. **Explain it.** Create two or three more predictions with slightly different
   features (e.g. `no_emp`, `gross_approved`, `urban_rural`), then call
   `GET /predictions/{prediction_id}/explainer` for the first one: it adds
   `summary`, `nearest_predictions`, `differences` and `identical_inputs`.
6. **Record the outcome.** `POST /predictions/{prediction_id}/actual` with
   `{"actual": "charged_off"}` or `{"actual": "paid_in_full"}`. It is stored and sent
   to Arize, joined to the prediction by its id.

The same with curl:

```bash
curl -s -X POST "http://127.0.0.1:8000/v1/sba-default/version/2/predict?block=false" \
  -H "Content-Type: application/json" \
  -d '{"features": {"no_emp": 4, "new_business": 1, "create_job": 0, "retained_job": 0,
       "is_franchise": 0, "urban_rural": 1, "rev_line_cr": 0, "low_doc": 1,
       "gross_approved": 60000, "sba_share": 0.8, "same_state_bank": 0, "naics_sector": 45}}'
curl -s http://127.0.0.1:8000/tasks/<prediction_id>-explanation
curl -s http://127.0.0.1:8000/predictions/<prediction_id>/explainer
```

### 5. Endpoints

| Method and path | Returns |
|---|---|
| `POST /v1/{model}/version/{v}/predict` | `201` complete prediction (`block=true`, default) or `202` label and task ids (`block=false`) |
| `GET /predictions/{id}` | The stored prediction |
| `GET /predictions/{id}/explainer` | The prediction plus the LLM explanation |
| `POST /predictions/{id}/actual` | Records the ground truth and sends it to Arize |
| `GET /tasks/{task_id}` | `PENDING`, `STARTED`, `RETRY`, `SUCCESS` or `FAILURE` (always `200`) |
| `GET /health` | Loaded models and monitoring status |

Errors are JSON `{"error": "..."}`: `404` unknown model version or prediction, `409`
SHAP or embedding still running, `422` wrong features or actual, `500` SHAP or UMAP
failed, `502` LLM failed or its answer could not be verified, `503` MLflow, Redis or
the LLM not available, `504` LLM timeout.

### 6. Background tasks (Celery + Redis)

- Task ids are `<prediction_id>-explanation`, `-embedding` and `-monitoring`.
- Transient errors (MLflow or the database unreachable) are retried 3 times with
  exponential backoff; domain errors (e.g. no explainer configured) fail at once.
  Retries are safe because each task skips work that is already stored.
- Time limits: SHAP 60 s, UMAP 120 s, monitoring 30 s (soft limits). They are
  enforced by the `prefork` pool; on macOS use `--pool=threads` (or `solo`), since
  forking a process that has loaded UMAP (numba, OpenMP) is unsafe. On Linux,
  `prefork` works because the models are loaded in each child after forking.
- If Redis is down, prediction requests answer `503` within a second.
- **Worker concurrency: use `--concurrency=1` with the thread pool.** UMAP runs
  numba code, and numba's default threading layer (`workqueue`) is not thread-safe.
  With `--pool=threads --concurrency=4`, two embedding tasks can call UMAP at the
  same time, and the whole worker process exits with:
  `Numba workqueue threading layer is terminating: Concurrent access has been detected.`
  The API keeps answering, but SHAP, UMAP and the Arize upload of predictions stop
  (actuals still reach Arize, because the API sends them itself).
- **Recovery after a crash:** restart the worker. Tasks it had received but not
  finished are still in Redis (`acks_late`) and are delivered again; since every
  task skips work that is already stored, nothing is computed or sent twice.
- The tests do not catch this: they run the tasks eagerly, one at a time, in the
  test process (`TASKS_EAGER=true`). Bugs that only appear when tasks run in
  parallel need a real worker. A later fix is a lock around the UMAP call, which
  would allow a higher concurrency again.
- Settings: `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` (default
  `redis://localhost:6379/0`), `BLOCK_TIMEOUT_SECONDS` (default 30), `TASKS_EAGER`.

### 7. LLM explanation (Groq)

- **Nearest predictions:** Euclidean distance between UMAP coordinates of the **same
  model version** (UMAP preserves neighbourhoods by distance; cosine similarity is
  returned for reference only). Stored predictions with exactly the same inputs are
  counted in `identical_inputs`, with their known outcomes, instead of taking a
  neighbour slot.
- **Grounding:** the LLM receives only pre-formatted model output, feature values,
  SHAP values and neighbour differences. No free text from users reaches the prompt.
- **Verification:** an unverifiable summary is regenerated once, then rejected
  (`502`). Unverifiable or missing difference bullets are replaced by code-written
  ones, one per neighbour.
- **Responsibility:** the label comes from the model; the LLM is told not to
  approve or deny, and every response carries a fixed disclaimer.
- The endpoint is `async`: requests waiting for the LLM do not block others.
- Settings: `GROQ_API_KEY`, `LLM_MODEL` (default `openai/gpt-oss-120b`),
  `LLM_TIMEOUT_SECONDS` (default 20), `NEAREST_K` (default 3).

### 8. Monitoring (Arize)

Each completed prediction (features, label and score, SHAP values, UMAP embedding)
and each recorded actual is sent to Arize without blocking the request. The
`deployment` tag (`development`, `staging`, `production`) comes from
`ARIZE_ENVIRONMENT`, or per model version from `arize_environment` in
`config.MODELS`. Records Arize does not accept are kept, with their full payload, in
`arize_queue.jsonl`, and can be resent:

```bash
uv run python -m final_project_mlops.resend_arize
```

Set `ARIZE_ENABLED=false` to switch monitoring off.

**Replay for the drift demo.** `scripts/replay_arize.py` sends loans through the
running API (MLflow, Redis, worker and API up, Arize enabled): first the
predictions with `block=false`, then, after a pause, the actual outcomes. Send the
two periods at different times, so Arize can compare them as separate windows:

```bash
uv run python scripts/replay_arize.py baseline --n 20 --wait 30   # quick check first
uv run python scripts/replay_arize.py baseline --n 1000           # FY 2003-2004
# about an hour later
uv run python scripts/replay_arize.py replay --n 1500             # FY 2007-2009
```

The sent ids are saved in `data/replay_sent_<period>.csv`; `--actuals-only`
resends only the actuals, e.g. if the worker was still busy when they were sent.

### 9. Performance

Three scripts measure the running service (start the API and the worker with
`ARIZE_ENABLED=false` so test traffic does not reach Arize):

```bash
uv run python scripts/latency_test.py        # latency + 10 parallel clients
uv run python scripts/explainer_latency.py   # /explainer: neighbour search + LLM call
uv run python scripts/profile_predict.py     # the scoring step alone (needs MLflow only)
```

Measured on a MacBook Air (medians, SQLite, `fastapi run --workers 4`, one worker thread):

| | default | `OMP_NUM_THREADS=1` |
|---|---|---|
| sklearn `predict_proba`, one row | 2.1 ms | 0.3 ms |
| `POST /predict`, `block=false` | 13.4 ms | 4.7 ms |
| `POST /predict` × 10 parallel clients | 65 req/s | **392 req/s** |
| `GET /predictions/{id}` × 10 parallel clients | 732 req/s | 1,374 req/s |

How the bottleneck was found: predictions stayed at 50–65 req/s with 1 or 4 API
processes and with PostgreSQL instead of SQLite (reads doubled, predictions did
not move), so the database was ruled out. Profiling the scoring step showed that
`HistGradientBoostingClassifier.predict_proba` spends ~1.7 ms of a 2.1 ms one-row
call starting OpenMP threads (one per core); with several API processes these
threads oversubscribe the CPU. `OMP_NUM_THREADS=1` removes that cost.

Other measurements:

- `GET /predictions/{id}/explainer`: ~1.9 s, of which ~1.3 s is the LLM call and
  ~0.5 s the neighbour search over all stored predictions (grows with the data;
  pgvector is the next step). The free Groq tier rate-limits after a few calls in
  a row; the API answers with a clear error.
- Per task in the worker: SHAP 2–10 ms, UMAP ~5 ms of computation, Arize upload
  ~1 ms. UMAP's first call compiles with numba (seconds); this happens at warm-up.
- Memory: API and worker ~720 MB each; the MLflow server ~2.7 GB across its
  processes with default settings.

## Tests and CI

### Run the checks locally

```bash
uv run pytest                              # all tests: no MLflow server, Redis or API keys needed
uv run pytest --cov=final_project_mlops    # with a coverage report
uv run ruff check .                        # lint (add --fix to apply safe fixes)
```

The tests run Celery eagerly (in-process, `TASKS_EAGER=true` in `tests/conftest.py`)
and replace MLflow, Groq and Arize with fakes or temporary stores, so they are fast
and never call a paid or external service. Two live tests run only when their keys
are set:

```bash
set -a; source .env; set +a
GROQ_LIVE_API_KEY=$GROQ_API_KEY uv run pytest tests/test_groq_live.py -v -s
ARIZE_LIVE_API_KEY=$ARIZE_API_KEY ARIZE_LIVE_SPACE_ID=$ARIZE_SPACE_ID uv run pytest tests/test_arize_live.py -v
```

| Tool | What it checks | Configuration |
|---|---|---|
| pytest + pytest-cov | Unit, API and end-to-end tests; line coverage | `[tool.pytest.ini_options]` in `pyproject.toml` (`testpaths`, warning filters) |
| Ruff | Lint: ruff's default rule set (about 400 rules: pyflakes, pycodestyle, import order, bugbear, bandit security checks, pylint, pyupgrade …) | No config file: the defaults apply |
| SonarQube Cloud | Quality gate on new code: coverage, bugs, vulnerabilities, security hotspots, duplication | `sonar-project.properties` |

### GitHub Actions

`.github/workflows/ci.yml` runs on every pull request (opened, updated or reopened)
and on every push to `main`:

| Step | Command | Fails the build when |
|---|---|---|
| 1. Checkout | `actions/checkout@v4` with `fetch-depth: 0` | (full history, so SonarQube can tell new code from old) |
| 2. Install | `astral-sh/setup-uv@v5`, then `uv sync --frozen --dev` | `uv.lock` does not match `pyproject.toml` |
| 3. Lint | `uv run ruff check .` | any Ruff rule is violated |
| 4. Test | `uv run pytest --cov=final_project_mlops --cov-report=xml` | any test fails |
| 5. Analyse | `SonarSource/sonarqube-scan-action@v6` (reads `coverage.xml`) | the SonarQube Cloud quality gate fails |

No API keys are needed in CI: there is no `.env`, so Arize is off, the Groq tests
are skipped and Celery runs eagerly. The only secret is `SONAR_TOKEN`.

### SonarQube Cloud

The scan sends the code and `coverage.xml` to SonarQube Cloud, which reports the
quality gate on the pull request. For this project the gate has, for example,
required at least 80% coverage on new code and an A security rating on new code.

`sonar-project.properties`:

```properties
sonar.projectKey=hikaru-izumitani_final-project-MLOps
sonar.organization=hikaru-izumitani
sonar.sources=src
sonar.tests=tests
sonar.python.coverage.reportPaths=coverage.xml
```

To run the analysis in your own fork:

1. Sign in to [SonarQube Cloud](https://sonarcloud.io) with GitHub and import the
   repository. Put your own organization and project key in
   `sonar-project.properties`.
2. In the project, choose GitHub Actions as the analysis method. It shows the
   `SONAR_TOKEN` value to use.
3. In GitHub: repository **Settings → Secrets and variables → Actions → New
   repository secret**, name `SONAR_TOKEN`, value: the token.
4. Turn **Automatic Analysis** off for the project. CI-based analysis and Automatic
   Analysis cannot both run; with both on, the scan step fails with
   "You are running CI analysis while Automatic Analysis is enabled".

Without `SONAR_TOKEN`, steps 1–4 (install, lint, tests) still run; only the
SonarQube step fails.

## References

### uv
https://docs.astral.sh/uv/#installation


uv add packagename

exception
uv add --dev ruff
uv add --dev pytest
uv add --dev pytest-cov

### ruff
uv run ruff check . --fix

### uv yaml
https://docs.astral.sh/uv/guides/integration/github/#publishing-to-pypi

### Generate MLflow Model
https://mlflow.org/docs/latest/ml/getting-started/running-notebooks/

### fastapi
https://fastapi.tiangolo.com/#installation

### pytest
https://docs.pytest.org/en/stable/

### sonarqube
https://github.com/marketplace/actions/official-sonarqube-scan


### SQLAlchemy
https://docs.sqlalchemy.org/en/21/index.html

https://docs.sqlalchemy.org/en/21/orm/quickstart.html

### SBA datasets
Dataset (used for training): https://www.kaggle.com/datasets/mirbektoktogaraev/should-this-loan-be-approved-or-denied

Example notebook: https://www.kaggle.com/code/larsen0966/should-this-loan-be-approved-or-denied
