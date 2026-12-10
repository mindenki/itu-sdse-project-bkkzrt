# Vial impurity classification - MLOps pipeline

ITU BDS MLOps 2026 exam project. A small CNN classifies images of pharmaceutical
vials as **clean (0)** or **defective (1)**; the model is trained, validated and
deployed to Azure Container Apps by a Dagger (Go) pipeline orchestrated from
GitHub Actions.

- Assignment: [docs/TASK.md](docs/TASK.md)
- Dataset: [docs/pharmaceutical-vial-dataset.md](docs/pharmaceutical-vial-dataset.md)
- Original monolithic notebooks (reference only): [notebooks/](notebooks/)

## Project organization

Based on the [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) template.

```
├── .github/workflows
│   └── pipeline.yaml      <- GitHub Actions: `check` on pull requests, `run` (train + deploy) on main
├── Makefile               <- Convenience commands (`make data`, `make train`, `make test`, ...)
├── README.md
├── dagger.json            <- Dagger module definition (the pipeline lives in dagger/)
├── pyproject.toml         <- Package metadata, dependencies, ruff/pyright/pytest config
├── uv.lock                <- Locked dependency versions (uv)
├── dagger                 <- CI/CD pipeline in Go (Dagger)
│   ├── main.go            <- The Dagger API only: each function hands over to its subdomain
│   ├── checks             <- Lint, type check, Python and Go tests (what pull requests run)
│   ├── training           <- Training image, data download, training (notebook 01)
│   ├── promotion          <- Compare with Production, validate, decide whether to deploy (notebook 02)
│   ├── serving            <- Serving image
│   ├── smoke              <- Smoke tests of a serving image or a deployed app
│   ├── hosting            <- Publish to GitHub Container Registry, deploy to Azure Container Apps
│   ├── azure              <- Azure login (GitHub OIDC), app update
│   ├── pipeline           <- The whole chain (`dagger call run`)
│   ├── config             <- Settings the packages share (images, paths, port)
│   └── tests              <- Go tests of the packages (go test)
├── data
│   └── raw
│       └── images
│           ├── train      <- 730 training images; metadata.csv is DVC-tracked
│           └── test       <- 10 held-out test images; metadata.csv is DVC-tracked
├── docs                   <- Assignment, dataset documentation, diagrams
├── infra/azure            <- Azure setup guide and Container App spec
├── models                 <- Exported MLflow pyfunc model (models/model), not in git
├── notebooks              <- Original training/deployment notebooks (reference)
├── scripts                <- Pipeline steps: model comparison/promotion and model validation
├── tests                  <- pytest test suite (Python code)
└── vial_classifier        <- Source code
    ├── config.py          <- Paths, data source, hyperparameters, serving settings
    ├── dataset.py         <- Download images, Dataset class, stratified split, loaders
    ├── features.py        <- Image transforms and dataset statistics
    ├── modeling
    │   ├── Dockerfile         <- Training image
    │   ├── model.py           <- SimpleCNN architecture
    │   ├── train.py           <- Training entry point (MLflow logging + registration)
    │   ├── evaluate.py        <- Test-set evaluation
    │   ├── drift_baseline.py  <- Baseline statistics for drift detection
    │   ├── wrapper.py         <- MLflow pyfunc serving wrapper (inference logging)
    │   ├── registry.py        <- Model selection, promotion and export to models/model
    │   └── predict.py         <- Batch inference with the exported model
    ├── monitoring
    │   └── drift.py       <- KS-test drift detection over the inference log
    └── serving
        ├── Dockerfile         <- Serving image (the pipeline adds the model)
        ├── app.py             <- FastAPI app: /health, /invocations, /infer, /version, /drift
        └── check_endpoint.py  <- Manual check of a running endpoint
```

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync                # create .venv and install all dependencies (incl. dev tools)
make data              # dvc pull the metadata, then download the images
make train             # train the CNN, log to mlflow-state/
make export            # promote the best model and export it to models/model
make test              # run the test suite
make lint              # ruff format check + lint
```

On Linux (CI, Dagger, Docker) torch is installed from the CPU-only PyTorch index.

## Pipeline

GitHub Actions runs Dagger checks (Ruff, Pyright, Python tests and Go tests) on every
pull request and merge to `main`. The expensive training/comparison/deployment pipeline
runs only after a merged PR is labelled `train` or `hotfix`, or when manually started
from the Actions tab. Add the `train` label to a PR that changes model, data, training,
or deployment behaviour; use `hotfix` when a serving-code fix must be deployed even if
the model score does not improve.

### GitHub workflow

- **Pull request to `main`** runs the `check` job: `dagger call check` (lint, type check, Python and Go tests).
- **Push to `main`** (a merged PR) runs `check`, then `train-gate`. The `pipeline` job (`dagger call run`: check, train, compare, validate, deploy if better) runs only if the merged PR has the `train` or `hotfix` label; otherwise training is skipped.
- **Manual run** (`workflow_dispatch`) runs `check`, then the `pipeline` job directly, with the options `force_deploy` and `reset_registry`.

Main runs are serialised (only one run on main happens at a time) and never cancelled (cancel-in-progress: false), because of the MLflow registry. Each main run restores the mlflow-state saved by the last successful run on `main`, trains, compares the new model against the Production model in that state, and saves it again.
The `mlflow-state` artifact (kept 90 days) is restored at the start and saved at the end. `reset_registry` starts from an empty registry if it has expired.

### Dagger functions

- `check`: `lint`, `typecheck`, `test` (pytest) and `go-test`; what pull requests must pass.
- `train`: download the data, train the CNN, log to MLflow (`--epochs` / `--limit` for quick runs).
- `compare`: compare with the Production model, promote if better, export it, validate it.
- `serve-image`: build the serving image from `vial_classifier/serving/Dockerfile` with the model baked in.
- `smoke-test`: start a serving image and check its endpoints.
- `with-registry`, `with-azure`, `publish`, `deploy`, `verify-deployment`: set the registry and the Azure target, push the image to GHCR, update the Container App, verify it.
- `run`: the whole chain above; its outputs are written locally with `export --path out`.

### Promotion and validation

1. **Train** - the best run is the one with the highest test F1-score.
2. **Compare** (`scripts/compare_models.py`) - the candidate's test F1 is compared with the Production model's. A better model is promoted to Production; otherwise Production is kept.
   The outcome is written to `decision.json`.
3. **Validate** (`scripts/validate_model.py`) - the exported model predicts the 10 held-out
   test images and must reproduce `tests/fixtures/expected_predictions.csv`: same classes and confidences within 1e-3. A failure stops the pipeline - `promotion.CheckValidation` returns an error if validation fails, so run stops before publishing or deploying anything.
4. **Deploy** - only if the model was promoted, a manual run set `force_deploy`, or the merged pull request has the `hotfix` label (for serving-code changes that keep the same model).

### Artifacts

The exported pyfunc model is uploaded as the `model` artifact (7 days). Each run's step summary shows `decision.json`, the model metrics, the validation result and `deployment.json`.

## Deployment and monitoring

The model is served by a Docker image (`vial_classifier/serving/Dockerfile`) on **Azure Container
Apps**, pulled from the **GitHub Container Registry** (a public package). The pipeline pushes with the workflow's `GITHUB_TOKEN` and logs in to Azure with GitHub's OIDC token, so no password is stored. See [infra/azure/README.md](infra/azure/README.md) for the resources and settings.

On a deploy the pipeline:

1. builds the image for `linux/amd64` and smoke-tests it before it leaves the pipeline;
2. pushes it to `ghcr.io/mindenki/itu-sdse-project-bkkzrt/model-serve:sha-<commit>`;
3. points the Container App at the image by digest (`repo@sha256:...`);
4. waits until the live app reports the new model version on `/version`, then smoke-tests it.

Single-revision mode keeps the old revision serving until the new one is healthy.

Live app: https://bkk-zrt.whitedesert-e136af64.swedencentral.azurecontainerapps.io

- `GET /health`: `ok` once the model is loaded, 503 while loading.
- `POST /invocations` and `POST /infer`
- `GET /version`: served model version and training time.
- `GET /drift?days=7`: drift report over the logged requests of the last N days.

### Drift monitoring

The wrapper logs every prediction (confidence and class). `/drift` compares the last N days with the baseline statistics computed at training time, using two-sample KS tests on the confidences and on the predicted-class distribution (p < 0.05 means drift). Shift of the mean confidence above 0.1 counts as drift, too.

Retraining is **not triggered automatically** yet: when `/drift` reports `overall_drift_detected`, run the `Pipeline` workflow manually (Actions → Run workflow).
