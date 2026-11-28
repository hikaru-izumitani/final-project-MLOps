# mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db
#
# Step 2 of 2: register the SHAP explainer and the UMAP embedding for the model
# chosen by select_sba_model.py, in the style of generate_regression_model.py.
#   uv run python -m final_project_mlops.training.generate_sba_model
from __future__ import annotations

import pickle
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.pyfunc import PythonModel
from mlflow.tracking import MlflowClient

from final_project_mlops.training.sba import (
    FEATURES,
    THRESHOLD,
    YEAR,
    clean,
    make_explainer,
    shap_frame,
    time_split,
)
from final_project_mlops.training.select_sba_model import (
    CSV_PATH,
    FIRST_FY,
    LAST_FY,
    REGISTERED_MODEL_NAME,
    TEST_UNTIL,
    TRACKING_URI,
    TRAIN_UNTIL,
    VALID_UNTIL,
)

# ----------------------------
# Configuration
# ----------------------------
EXPERIMENT_NAME = "sba-default"
REGISTERED_EXPLAINER_NAME = "sba-default-explainer"
REGISTERED_EMBEDDING_NAME = "sba-default-umap"
MODEL_VERSION = None          # None = latest registered version of sba-default

SHAP_BACKGROUND_SIZE = 200    # only used when the winner is not a tree model
UMAP_SAMPLE_SIZE = 20_000
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_N_COMPONENTS = 3


# Define a custom pyfunc model
class SHAPModel(PythonModel):
    def load_context(self, context):
        with open(context.artifacts["model"], "rb") as fin:
            self.model = pickle.load(fin)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        # SHAP values for the 'default' class, one column per feature
        return shap_frame(self.model, model_input)


class EmbeddingModel(PythonModel):
    def load_context(self, context):
        with open(context.artifacts["model"], "rb") as fin:
            self.scaler, self.model = pickle.load(fin)
        # UMAP compiles with numba on its first transform (tens of seconds).
        # Warm up here so the first real request does not time out.
        self.model.transform(self.scaler.transform(np.zeros((1, len(FEATURES)))))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        x = self.scaler.transform(model_input[FEATURES].fillna(0).to_numpy())
        return pd.DataFrame(self.model.transform(x), columns=["x", "y", "z"])


def main() -> None:
    import umap
    from sklearn.preprocessing import StandardScaler

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # ----------------------------
    # Load the chosen model and the same training years
    # ----------------------------
    version = MODEL_VERSION or max(
        int(v.version) for v in MlflowClient().search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    )
    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version}")
    print(f"Using {REGISTERED_MODEL_NAME} version {version}: {type(model).__name__}")

    data = clean(pd.read_csv(CSV_PATH, low_memory=False))
    data = data[data[YEAR].between(FIRST_FY, LAST_FY)]
    train, _, test, _ = time_split(data, TRAIN_UNTIL, VALID_UNTIL, TEST_UNTIL)
    X_train, X_test = train[FEATURES], test[FEATURES]
    example = X_test.sample(n=10, random_state=123)

    with mlflow.start_run(run_name=f"explainer-embedding-v{version}"):
        mlflow.log_param("model_version", version)

        # ----------------------------
        # Log an explainer
        # ----------------------------
        background = X_train.dropna().sample(SHAP_BACKGROUND_SIZE, random_state=42)
        explainer = make_explainer(model, background)

        with TemporaryDirectory() as temp_dir:
            local_path = temp_dir + "/explainer.pkl"
            with open(local_path, "wb") as fout:
                pickle.dump(explainer, fout)

            response = mlflow.pyfunc.log_model(
                name="model-explainer",
                python_model=SHAPModel(),
                artifacts={"model": local_path},
                input_example=example,
                signature=infer_signature(example, shap_frame(explainer, example)),
                extra_pip_requirements=["shap"],
                registered_model_name=REGISTERED_EXPLAINER_NAME,
            )
            explainer_version = response.registered_model_version
            print(f"Set explainer_path to {REGISTERED_EXPLAINER_NAME}/{explainer_version}")

        # ----------------------------
        # Log an embedding
        # ----------------------------
        sample = X_train.sample(min(UMAP_SAMPLE_SIZE, len(X_train)), random_state=42).fillna(0)
        scaler = StandardScaler().fit(sample.to_numpy())
        reducer = umap.UMAP(
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            n_components=UMAP_N_COMPONENTS,
            random_state=42,
            n_jobs=1,                    # a fixed random_state already forces one thread
            compatibility_layout=True,   # keep the 0.5.x layout explicitly
        )
        reducer.fit(scaler.transform(sample.to_numpy()))

        with TemporaryDirectory() as temp_dir:
            local_path = temp_dir + "/embedding.pkl"
            with open(local_path, "wb") as fout:
                pickle.dump((scaler, reducer), fout)

            embedded = reducer.transform(scaler.transform(example.fillna(0).to_numpy()))
            response = mlflow.pyfunc.log_model(
                name="model-embedding",
                python_model=EmbeddingModel(),
                artifacts={"model": local_path},
                input_example=example,
                signature=infer_signature(example, pd.DataFrame(embedded, columns=["x", "y", "z"])),
                extra_pip_requirements=["umap-learn"],
                registered_model_name=REGISTERED_EMBEDDING_NAME,
            )
            embedding_version = response.registered_model_version
            print(f"Set embedding_path to {REGISTERED_EMBEDDING_NAME}/{embedding_version}")

    print("MODELS entry for config.py:")
    print(f"""    "{REGISTERED_MODEL_NAME}": {{
        "{version}": {{
            "model_type": "BINARY_CLASSIFICATION",
            "mlflow_flavor": "pyfunc",
            "explainer_path": "{REGISTERED_EXPLAINER_NAME}/{explainer_version}",
            "embedding_path": "{REGISTERED_EMBEDDING_NAME}/{embedding_version}",
            "labels": ["paid_in_full", "charged_off"],
            "threshold": {THRESHOLD},
        }}
    }},""")


if __name__ == "__main__":
    main()
