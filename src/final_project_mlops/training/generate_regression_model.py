# mlflow server --port 8080 --backend-store-uri sqlite:///mlruns.db
#
# Regression model for the API (California housing), adapted from the course's
# generate_regression_model.py. Same model, same three registrations:
#   california-housing            DecisionTreeRegressor
#   california-housing-explainer  SHAP explainer (pyfunc)
#   california-housing-umap       UMAP 3D embedding (pyfunc)
# Changes from the course script: the work is inside main() so the module can be
# imported by tests and CI, data loading is in load_data() so tests can replace
# the download, and log_model uses name= (MLflow 3) instead of artifact_path=.
#
#   uv run python -m final_project_mlops.training.generate_regression_model
from __future__ import annotations

import pickle
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.pyfunc import PythonModel
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# ----------------------------
# Configuration
# ----------------------------
TRACKING_URI = "http://127.0.0.1:8080"
EXPERIMENT_NAME = "california-housing"
REGISTERED_MODEL_NAME = "california-housing"
REGISTERED_EXPLAINER_NAME = "california-housing-explainer"
REGISTERED_EMBEDDING_NAME = "california-housing-umap"

UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_N_COMPONENTS = 3


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Features X and target y (median house value in $100,000s).
    Downloads the data on first use; tests replace this function."""
    housing = fetch_california_housing()
    X = pd.DataFrame(housing.data, columns=housing.feature_names)
    y = pd.Series(housing.target, name="MedHouseVal")
    return X, y


# Define a custom pyfunc model
class SHAPModel(PythonModel):
    def load_context(self, context):
        # Load the SHAP explainer
        with open(context.artifacts["model"], "rb") as fin:
            self.model = pickle.load(fin)

    def predict(self, context, model_input: pd.DataFrame, params=None):
        # Calculate SHAP values
        return self.model.shap_values(model_input)


class EmbeddingModel(PythonModel):
    def load_context(self, context):
        # Load the fitted embedding model
        with open(context.artifacts["model"], "rb") as fin:
            self.model = pickle.load(fin)

    def predict(self, context, model_input: pd.DataFrame, params=None):
        # Project inputs onto the fitted embedding
        return self.model.transform(model_input)


def main() -> None:
    import shap
    import umap

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # ----------------------------
    # Load dataset
    # ----------------------------
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ----------------------------
    # Train + Log
    # ----------------------------
    with mlflow.start_run() as run:
        model = DecisionTreeRegressor(random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # Metrics
        mse = mean_squared_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        # Log parameters
        mlflow.log_param("model_type", "DecisionTreeRegressor")

        # Log metrics
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2", r2)

        # Log model with signature
        signature = infer_signature(X_train, model.predict(X_train))

        logged_model = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        print(f"Registered {REGISTERED_MODEL_NAME} version {logged_model.registered_model_version}")

        run_id = run.info.run_id

        example = X_test.fillna(0).sample(n=min(10, len(X_test)), random_state=123)

        # log an explainer
        explainer = shap.Explainer(model)

        with TemporaryDirectory() as temp_dir:
            local_path = temp_dir + "/explainer.pkl"

            with open(local_path, "wb") as fout:
                pickle.dump(explainer, fout)

            response = mlflow.pyfunc.log_model(
                name="model-explainer",
                python_model=SHAPModel(),
                artifacts={"model": local_path},
                input_example=example,
                signature=infer_signature(model_input=X_test, model_output=explainer.shap_values(X_test)),
                extra_pip_requirements=["shap"],
                registered_model_name=REGISTERED_EXPLAINER_NAME,
            )
            print(f"Set explainer_path to {REGISTERED_EXPLAINER_NAME}/{response.registered_model_version}")

        # log an embedding
        reducer = umap.UMAP(
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            n_components=UMAP_N_COMPONENTS,
            random_state=42,
            n_jobs=1,                    # a fixed random_state already forces one thread
            compatibility_layout=True,   # keep the 0.5.x layout explicitly
        )
        reducer.fit(X_train)

        with TemporaryDirectory() as temp_dir:
            local_path = temp_dir + "/embedding.pkl"
            with open(local_path, "wb") as fout:
                pickle.dump(reducer, fout)

            embedded = reducer.transform(X_test)
            response = mlflow.pyfunc.log_model(
                name="model-embedding",
                python_model=EmbeddingModel(),
                artifacts={"model": local_path},
                input_example=example,
                signature=infer_signature(model_input=X_test, model_output=embedded),
                extra_pip_requirements=["umap-learn"],
                registered_model_name=REGISTERED_EMBEDDING_NAME,
            )
            print(f"Set embedding_path to {REGISTERED_EMBEDDING_NAME}/{response.registered_model_version}")

    print(f"Run logged with ID: {run_id}")
    print("config.MODELS entry:")
    print(f'    "{REGISTERED_MODEL_NAME}": {{"model_type": "REGRESSION"}},')


if __name__ == "__main__":
    main()
