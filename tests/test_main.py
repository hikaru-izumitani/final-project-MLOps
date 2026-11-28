from fastapi.testclient import TestClient

from final_project_mlops.main import app, get_model

client = TestClient(app)


class FakeModel:
    """Stands in for the MLflow model, so no MLflow server is needed."""

    def predict(self, rows):
        return [1 for _ in rows]


def test_read_root():
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {"Hello": "World"}


def test_predict_and_get_with_fake_model():
    app.dependency_overrides[get_model] = lambda: FakeModel()
    try:
        created = client.post("/predict", json=[5.1, 3.5, 1.4, 0.2])
        assert created.status_code == 200
        assert created.json()["prediction"] == 1

        fetched = client.get(f"/predict/{created.json()['prediction_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["features"] == [5.1, 3.5, 1.4, 0.2]
    finally:
        app.dependency_overrides.clear()


def test_get_missing_prediction_returns_404():
    assert client.get("/predict/999999").status_code == 404
