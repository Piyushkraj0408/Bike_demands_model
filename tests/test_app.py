from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200


def test_predict():
    response = client.post(
        "/predict",
        json={
            "temperature": 25.5,
            "humidity": 60,
            "hour": 14,
            "weekday": "Monday",
            "holiday_flag": 0
        }
    )

    assert response.status_code == 200
    assert "prediction" in response.json()


def test_invalid_input():
    response = client.post(
        "/predict",
        json={
            "temperature": "hello",
            "humidity": 60,
            "hour": 14,
            "weekday": "Monday",
            "holiday_flag": 0
        }
    )

    assert response.status_code == 422