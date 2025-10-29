from fastapi.testclient import TestClient
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import app
client = TestClient(app)

def test_get_algorithms():
    response = client.get("/api/v1/algorithms")
    assert response.status_code == 200
    assert "algorithms" in response.json()["data"]