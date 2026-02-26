"""Tests for dashboard API server."""

from fastapi.testclient import TestClient

from dashboard.server import app

client = TestClient(app)


def test_index_page():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "html" in resp.headers["content-type"]


def test_profiles_endpoint():
    resp = client.get("/api/profiles")
    assert resp.status_code == 200
    body = resp.json()
    assert "profiles" in body
    assert "nvlink" in body["profiles"]


def test_simulate_default():
    resp = client.post("/api/simulate", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert "ddp" in body
    assert "fsdp" in body


def test_simulate_custom():
    resp = client.post(
        "/api/simulate",
        json={"num_gpus": 2, "profile": "ethernet", "num_steps": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["ddp"]["steps"]) == 2


def test_simulate_ddp_has_timeline():
    resp = client.post("/api/simulate", json={})
    body = resp.json()
    timeline = body["ddp"]["timeline"]
    assert isinstance(timeline, list)
    assert len(timeline) > 0
    # Each entry should have segments
    assert "segments" in timeline[0]


def test_simulate_memory_comparison():
    resp = client.post("/api/simulate", json={})
    body = resp.json()
    assert body["ddp"]["memory"]["total_mb"] > 0
    assert body["fsdp"]["memory"]["total_mb"] > 0
