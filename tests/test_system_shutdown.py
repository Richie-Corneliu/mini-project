"""Unit tests for POST /api/v1/system/shutdown and WebGIS static hosting."""
from __future__ import annotations

import threading

from fastapi.testclient import TestClient

import src.api.server as srv


def test_shutdown_rejected_for_non_localhost():
    called = threading.Event()
    srv.register_shutdown_hook(called.set)
    try:
        for host in ("192.168.1.50", "testclient"):
            client = TestClient(srv.app, client=(host, 50000))
            res = client.post("/api/v1/system/shutdown")
            assert res.status_code == 403
        assert not called.is_set()
    finally:
        srv.register_shutdown_hook(None)


def test_shutdown_allowed_for_localhost_ipv4_and_ipv6():
    for host in ("127.0.0.1", "::1"):
        called = threading.Event()
        srv.register_shutdown_hook(called.set)
        try:
            client = TestClient(srv.app, client=(host, 50000))
            res = client.post("/api/v1/system/shutdown")
            assert res.status_code == 200
            assert res.json() == {"status": "shutting_down"}
            assert called.is_set()
        finally:
            srv.register_shutdown_hook(None)


def test_shutdown_returns_503_without_hook():
    srv.register_shutdown_hook(None)
    client = TestClient(srv.app, client=("127.0.0.1", 50000))
    res = client.post("/api/v1/system/shutdown")
    assert res.status_code == 503


def test_root_serves_dashboard_and_status_endpoint():
    client = TestClient(srv.app)
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "text/html" in res_root.headers.get("content-type", "")
    assert "SMART ATCS BANYUMAS" in res_root.text

    res_status = client.get("/api/v1/status")
    assert res_status.status_code == 200
    body = res_status.json()
    assert body["status"] == "active"
    assert isinstance(body["nodes"], list)
