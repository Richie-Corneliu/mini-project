"""Unit tests for Stage 1 Multi-Direction Counting (zones, counter, StatsStore, API & CSV)."""
from __future__ import annotations

import csv
import io
import json
import time

import numpy as np
import pytest
import supervision as sv
from fastapi.testclient import TestClient

import src.api.server as srv
from src.core.zone_counter import ZoneCounter
from src.ui.renderer import Renderer
from src.utils.stats_store import StatsStore, fold_slot_counts, seed_counter, today_wib
from src.utils.zone_store import normalize_zones, read_raw_nodes, save_zones

client = TestClient(srv.app)


def _dets(boxes, classes, tid):
    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        confidence=np.full(len(boxes), 0.9, dtype=np.float32),
        class_id=np.asarray(classes, dtype=np.int32),
        tracker_id=np.asarray(tid, dtype=np.int64),
    )


def _csv_rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))


# ---------------------------------------------------------------------------
# 1. zone_store.py normalization & atomic persistence
# ---------------------------------------------------------------------------

def test_zone_store_normalizes_legacy_and_labeled_zones(tmp_path):
    legacy_single = [[[10, 20], [110, 20], [110, 120], [10, 120]]]
    norm_legacy = normalize_zones(legacy_single)
    assert len(norm_legacy) == 1
    assert norm_legacy[0]["id"] == "zone_1"
    assert norm_legacy[0]["name"] == "Utama"
    assert norm_legacy[0]["direction"] == "all"
    assert norm_legacy[0]["color"] == "#eab308"
    assert norm_legacy[0]["points"] == [[10, 20], [110, 20], [110, 120], [10, 120]]
    assert norm_legacy[0]["polygon"] == [[10, 20], [110, 20], [110, 120], [10, 120]]

    # Flat single polygon also supported
    norm_flat = normalize_zones([[10, 20], [110, 20], [110, 120]])
    assert len(norm_flat) == 1
    assert norm_flat[0]["id"] == "zone_1"
    assert norm_flat[0]["name"] == "Utama"

    # Labeled dicts: auto-id, palette colors, direction validation
    labeled = [
        {"name": "Arah ke Alun-Alun", "direction": "down", "points": [[0, 0], [300, 0], [300, 300], [0, 300]]},
        {"id": "custom_up", "name": "Arah ke Sokaraja", "direction": "up", "color": "#38BDF8",
         "points": [[0, 0], [300, 0], [300, 300], [0, 300]]},
    ]
    norm_new = normalize_zones(labeled)
    assert norm_new[0]["id"] == "zone_1"
    assert norm_new[0]["color"] == "#22c55e"
    assert norm_new[1]["id"] == "custom_up"
    assert norm_new[1]["color"] == "#38bdf8"

    # Validation errors
    with pytest.raises(ValueError):
        normalize_zones([{"name": "   ", "direction": "up", "points": [[0, 0], [10, 0], [10, 10]]}])
    with pytest.raises(ValueError):
        normalize_zones([{"name": "Test", "direction": "diagonal", "points": [[0, 0], [10, 0], [10, 10]]}])
    with pytest.raises(ValueError):
        normalize_zones([{"name": "Test", "direction": "all", "points": [[0, 0], [10, 0]]}])

    # Atomic save_zones + read_raw_nodes round-trip
    nodes_file = tmp_path / "nodes.yaml"
    nodes_file.write_text(
        "nodes:\n- id: node_01\n  nama: Jalan Jenderal Sudirman\n  lat: -7.42\n  lng: 109.23\n"
        "  zones:\n  - [[[10, 20], [110, 20], [110, 120]]]\n",
        encoding="utf-8",
    )
    saved = save_zones("node_01", labeled, path=nodes_file)
    assert len(saved) == 2
    reread = read_raw_nodes(path=nodes_file)
    assert reread[0]["zones"][0]["name"] == "Arah ke Alun-Alun"
    assert reread[0]["zones"][1]["name"] == "Arah ke Sokaraja"
    assert not (tmp_path / "nodes.yaml.tmp").exists()


# ---------------------------------------------------------------------------
# 2. ZoneCounter overlapping opposite-direction zones & rendering
# ---------------------------------------------------------------------------

def test_zone_counter_overlapping_opposite_directions_no_double_count():
    poly = [[100, 100], [500, 100], [500, 500], [100, 500]]
    zones = [
        {"id": "z_down", "name": "Arah ke Alun-Alun", "direction": "down", "color": "#22c55e", "points": poly},
        {"id": "z_up", "name": "Arah ke Sokaraja", "direction": "up", "color": "#38bdf8", "points": poly},
    ]
    zc = ZoneCounter(
        zones,
        class_labels={2: "mobil", 3: "motor", 5: "truk/bus", 7: "truk/bus"},
        min_displacement_px=20.0,
        dedup_cooldown_sec=0.0,
        min_track_frames=2,
    )
    t = time.monotonic()

    # Track 1 (truk) moves DOWN -> counts ONLY in "Arah ke Alun-Alun"
    zc.update(_dets([[250, 50, 290, 90]], [7], tid=[1]), now=t)
    ev1 = zc.update(_dets([[250, 200, 290, 240]], [7], tid=[1]), now=t + 0.1)
    assert len(ev1) == 1
    assert ev1[0]["zone_name"] == "Arah ke Alun-Alun"
    # Subsequent frame still inside both overlapping polygons must NOT count in second zone
    ev1_again = zc.update(_dets([[250, 250, 290, 290]], [7], tid=[1]), now=t + 0.2)
    assert ev1_again == []

    # Track 2 (motor) moves UP -> counts ONLY in "Arah ke Sokaraja"
    zc.update(_dets([[320, 520, 340, 540]], [3], tid=[2]), now=t + 1.0)
    ev2 = zc.update(_dets([[320, 350, 340, 370]], [3], tid=[2]), now=t + 1.1)
    assert len(ev2) == 1
    assert ev2[0]["zone_name"] == "Arah ke Sokaraja"

    # Track 3 moves LEFT (matches neither down nor up) -> suppressed_direction += 1
    zc.update(_dets([[520, 250, 560, 290]], [2], tid=[3]), now=t + 2.0)
    ev3 = zc.update(_dets([[350, 250, 390, 290]], [2], tid=[3]), now=t + 2.1)
    assert ev3 == []
    assert zc.suppressed_direction == 1

    assert zc.total == 2
    assert dict(zc.total_by_class) == {"truk/bus": 1, "motor": 1}
    assert zc.get_counts_by_direction() == {
        "Arah ke Alun-Alun": {"motor": 0, "mobil": 0, "truk": 1},
        "Arah ke Sokaraja": {"motor": 1, "mobil": 0, "truk": 0},
    }

    # Re-attribution mid-zone (truck -> car) updates counts_by_direction atomically without changing total
    re = zc._reattribute(0, 1, 2, 0.9, 270.0, 270.0, t + 0.3)
    assert re is not None
    assert zc.total == 2
    assert zc.get_counts_by_direction()["Arah ke Alun-Alun"] == {"motor": 0, "mobil": 1, "truk": 0}

    # Overlay rendering (both ZoneCounter.draw_zones and Renderer.draw) succeeds
    frame = np.zeros((600, 600, 3), dtype=np.uint8)
    zc.draw_zones(frame)
    assert frame.sum() > 0

    frame2 = np.zeros((600, 600, 3), dtype=np.uint8)
    Renderer(zc.zones, counter=zc).draw(frame2, None, dict(zc.total_by_class))
    assert frame2.sum() > 0


# ---------------------------------------------------------------------------
# 3. StatsStore persistence & backward compatibility
# ---------------------------------------------------------------------------

def test_stats_store_by_direction_persistence_and_legacy_reload(tmp_path):
    path = tmp_path / "daily_stats.json"
    store = StatsStore(path, min_persist_uptime_seconds=0.0)
    store.load()

    poly = [[0, 0], [400, 0], [400, 400], [0, 400]]
    zc = ZoneCounter(
        [
            {"name": "Arah ke Alun-Alun", "direction": "down", "points": poly},
            {"name": "Arah ke Sokaraja", "direction": "up", "points": poly},
        ],
        class_labels={2: "mobil", 3: "motor", 7: "truk/bus"},
        min_displacement_px=15.0,
        dedup_cooldown_sec=0.0,
        min_track_frames=1,
    )
    t = time.monotonic()
    zc.update(_dets([[100, 20, 140, 60]], [2], tid=[1]), now=t)
    ev1 = zc.update(_dets([[100, 120, 140, 160]], [2], tid=[1]), now=t + 0.1)
    zc.update(_dets([[200, 360, 220, 380]], [3], tid=[2]), now=t + 0.2)
    ev2 = zc.update(_dets([[200, 200, 220, 220]], [3], tid=[2]), now=t + 0.3)

    hourly, slots = {}, {}
    fold_slot_counts(slots, hourly, ev1 + ev2, slot="08:00")
    store.record(
        "node_01", zc, hourly,
        slot_counts=slots, session_starts=["08:00"],
        by_direction=zc.get_counts_by_direction(),
    )
    store.save(force=True)

    reloaded = StatsStore(path)
    reloaded.load()
    node = reloaded.node("node_01")
    assert node["by_direction"] == {
        "Arah ke Alun-Alun": {"motor": 0, "mobil": 1, "truk": 0},
        "Arah ke Sokaraja": {"motor": 1, "mobil": 0, "truk": 0},
    }
    assert node["slot_counts"]["08:00"]["by_direction"] == {
        "Arah ke Alun-Alun": {"motor": 0, "mobil": 1, "truk": 0},
        "Arah ke Sokaraja": {"motor": 1, "mobil": 0, "truk": 0},
    }

    # seed_counter restores counts_by_direction
    zc2 = ZoneCounter(
        [{"name": "Arah ke Alun-Alun", "direction": "down", "points": poly}],
        class_labels={2: "mobil", 3: "motor", 7: "truk/bus"},
    )
    seed_counter(zc2, node)
    assert zc2.get_counts_by_direction()["Arah ke Alun-Alun"]["mobil"] == 1

    # Legacy daily_stats.json without by_direction loads cleanly
    legacy_path = tmp_path / "legacy_stats.json"
    legacy_path.write_text(json.dumps({
        "date": today_wib(),
        "updated_at": "2026-12-08T10:00:00+07:00",
        "nodes": {
            "node_legacy": {
                "total": 10,
                "counts": {"motor": 6, "mobil": 3, "truk": 1},
                "hourly_counts": {"09": {"motor": 6, "mobil": 3, "truk": 1}},
                "slot_counts": {"09:00": {"motor": 6, "mobil": 3, "truk": 1, "total": 10}},
                "session_starts": ["09:00"],
            }
        },
    }), encoding="utf-8")
    legacy_store = StatsStore(legacy_path)
    legacy_store.load()
    ln = legacy_store.node("node_legacy")
    assert ln["total"] == 10
    assert ln["by_direction"] == {}
    assert "by_direction" not in ln["slot_counts"]["09:00"]


# ---------------------------------------------------------------------------
# 4. API endpoints & CSV row-per-direction export
# ---------------------------------------------------------------------------

def test_api_zones_endpoints_and_csv_row_per_direction(monkeypatch, tmp_path):
    nodes_file = tmp_path / "nodes.yaml"
    nodes_file.write_text(
        "nodes:\n"
        "- id: dir_node\n"
        "  nama: Jl Jenderal Sudirman\n"
        "  lat: -7.42\n"
        "  lng: 109.23\n"
        "  source: 0\n"
        "  zones:\n"
        "  - [[10, 10], [200, 10], [200, 200], [10, 200]]\n",
        encoding="utf-8",
    )
    hook_calls = []
    srv.register_zone_update_hook(lambda nid, zs: hook_calls.append((nid, zs)), nodes_path=nodes_file)
    monkeypatch.delenv("ATCS_API_KEY", raising=False)
    srv.nodes_state.pop("dir_node", None)

    try:
        # GET /api/v1/nodes normalizes legacy zone on read
        r_nodes = client.get("/api/v1/nodes")
        assert r_nodes.status_code == 200
        n0 = r_nodes.json()["nodes"][0]
        assert n0["zones"][0]["name"] == "Utama"
        assert n0["zones"][0]["direction"] == "all"

        # PUT /api/v1/nodes/{id}/zones saves labeled zones & triggers hook
        new_zones = [
            {"id": "z1", "name": "Arah ke Alun-Alun", "direction": "down", "color": "#22c55e",
             "points": [[100, 100], [400, 100], [400, 400], [100, 400]]},
            {"id": "z2", "name": "Arah ke Sokaraja", "direction": "up", "color": "#38bdf8",
             "points": [[100, 100], [400, 100], [400, 400], [100, 400]]},
        ]
        r_put = client.put("/api/v1/nodes/dir_node/zones", json={"zones": new_zones})
        assert r_put.status_code == 200
        assert r_put.json()["applied"] is True
        assert len(r_put.json()["zones"]) == 2
        assert hook_calls[-1][0] == "dir_node"

        # POST /api/v1/nodes/{id}/zones accepts legacy polygon payload too
        r_post_legacy = client.post(
            "/api/v1/nodes/dir_node/zones",
            json={"points": [[20, 20], [300, 20], [300, 300], [20, 300]]},
        )
        assert r_post_legacy.status_code == 200
        assert r_post_legacy.json()["zones"][0]["name"] == "Utama"

        # Restore 2-direction zones for CSV export ordering check
        client.put("/api/v1/nodes/dir_node/zones", json={"zones": new_zones})

        # Seed live state with both multi-direction slot and legacy slot (no by_direction)
        srv.seed_node_data("dir_node", {
            "motor": 10, "mobil": 5, "truk": 2,
            "by_direction": {
                "Arah ke Alun-Alun": {"motor": 4, "mobil": 2, "truk": 1},
                "Arah ke Sokaraja": {"motor": 3, "mobil": 2, "truk": 0},
            },
            "hourly_counts": {
                "08": {"motor": 7, "mobil": 4, "truk": 1},
                "09": {"motor": 3, "mobil": 1, "truk": 1},
            },
            "slot_counts": {
                "08:00": {
                    "motor": 7, "mobil": 4, "truk": 1, "total": 12,
                    "by_direction": {
                        "Arah ke Sokaraja": {"motor": 3, "mobil": 2, "truk": 0},
                        "Arah ke Alun-Alun": {"motor": 4, "mobil": 2, "truk": 1},
                    },
                },
                "09:00": {"motor": 3, "mobil": 1, "truk": 1, "total": 5},
            },
            "session_starts": ["08:05"],
        })

        # GET /api/v1/traffic-data includes labeled zones + by_direction
        td = client.get("/api/v1/traffic-data").json()["nodes"]["dir_node"]
        assert len(td["zones"]) == 2
        assert td["by_direction"]["Arah ke Alun-Alun"] == {"motor": 4, "mobil": 2, "truk": 1}

        # GET /api/v1/export-csv/{node_id} outputs row-per-direction with Arah column
        csv_resp = client.get("/api/v1/export-csv/dir_node")
        assert csv_resp.status_code == 200
        rows = _csv_rows(csv_resp.text)
        assert rows[0] == ["Interval Waktu", "Arah", "Motor", "Mobil", "Truk/Bus", "Total"]

        # 08:00 slot expanded into 2 ordered rows ("Arah ke Alun-Alun" before "Arah ke Sokaraja")
        rows_08 = [r for r in rows if r[0] == "08:05 (system start) - 08:15"]
        assert rows_08 == [
            ["08:05 (system start) - 08:15", "Arah ke Alun-Alun", "4", "2", "1", "7"],
            ["08:05 (system start) - 08:15", "Arah ke Sokaraja", "3", "2", "0", "5"],
        ]
        # 09:00 legacy slot without by_direction emits single row with "Semua"
        rows_09 = [r for r in rows if r[0] == "09:00 - 09:15"]
        assert rows_09 == [["09:00 - 09:15", "Semua", "3", "1", "1", "5"]]

        # Total row sums actual totals (no double counting)
        assert rows[-1] == ["TOTAL", "Semua", "10", "5", "2", "17"]
    finally:
        srv.register_zone_update_hook(None)
        srv.clear_commands("dir_node")
        srv.nodes_state.pop("dir_node", None)
