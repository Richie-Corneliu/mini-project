"""Unit tests for Phase 2 GPU micro-batch inference and BatchInferenceCoordinator."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

import main as main_mod
from src.core.detector import Detector
from src.core.zone_counter import ZoneCounter


class _StubBoxes:
    def __init__(self, xyxy, conf, cls_id):
        import torch

        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls_id, dtype=torch.int64)

    def __len__(self):
        return len(self.xyxy)


def _make_batch_detector(monkeypatch, predict_fn, **kwargs):
    class _StubModel:
        def __init__(self, path):
            self.path = path
            self.model = SimpleNamespace(half=lambda: None)

        def predict(self, source, **kw):
            return predict_fn(source, **kw)

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("ultralytics.RTDETR", _StubModel)
    return Detector(device="cpu", model_size="rtdetr-l", **kwargs)


def test_predict_raw_batch_preserves_order_and_filters(monkeypatch):
    calls = []

    def _predict(source, **kw):
        calls.append((isinstance(source, list), len(source) if isinstance(source, list) else 1, kw))
        if not isinstance(source, list):
            source = [source]
        out = []
        for _f in source:
            tag = int(_f[0, 0, 0])
            if tag == 0:
                # One valid car + one tiny box < min_area + one low conf box
                boxes = _StubBoxes(
                    xyxy=[[10, 10, 60, 60], [0, 0, 2, 2], [100, 100, 160, 160]],
                    conf=[0.85, 0.90, 0.10],
                    cls_id=[2, 2, 3],
                )
            elif tag == 1:
                boxes = None
            else:
                boxes = _StubBoxes(
                    xyxy=[[200, 200, 260, 250]],
                    conf=[0.75],
                    cls_id=[3],
                )
            out.append(SimpleNamespace(boxes=boxes))
        return out

    det = _make_batch_detector(monkeypatch, _predict, conf=0.20, min_area=20)
    assert det.predict_raw_batch([]) == []
    assert calls == []

    f0 = np.zeros((480, 640, 3), dtype=np.uint8)
    f1 = np.ones((480, 640, 3), dtype=np.uint8)
    f2 = np.full((480, 640, 3), 2, dtype=np.uint8)

    single = det.predict_raw_batch([f0])
    assert len(single) == 1
    assert len(single[0]) == 1
    assert list(single[0].class_id) == [2]

    calls.clear()
    batched = det.predict_raw_batch([f0, f1, f2])
    assert len(calls) == 1
    assert calls[0][0] is True and calls[0][1] == 3
    assert [len(d) for d in batched] == [1, 0, 1]
    assert np.allclose(batched[0].xyxy, [[10, 10, 60, 60]])
    assert list(batched[0].class_id) == [2]
    assert np.allclose(batched[2].xyxy, [[200, 200, 260, 250]])
    assert list(batched[2].class_id) == [3]

    # Exact match with single-frame predict_raw
    for f, d in zip([f0, f1, f2], batched):
        s = det.predict_raw(f)
        assert len(s) == len(d)
        assert np.allclose(s.xyxy, d.xyxy)
        assert list(s.class_id) == list(d.class_id)


def test_predict_raw_batch_fallback_on_engine_batch_error(monkeypatch):
    calls = []

    def _predict(source, **kw):
        is_list = isinstance(source, list)
        calls.append((is_list, len(source) if is_list else 1))
        if is_list and len(source) > 1:
            raise AssertionError(
                "input size torch.Size([2, 3, 640, 640]) not equal to max model size (1, 3, 640, 640)"
            )
        tag = int(source[0, 0, 0]) if not is_list else int(source[0][0, 0, 0])
        boxes = _StubBoxes([[10.0 + tag, 20.0, 60.0 + tag, 80.0]], [0.9], [2])
        return [SimpleNamespace(boxes=boxes)]

    det = _make_batch_detector(monkeypatch, _predict, conf=0.20, min_area=20)
    f1 = np.full((64, 64, 3), 1, dtype=np.uint8)
    f2 = np.full((64, 64, 3), 5, dtype=np.uint8)

    # First batch attempt hits TensorRT static batch=1 AssertionError, flips flag, falls back cleanly
    out1 = det.predict_raw_batch([f1, f2])
    assert det._batch_supported is False
    assert len(out1) == 2
    assert out1[0].xyxy[0][0] == pytest.approx(11.0)
    assert out1[1].xyxy[0][0] == pytest.approx(15.0)
    assert calls == [(True, 2), (False, 1), (False, 1)]

    # Subsequent batch calls skip batch predict and go straight to per-frame predict_raw
    calls.clear()
    out2 = det.predict_raw_batch([f2, f1])
    assert out2[0].xyxy[0][0] == pytest.approx(15.0)
    assert out2[1].xyxy[0][0] == pytest.approx(11.0)
    assert calls == [(False, 1), (False, 1)]

    # Non-shape errors (e.g. CUDA out of memory) must NOT be masked as batch-shape fallback
    def _oom_predict(source, **kw):
        raise RuntimeError("CUDA out of memory")

    det_oom = _make_batch_detector(monkeypatch, _oom_predict)
    with pytest.raises(RuntimeError, match="out of memory"):
        det_oom.predict_raw_batch([f1, f2])
    assert det_oom._batch_supported is True


def test_batch_coordinator_collects_4_concurrent_nodes():
    batch_sizes = []

    class _Det:
        def predict_raw_batch(self, frames):
            batch_sizes.append(len(frames))
            return [
                sv.Detections(
                    xyxy=np.array([[float(f[0, 0, 0]), 0.0, 50.0, 50.0]], dtype=np.float32),
                    confidence=np.array([0.9], dtype=np.float32),
                    class_id=np.array([2], dtype=np.int32),
                )
                for f in frames
            ]

    gpu_lock = threading.Lock()
    # Long batch window (200 ms) proves immediate dispatch once max_batch=4 arrives
    coord = main_mod.BatchInferenceCoordinator(
        _Det(), gpu_lock, max_batch=4, batch_window_ms=200.0
    ).start()
    barrier = threading.Barrier(4)
    results = {}
    errors = []

    def _worker(idx):
        try:
            frame = np.full((32, 32, 3), idx + 10, dtype=np.uint8)
            barrier.wait(timeout=2.0)
            results[idx] = coord.submit(frame, timeout=2.0)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    t0 = time.monotonic()
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=3.0)
    elapsed = time.monotonic() - t0
    coord.stop(timeout=2.0)

    assert not errors
    assert batch_sizes == [4]
    assert elapsed < 0.15
    for i in range(4):
        assert results[i].xyxy[0][0] == pytest.approx(float(i + 10))


def test_batch_coordinator_dispatches_on_window_timeout_when_nodes_idle():
    batch_sizes = []

    class _Det:
        def predict_raw_batch(self, frames):
            batch_sizes.append(len(frames))
            return [
                sv.Detections(
                    xyxy=np.array([[float(f[0, 0, 0]), 1.0, 20.0, 20.0]], dtype=np.float32),
                    confidence=np.array([0.8], dtype=np.float32),
                    class_id=np.array([3], dtype=np.int32),
                )
                for f in frames
            ]

    coord = main_mod.BatchInferenceCoordinator(
        _Det(), threading.Lock(), max_batch=4, batch_window_ms=15.0
    ).start()
    barrier = threading.Barrier(2)
    results = {}

    def _worker(idx):
        frame = np.full((16, 16, 3), idx + 1, dtype=np.uint8)
        barrier.wait(timeout=2.0)
        results[idx] = coord.submit(frame, timeout=2.0)

    t0 = time.monotonic()
    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=2.0)
    elapsed = time.monotonic() - t0
    coord.stop(timeout=2.0)

    assert batch_sizes == [2]
    assert elapsed < 0.5
    assert results[0].xyxy[0][0] == pytest.approx(1.0)
    assert results[1].xyxy[0][0] == pytest.approx(2.0)


def test_batch_coordinator_error_propagation_and_clean_stop():
    class _ErrDet:
        def predict_raw_batch(self, frames):
            raise ValueError("synthetic batch failure")

    coord = main_mod.BatchInferenceCoordinator(
        _ErrDet(), threading.Lock(), max_batch=2, batch_window_ms=5.0
    ).start()
    errs = []
    barrier = threading.Barrier(2)

    def _worker():
        barrier.wait(timeout=2.0)
        with pytest.raises(ValueError, match="synthetic batch failure"):
            coord.submit(np.zeros((16, 16, 3), dtype=np.uint8), timeout=2.0)
        errs.append("caught")

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=2.0)
    assert errs == ["caught", "caught"]

    coord.stop(timeout=2.0)
    assert not coord._thread.is_alive()
    with pytest.raises(RuntimeError, match="stopped"):
        coord.submit(np.zeros((16, 16, 3), dtype=np.uint8), timeout=0.5)


def test_ai_worker_with_batch_coordinator_parallel_postprocess_and_profiler():
    gpu_lock = threading.Lock()
    batch_lock_states = []
    post_lock_states = []
    batch_sizes = []

    class _CoordinatedDet:
        def predict_raw_batch(self, frames):
            batch_lock_states.append(gpu_lock.locked())
            batch_sizes.append(len(frames))
            return [
                sv.Detections(
                    xyxy=np.array([[90.0, 90.0, 140.0, 140.0]], dtype=np.float32),
                    confidence=np.array([0.9], dtype=np.float32),
                    class_id=np.array([2], dtype=np.int32),
                )
                for _ in frames
            ]

        def postprocess(self, dets, frame_height=None, **kwargs):
            post_lock_states.append(gpu_lock.locked())
            return dets

    class _Streamer:
        def is_frozen(self):
            return False

        def effective_fps(self, default=25.0):
            return 25.0

    stop = threading.Event()
    det = _CoordinatedDet()
    coord = main_mod.BatchInferenceCoordinator(
        det, gpu_lock, max_batch=2, batch_window_ms=25.0, stop_event=stop
    ).start()

    nodes = []
    for nid in ("node_a", "node_b"):
        zone = sv.PolygonZone(polygon=np.array([[0, 0], [300, 0], [300, 300], [0, 300]], dtype=np.float32))
        counter = ZoneCounter([zone], class_labels={2: "mobil"}, min_displacement_px=0, min_track_frames=1)
        bus = main_mod.FrameBus()
        prof = main_mod.StageProfiler(f"node:{nid}", window=60.0)
        th = threading.Thread(
            target=main_mod._ai_worker,
            args=(nid, bus, _Streamer(), det, counter, None, gpu_lock,
                  stop, prof, {"v": False}, time.monotonic()),
            kwargs={"batch_coordinator": coord},
            daemon=True,
        )
        th.start()
        nodes.append((nid, bus, counter, prof, th))

    try:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _, bus, _, _, _ in nodes:
            bus.publish_raw(frame, time.monotonic(), time.time())
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if all(c.total >= 1 for _, _, c, _, _ in nodes):
                break
            time.sleep(0.005)
        for nid, _, counter, prof, _ in nodes:
            assert counter.total == 1, f"{nid} failed to count"
            assert prof.ai_frames >= 1
            assert "infer" in prof.ai_totals
            assert prof.ai_totals["infer"] > 0.0
    finally:
        stop.set()
        coord.stop(timeout=3.0)
        for _, _, _, _, th in nodes:
            th.join(timeout=3.0)

    assert all(batch_lock_states)
    assert post_lock_states and not any(post_lock_states)
    assert sum(batch_sizes) >= 2
