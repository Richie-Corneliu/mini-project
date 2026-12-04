"""Unit tests for Phase 1 performance optimizations (no GPU, no network)."""
from __future__ import annotations

import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import supervision as sv

import main as main_mod
from src.api import server as srv
from src.core import zone_counter as zc_mod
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


def _make_detector(monkeypatch, boxes_state, **kwargs):
    class _StubModel:
        def __init__(self, path):
            self.path = path
            self.model = SimpleNamespace(half=lambda: None)

        def predict(self, frame, **kw):
            return [SimpleNamespace(boxes=boxes_state["boxes"])]

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("ultralytics.RTDETR", _StubModel)
    return Detector(device="cpu", model_size="rtdetr-l", **kwargs)


def test_detector_predict_raw_and_postprocess_match_detect(monkeypatch):
    # Box 0: tiny noise below min_area=20 (filtered in predict_raw)
    # Box 1: large truck overlapping smaller box 2 (tied priority 2 -> larger box wins NMS)
    # Box 2: overlapping car (suppressed by cross_class_nms)
    # Box 3: small car below car_min_area=3000 (demoted to motor in postprocess)
    boxes_state = {
        "boxes": _StubBoxes(
            xyxy=[
                [10.0, 10.0, 12.0, 12.0],      # area=4 < min_area=20 -> dropped in predict_raw
                [100.0, 200.0, 220.0, 320.0],  # area=14400, cls=7 (truck) -> wins tie in NMS
                [102.0, 202.0, 218.0, 318.0],  # area=13456, cls=2 (car) -> suppressed by NMS
                [400.0, 300.0, 440.0, 340.0],  # area=1600 < car_min_area=3000 -> demoted to motor
            ],
            conf=[0.90, 0.85, 0.80, 0.90],
            cls_id=[2, 7, 2, 2],
        )
    }
    det = _make_detector(
        monkeypatch,
        boxes_state,
        conf=0.20,
        min_area=20,
        duplicate_iou=0.65,
        car_min_area=3000,
        truck_min_area=12000,
        truck_min_height_ratio=0.07,
        perspective_scaling=False,
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    raw = det.predict_raw(frame)
    # predict_raw filters conf & min_area only: keeps 3 boxes untouched by NMS/size demotion
    assert len(raw) == 3
    assert list(raw.class_id) == [7, 2, 2]

    post = det.postprocess(raw, frame_height=frame.shape[0])
    full = det.detect(frame)
    assert np.allclose(post.xyxy, full.xyxy)
    assert list(post.class_id) == list(full.class_id) == [7, 3]
    assert np.allclose(post.confidence, full.confidence)
    assert list(post.data["demoted_car"]) == list(full.data["demoted_car"]) == [False, True]

    # Empty handling in postprocess
    empty = sv.Detections.empty()
    assert len(det.postprocess(empty, frame_height=720)) == 0
    assert len(det.postprocess(None, frame_height=720)) == 0


def test_ai_worker_releases_gpu_lock_before_postprocess():
    gpu_lock = threading.Lock()
    lock_states = []
    seen_post_kwargs = []
    done = threading.Event()

    class _SplitDet:
        def predict_raw(self, frame):
            lock_states.append(("predict_raw", gpu_lock.locked()))
            return sv.Detections(
                xyxy=np.array([[90.0, 90.0, 130.0, 130.0]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([2], dtype=np.int32),
            )

        def postprocess(self, dets, frame_height=None, **kwargs):
            lock_states.append(("postprocess", gpu_lock.locked()))
            seen_post_kwargs.append((frame_height, kwargs))
            done.set()
            return dets

    class _FakeStreamer:
        def is_frozen(self):
            return False

        def effective_fps(self, default=25.0):
            return 25.0

    zone = sv.PolygonZone(polygon=np.array([[0, 0], [300, 0], [300, 300], [0, 300]], dtype=np.float32))
    counter = ZoneCounter([zone], class_labels={2: "mobil", 3: "motor"}, min_displacement_px=0)
    bus = main_mod.FrameBus()
    stop = threading.Event()
    prof = main_mod.StageProfiler("lock_test")

    th = threading.Thread(
        target=main_mod._ai_worker,
        args=(
            "node_lock", bus, _FakeStreamer(), _SplitDet(), counter, None,
            gpu_lock, stop, prof, {"v": False}, time.monotonic(),
        ),
        kwargs={"det_overrides": {"truck_min_area": 14000.0}},
        daemon=True,
    )
    th.start()
    try:
        bus.publish_raw(np.zeros((480, 640, 3), dtype=np.uint8), time.monotonic(), time.time())
        assert done.wait(timeout=3.0)
    finally:
        stop.set()
        th.join(timeout=3.0)

    assert lock_states[:2] == [("predict_raw", True), ("postprocess", False)]
    assert seen_post_kwargs[0][0] == 480
    assert seen_post_kwargs[0][1]["truck_min_area"] == pytest.approx(14000.0)


def test_ai_worker_skips_overlay_when_unfocused_and_reacts_to_focus(monkeypatch, tmp_path):
    class _SpyBus(main_mod.FrameBus):
        def __init__(self):
            super().__init__()
            self.overlay_calls = []

        def set_overlay(self, overlay):
            self.overlay_calls.append(overlay)
            super().set_overlay(overlay)

    class _Det:
        def predict_raw(self, frame):
            return sv.Detections(
                xyxy=np.array([[90.0, 90.0, 120.0, 120.0]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([2], dtype=np.int32),
            )

        def postprocess(self, dets, frame_height=None, **kwargs):
            return dets

    class _Streamer:
        def is_frozen(self):
            return False

        def effective_fps(self, default=25.0):
            return 25.0

    def _run_frames(force_focus, focus_sequence, record_desired=False):
        bus = _SpyBus()
        stop = threading.Event()
        zone = sv.PolygonZone(polygon=np.array([[0, 0], [300, 0], [300, 300], [0, 300]], dtype=np.float32))
        counter = ZoneCounter([zone], class_labels={2: "mobil"}, min_displacement_px=0, min_track_frames=1)
        prof = main_mod.StageProfiler("ov_test")
        th = threading.Thread(
            target=main_mod._ai_worker,
            args=(
                "node_bg", bus, _Streamer(), _Det(), counter, None,
                threading.Lock(), stop, prof, {"v": False}, time.monotonic(),
                None, False, False, force_focus, str(tmp_path), record_desired,
            ),
            daemon=True,
        )
        th.start()
        try:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            for idx, focus_target in enumerate(focus_sequence, start=1):
                srv.set_focus(focus_target)
                bus.publish_raw(frame, time.monotonic(), time.time())
                deadline = time.monotonic() + 3.0
                while counter.n_frames < idx and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert counter.n_frames >= idx
        finally:
            stop.set()
            th.join(timeout=3.0)
            srv.set_focus("none")
        return bus, counter

    # 1. Background unfocused node: 0 overlay allocations, counting still runs
    srv.set_focus("none")
    bus_bg, counter_bg = _run_frames(force_focus=False, focus_sequence=["none", "none", "none"])
    assert bus_bg.overlay_calls == []
    assert counter_bg.total == 1

    # 2. Focus switch to node_bg -> immediate overlay, then unfocus -> single None clear, then silent
    bus_sw, _ = _run_frames(force_focus=False, focus_sequence=["none", "node_bg", "none", "none"])
    assert len(bus_sw.overlay_calls) == 2
    assert isinstance(bus_sw.overlay_calls[0], dict)
    assert bus_sw.overlay_calls[0]["snap"] is not None
    assert bus_sw.overlay_calls[1] is None

    # 3. Single-node force_focus=True: always sets overlay even if global focus is "none"
    bus_single, _ = _run_frames(force_focus=True, focus_sequence=["none", "none"])
    assert len(bus_single.overlay_calls) == 2
    assert all(isinstance(c, dict) for c in bus_single.overlay_calls)

    # 4. Unfocused node with active writer: builds overlay and writes frames
    written_frames = []

    class _MemWriter:
        def isOpened(self):
            return True

        def write(self, img):
            written_frames.append(img.shape)

        def release(self):
            pass

    monkeypatch.setattr(main_mod, "_open_writer", lambda *a: _MemWriter())
    bus_rec, _ = _run_frames(force_focus=False, focus_sequence=["none", "none"], record_desired=True)
    assert len(bus_rec.overlay_calls) == 2
    assert len(written_frames) == 2


def test_zone_counter_caches_geometry_and_directions(monkeypatch):
    orig_norm = zc_mod._normalize_directions
    norm_calls = []

    def _counting_norm(specs):
        norm_calls.append(specs)
        return orig_norm(specs)

    monkeypatch.setattr(zc_mod, "_normalize_directions", _counting_norm)

    zone = sv.PolygonZone(polygon=np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.float32))
    zc = ZoneCounter(
        [zone],
        class_labels={2: "mobil", 3: "motor"},
        min_displacement_px=0,
        min_track_frames=1,
        allowed_directions=["down"],
        flow_max_angle_deg=75.0,
    )
    init_calls = len(norm_calls)
    assert init_calls >= 1

    poly_id = id(zc._cached_polys[0])
    contour_id = id(zc._cached_contours[0])

    # Run several frames crossing/moving inside zone: geometry and directions stay cached
    t0 = time.monotonic()
    for step in range(4):
        y1 = 120 + step * 15
        d = sv.Detections(
            xyxy=np.array([[150, y1, 190, y1 + 30]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([2], dtype=np.int32),
            tracker_id=np.array([1], dtype=np.int64),
        )
        zc.update(d, now=t0 + step * 0.1)
        assert id(zc._cached_polys[0]) == poly_id
        assert id(zc._cached_contours[0]) == contour_id
    assert len(norm_calls) == init_calls

    # Direct ZoneEditor in-place vertex mutation must invalidate geometry cache automatically
    zc.zones[0].polygon[0] = np.array([50.0, 60.0], dtype=np.float32)
    d2 = sv.Detections(
        xyxy=np.array([[150, 180, 190, 210]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([2], dtype=np.int32),
        tracker_id=np.array([2], dtype=np.int64),
    )
    zc.update(d2, now=t0 + 1.0)
    assert id(zc._cached_polys[0]) != poly_id
    assert tuple(zc._cached_polys[0][0]) == pytest.approx((50.0, 60.0))

    # update_polygon / set_zones / update_thresholds refresh direction and geometry caches
    prev_norm_count = len(norm_calls)
    zc.update_thresholds(allowed_directions=["up"], flow_max_angle_deg=45.0)
    assert len(norm_calls) > prev_norm_count
    assert zc._is_direction_allowed(0.0, -20.0, 0) is True
    assert zc._is_direction_allowed(0.0, 20.0, 0) is False

    # Invalid update_thresholds keeps previous cached direction behavior intact
    with pytest.raises(ValueError):
        zc.update_thresholds(allowed_directions=["bogus"])
    assert zc._is_direction_allowed(0.0, -20.0, 0) is True

    prev_poly_id = id(zc._cached_polys[0])
    zc.update_polygon([[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]], 1000, 1000, allowed_directions=["right"])
    assert id(zc._cached_polys[0]) != prev_poly_id
    assert zc._is_direction_allowed(20.0, 0.0, 0) is True
    assert zc._is_direction_allowed(0.0, -20.0, 0) is False

    zc.set_zones([{"polygon": [[0, 0], [400, 0], [400, 400], [0, 400]], "allowed_directions": ["left"]}])
    assert zc._is_direction_allowed(-20.0, 0.0, 0) is True
    assert zc._is_direction_allowed(20.0, 0.0, 0) is False


def test_open_writer_nvenc_and_clean_release(monkeypatch, tmp_path):
    run_cmds = []
    popen_calls = []

    class _FakeStdin:
        def __init__(self):
            self.closed = False
            self.chunks = []
            self.flushed = False

        def write(self, data):
            self.chunks.append(bytes(data))
            return len(data)

        def flush(self):
            self.flushed = True

        def close(self):
            self.closed = True

    class _FakeProc:
        def __init__(self, hang_first_wait=False):
            self.stdin = _FakeStdin()
            self.hang_first_wait = hang_first_wait
            self.wait_calls = []
            self.terminated = False
            self.killed = False
            self.rc = None

        def poll(self):
            return self.rc

        def wait(self, timeout=None):
            self.wait_calls.append(timeout)
            if self.hang_first_wait and len(self.wait_calls) == 1:
                raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout)
            self.rc = 0
            return 0

        def terminate(self):
            self.terminated = True
            self.rc = -15

        def kill(self):
            self.killed = True
            self.rc = -9

    def fake_run(cmd, **kw):
        run_cmds.append(cmd)
        if "-encoders" in cmd:
            return SimpleNamespace(returncode=0, stdout=" V..... h264_nvenc           NVIDIA NVENC")
        return SimpleNamespace(returncode=0, stdout=b"")

    proc_holder = []

    def fake_popen(cmd, **kw):
        popen_calls.append((cmd, kw))
        p = _FakeProc(hang_first_wait=len(popen_calls) > 1)
        proc_holder.append(p)
        return p

    monkeypatch.setattr(main_mod.shutil, "which", lambda name: "ffmpeg")
    monkeypatch.setattr(main_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(main_mod.subprocess, "Popen", fake_popen)

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    w = main_mod._open_writer(frame, "node_nv", tmp_path, 25.0)
    assert isinstance(w, main_mod._FFmpegVideoWriter)
    assert w.isOpened() is True
    cmd, pkw = popen_calls[0]
    assert "-c:v" in cmd and "h264_nvenc" in cmd
    assert "-preset" in cmd and "p4" in cmd
    assert "-pix_fmt" in cmd and "yuv420p" in cmd
    assert pkw["stderr"] is subprocess.DEVNULL
    assert w.write(frame) is True
    assert sum(len(c) for c in proc_holder[0].stdin.chunks) == frame.nbytes
    w.release()
    w.release()  # idempotent
    assert w.isOpened() is False
    assert proc_holder[0].stdin.closed is True
    assert proc_holder[0].poll() == 0

    # TimeoutExpired during release terminates process cleanly without zombie
    w2 = main_mod._FFmpegVideoWriter(tmp_path / "hang.mp4", 320, 240, 25, "ffmpeg")
    w2.release()
    assert proc_holder[1].terminated is True
    assert proc_holder[1].poll() is not None


@pytest.mark.parametrize(
    "case",
    ["no_ffmpeg", "no_encoder", "probe_fail", "popen_error", "odd_dims"],
)
def test_open_writer_nvenc_fallbacks_to_cv2(monkeypatch, tmp_path, case):
    cv_calls = []

    class _FakeCVWriter:
        def __init__(self, path, fourcc, fps, size):
            cv_calls.append((path, fourcc, fps, size))
            self._open = True

        def isOpened(self):
            return self._open

        def release(self):
            self._open = False

    monkeypatch.setattr(main_mod.cv2, "VideoWriter", _FakeCVWriter)
    monkeypatch.setattr(main_mod.cv2, "VideoWriter_fourcc", lambda *a: "".join(a))

    if case == "no_ffmpeg":
        monkeypatch.setattr(main_mod.shutil, "which", lambda _n: None)
    else:
        monkeypatch.setattr(main_mod.shutil, "which", lambda _n: "ffmpeg")

    def fake_run(cmd, **kw):
        if "-encoders" in cmd:
            out = " V..... libx264" if case == "no_encoder" else " V..... h264_nvenc"
            return SimpleNamespace(returncode=0, stdout=out)
        rc = 1 if case == "probe_fail" else 0
        return SimpleNamespace(returncode=rc, stdout=b"")

    def fake_popen(*a, **kw):
        if case == "popen_error":
            raise OSError("cannot spawn ffmpeg")
        raise AssertionError("Popen should not run for this fallback case")

    monkeypatch.setattr(main_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(main_mod.subprocess, "Popen", fake_popen)

    shape = (241, 320, 3) if case == "odd_dims" else (240, 320, 3)
    w = main_mod._open_writer(np.zeros(shape, dtype=np.uint8), "node_fb", tmp_path, 25.0)
    assert isinstance(w, _FakeCVWriter)
    assert len(cv_calls) == 1
    assert cv_calls[0][1] == "mp4v"
