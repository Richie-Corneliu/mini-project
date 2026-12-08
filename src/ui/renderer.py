"""All OpenCV drawing: zones, boxes, trails, HUD. No detection/counting here."""
from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import supervision as sv

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

CLASS_INFO = {
    2: ("mobil", (0, 0, 255)),       # merah
    3: ("motor", (0, 255, 0)),       # hijau
    5: ("truk/bus", (0, 255, 255)),  # kuning
    7: ("truk/bus", (0, 255, 255)),  # kuning
}

DIAG_ENV = "ATCS_DIAGNOSTICS"
DIAG_ON = ("1", "true", "yes", "on")


def resolve_diagnostics(cfg_value=None, env: Optional[Dict[str, str]] = None) -> bool:
    """Diagnostic HUD is opt-in: `ui.show_diagnostics` in settings.yaml, or
    `ATCS_DIAGNOSTICS=1` to flip it on for one live session without editing
    config (the env var wins, so calibration never needs a redeploy)."""
    e = (os.environ if env is None else env).get(DIAG_ENV, "")
    if str(e).strip().lower() in DIAG_ON:
        return True
    if isinstance(cfg_value, str):
        return cfg_value.strip().lower() in DIAG_ON
    return bool(cfg_value)


def _hex_to_rgb(color: Optional[str], default: Tuple[int, int, int] = (135, 206, 250)) -> Tuple[int, int, int]:
    if not color or not isinstance(color, str):
        return default
    h = color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        return default
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return default


def _draw_zone_label(frame: np.ndarray, pts: np.ndarray, label: str, bgr: Tuple[int, int, int]) -> None:
    if not label or len(pts) == 0:
        return
    h, w = frame.shape[:2]
    min_x = max(4, min(w - 20, int(np.min(pts[:, 0]))))
    min_y = max(24, min(h - 6, int(np.min(pts[:, 1])) + 22))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
    x1 = min_x
    y1 = max(2, min_y - th - 8)
    x2 = min(w - 2, x1 + tw + 14)
    y2 = min(h - 2, y1 + th + 10)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.rectangle(frame, (x1, y1), (x1 + 4, y2), bgr, -1)
    cv2.putText(frame, label, (x1 + 8, y2 - 5),
                font, scale, (255, 255, 255), 1, cv2.LINE_AA)


_HUD_LOCK = threading.Lock()
_HUD_FONT_CACHE: Dict[float, Optional[tuple]] = {}
_HUD_GLASS_CACHE: Dict[Tuple[int, int, int, int], dict] = {}
_HUD_TEXT_CACHE: Dict[Tuple[int, int, int, int, int, int], Optional[Tuple[np.ndarray, np.ndarray]]] = {}
_HUD_TEXT_CACHE_MAX = 64

_HUD_DOT_COLORS_RGB = (
    ("motor", "Motor", (34, 197, 94)),       # #22c55e
    ("mobil", "Mobil", (248, 113, 113)),     # #f87171
    ("truk/bus", "Truk/Bus", (234, 179, 8)), # #eab308
)


def _find_font_path(candidates: Tuple[str, ...]) -> Optional[str]:
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for name in candidates:
        full = os.path.join(win_fonts, name)
        if os.path.exists(full):
            return full
        if os.path.exists(name):
            return name
    return None


def _get_hud_fonts(scale: float) -> Optional[tuple]:
    if not _HAS_PIL:
        return None
    key = round(scale, 2)
    with _HUD_LOCK:
        if key in _HUD_FONT_CACHE:
            return _HUD_FONT_CACHE[key]
    reg_path = _find_font_path(("seguisb.ttf", "segoeui.ttf", "arial.ttf"))
    bold_path = _find_font_path(("segoeuib.ttf", "arialbd.ttf", "arial.ttf"))
    if not reg_path or not bold_path:
        fonts = None
    else:
        try:
            fonts = (
                ImageFont.truetype(reg_path, max(10, int(round(11 * scale)))),
                ImageFont.truetype(bold_path, max(13, int(round(20 * scale)))),
                ImageFont.truetype(reg_path, max(10, int(round(13 * scale)))),
                ImageFont.truetype(bold_path, max(10, int(round(14 * scale)))),
            )
        except OSError:
            fonts = None
    with _HUD_LOCK:
        _HUD_FONT_CACHE[key] = fonts
    return fonts


def _hud_layout(card_w: int, card_h: int) -> dict:
    sx = card_w / 216.0
    sy = card_h / 134.0
    pad_x = max(8, int(round(15 * sx)))
    top_y = max(6, int(round(11 * sy)))
    sep_y = max(24, int(round(41 * sy)))
    row_start_y = sep_y + max(7, int(round(11 * sy)))
    row_gap = max(14, int(round(26 * sy)))
    dot_r = max(3, int(round(4 * min(sx, sy))))
    return {
        "scale": min(sx, sy),
        "pad_x": pad_x,
        "top_y": top_y,
        "sep_y": sep_y,
        "row_start_y": row_start_y,
        "row_gap": row_gap,
        "dot_r": dot_r,
    }


def _get_glass_assets(card_w: int, card_h: int, radius: int, shadow_pad: int) -> dict:
    key = (card_w, card_h, radius, shadow_pad)
    with _HUD_LOCK:
        cached = _HUD_GLASS_CACHE.get(key)
        if cached is not None:
            return cached

    layout = _hud_layout(card_w, card_h)
    ss = 2
    sw, sh = card_w * ss, card_h * ss
    sr = min(radius * ss, min(sw, sh) // 2 - 1)

    if _HAS_PIL:
        mask_img = Image.new("L", (sw, sh), 0)
        mdraw = ImageDraw.Draw(mask_img)
        mdraw.rounded_rectangle([0, 0, sw - 1, sh - 1], radius=sr, fill=255)
        card_mask = np.asarray(mask_img.resize((card_w, card_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    else:
        card_mask = np.ones((card_h, card_w), dtype=np.float32)

    card_mask_3 = card_mask[:, :, None]

    # Exterior soft drop shadow (gain <= 1.0 outside card)
    ext_w = card_w + 2 * shadow_pad
    ext_h = card_h + 2 * shadow_pad
    shadow_src = np.zeros((ext_h, ext_w), dtype=np.float32)
    y_shift = min(2, shadow_pad)
    shadow_src[shadow_pad + y_shift:shadow_pad + y_shift + card_h, shadow_pad:shadow_pad + card_w] = card_mask
    k = max(5, (shadow_pad * 2) | 1)
    shadow_blur = cv2.GaussianBlur(shadow_src, (k, k), sigmaX=max(2.0, shadow_pad * 0.55))
    shadow_gain = (1.0 - 0.24 * shadow_blur)[:, :, None].astype(np.float32)

    # Static frosted glass tint + top-to-bottom sheen + 1px specular border + divider + dots
    # Base Dishub dark navy-slate tint: BGR(38, 24, 15) at alpha 0.52
    tint_bgr = np.array([38.0, 24.0, 15.0], dtype=np.float32)
    tint_a = np.full((card_h, card_w, 1), 0.52, dtype=np.float32)

    # Subtle vertical white sheen (top 0.13 -> bottom 0.02)
    grad = np.linspace(0.13, 0.02, card_h, dtype=np.float32)[:, None, None]
    tint_premul = tint_bgr * tint_a + 255.0 * grad * (1.0 - tint_a)
    combined_a = tint_a + grad * (1.0 - tint_a)

    if _HAS_PIL:
        overlay = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        # 1px semi-transparent border (2px in 2x supersampled space)
        odraw.rounded_rectangle([1, 1, sw - 2, sh - 2], radius=max(2, sr - 1), outline=(255, 255, 255, 48), width=2)
        # Specular top edge highlight
        inset = max(4, sr)
        odraw.line([(inset, 2), (sw - inset, 2)], fill=(255, 255, 255, 108), width=2)
        # Horizontal divider
        sep_y2 = layout["sep_y"] * ss
        pad_x2 = layout["pad_x"] * ss
        odraw.line([(pad_x2, sep_y2), (sw - pad_x2, sep_y2)], fill=(255, 255, 255, 36), width=2)
        # Class dots
        dr2 = layout["dot_r"] * ss
        cx2 = pad_x2 + dr2
        for idx, (_, _, rgb) in enumerate(_HUD_DOT_COLORS_RGB):
            cy2 = (layout["row_start_y"] + idx * layout["row_gap"] + 7) * ss
            odraw.ellipse([cx2 - dr2, cy2 - dr2, cx2 + dr2, cy2 + dr2], fill=(*rgb, 255))
        ov_small = overlay.resize((card_w, card_h), Image.Resampling.BILINEAR)
        ov_arr = np.asarray(ov_small, dtype=np.float32)
        ov_bgr = ov_arr[:, :, [2, 1, 0]]
        ov_a = ov_arr[:, :, 3:4] / 255.0
        static_premul = ov_bgr * ov_a + tint_premul * (1.0 - ov_a)
        static_a = ov_a + combined_a * (1.0 - ov_a)
    else:
        static_premul = tint_premul
        static_a = combined_a

    card_mask_u8 = np.repeat(np.clip(np.round(card_mask_3 * 255.0), 0, 255).astype(np.uint8), 3, axis=2)
    card_mask_inv_u8 = (255 - card_mask_u8).astype(np.uint8)
    shadow_gain_u8 = np.repeat(np.clip(np.round(shadow_gain * 255.0), 0, 255).astype(np.uint8), 3, axis=2)
    static_inv_u8 = np.repeat(np.clip(np.round((1.0 - static_a) * 255.0), 0, 255).astype(np.uint8), 3, axis=2)
    static_premul_u8 = np.clip(np.round(static_premul), 0, 255).astype(np.uint8)

    assets = {
        "layout": layout,
        "card_mask_u8": card_mask_u8,
        "card_mask_inv_u8": card_mask_inv_u8,
        "shadow_gain_u8": shadow_gain_u8,
        "static_premul_u8": static_premul_u8,
        "static_inv_u8": static_inv_u8,
        "static_premul_f": static_premul.astype(np.float32),
        "static_inv_f": (1.0 - static_a).astype(np.float32),
    }
    with _HUD_LOCK:
        _HUD_GLASS_CACHE[key] = assets
    return assets


def _get_text_overlay(
    card_w: int, card_h: int,
    total_val: int, motor: int, mobil: int, truk: int,
    assets: dict,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    key = (card_w, card_h, total_val, motor, mobil, truk)
    with _HUD_LOCK:
        if key in _HUD_TEXT_CACHE:
            return _HUD_TEXT_CACHE[key]

    layout = assets["layout"]
    fonts = _get_hud_fonts(layout["scale"])
    if fonts is None:
        return None
    f_title, f_total, f_label, f_value = fonts

    txt_img = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(txt_img)

    pad_x = layout["pad_x"]
    right_x = card_w - pad_x
    top_y = layout["top_y"]

    # Header row: TOTAL left, large white value right
    tdraw.text((pad_x, top_y + 4), "TOTAL", font=f_title, fill=(203, 213, 225, 255))
    total_str = f"{total_val:,}"
    bbox = tdraw.textbbox((0, 0), total_str, font=f_total)
    tw = bbox[2] - bbox[0]
    tdraw.text((max(pad_x + 48, right_x - tw), top_y - 2), total_str, font=f_total, fill=(248, 250, 252, 255))

    # 3 class rows
    vals = (motor, mobil, truk)
    label_x = pad_x + layout["dot_r"] * 2 + 8
    for idx, (_, label_text, _) in enumerate(_HUD_DOT_COLORS_RGB):
        ry = layout["row_start_y"] + idx * layout["row_gap"]
        tdraw.text((label_x, ry), label_text, font=f_label, fill=(226, 232, 240, 255))
        v_str = f"{vals[idx]:,}"
        v_box = tdraw.textbbox((0, 0), v_str, font=f_value)
        vw = v_box[2] - v_box[0]
        tdraw.text((max(label_x + 40, right_x - vw), ry - 1), v_str, font=f_value, fill=(248, 250, 252, 255))

    arr = np.asarray(txt_img, dtype=np.float32)
    bgr = arr[:, :, [2, 1, 0]]
    alpha = arr[:, :, 3:4] / 255.0
    inv_a = 1.0 - alpha

    # Pre-compose static glass + text into one (premul_u8, inv_u8) pair
    comp_premul = bgr * alpha + assets["static_premul_f"] * inv_a
    comp_inv = assets["static_inv_f"] * inv_a
    premul_u8 = np.clip(np.round(comp_premul), 0, 255).astype(np.uint8)
    inv_u8 = np.repeat(np.clip(np.round(comp_inv * 255.0), 0, 255).astype(np.uint8), 3, axis=2)
    result = (premul_u8, inv_u8)

    with _HUD_LOCK:
        if len(_HUD_TEXT_CACHE) >= _HUD_TEXT_CACHE_MAX:
            _HUD_TEXT_CACHE.pop(next(iter(_HUD_TEXT_CACHE)))
        _HUD_TEXT_CACHE[key] = result
    return result


def draw_hud(frame: np.ndarray, counts: Dict[str, int]) -> np.ndarray:
    """Draw a lightweight Liquid Glass counter card on the top-left (below CCTV timestamp)."""
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return frame
    fh, fw = frame.shape[:2]
    if fh < 40 or fw < 80:
        return frame

    motor = int((counts or {}).get("motor", 0))
    mobil = int((counts or {}).get("mobil", 0))
    truk = int((counts or {}).get("truk/bus", (counts or {}).get("truk", 0)))
    total_val = sum(int(v) for v in (counts or {}).values()) if counts else 0

    card_w = min(216, fw - 8)
    card_h = min(134, fh - 8)
    if card_w < 80 or card_h < 40:
        return frame
    x1 = max(0, min(16, fw - card_w))
    preferred_y = 12 if fh < 240 else max(54, int(round(fh * 0.078)))
    y1 = max(0, min(preferred_y, fh - card_h))
    x2 = x1 + card_w
    y2 = y1 + card_h
    radius = max(6, min(15, min(card_w, card_h) // 5))
    shadow_pad = 10

    assets = _get_glass_assets(card_w, card_h, radius, shadow_pad)

    # Exterior soft shadow (clipped to frame bounds)
    sx1 = max(0, x1 - shadow_pad)
    sy1 = max(0, y1 - shadow_pad)
    sx2 = min(fw, x2 + shadow_pad)
    sy2 = min(fh, y2 + shadow_pad)
    gx1 = sx1 - (x1 - shadow_pad)
    gy1 = sy1 - (y1 - shadow_pad)
    gx2 = gx1 + (sx2 - sx1)
    gy2 = gy1 + (sy2 - sy1)
    shadow_roi = frame[sy1:sy2, sx1:sx2]
    cv2.multiply(
        shadow_roi, assets["shadow_gain_u8"][gy1:gy2, gx1:gx2],
        dst=shadow_roi, scale=1.0 / 255.0,
    )

    # Frosted blur via downscale -> GaussianBlur -> upscale on card ROI only
    roi = frame[y1:y2, x1:x2]
    dw = max(8, int(round(card_w * 0.30)))
    dh = max(8, int(round(card_h * 0.30)))
    small = cv2.resize(roi, (dw, dh), interpolation=cv2.INTER_LINEAR)
    blurred_small = cv2.GaussianBlur(small, (7, 7), 0)
    blurred = cv2.resize(blurred_small, (card_w, card_h), interpolation=cv2.INTER_LINEAR)

    text_ov = _get_text_overlay(card_w, card_h, total_val, motor, mobil, truk, assets)
    if text_ov is not None:
        comp_premul_u8, comp_inv_u8 = text_ov
    else:
        comp_premul_u8, comp_inv_u8 = assets["static_premul_u8"], assets["static_inv_u8"]

    card_comp = cv2.add(cv2.multiply(blurred, comp_inv_u8, scale=1.0 / 255.0), comp_premul_u8)
    roi_bg = cv2.multiply(roi, assets["card_mask_inv_u8"], scale=1.0 / 255.0)
    card_fg = cv2.multiply(card_comp, assets["card_mask_u8"], scale=1.0 / 255.0)
    frame[y1:y2, x1:x2] = cv2.add(roi_bg, card_fg)

    if text_ov is None:
        layout = assets["layout"]
        pad_x = x1 + layout["pad_x"]
        cv2.putText(frame, f"TOTAL: {total_val:,}", (pad_x, y1 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (248, 250, 252), 2, cv2.LINE_AA)
        for idx, (_, label_text, rgb) in enumerate(_HUD_DOT_COLORS_RGB):
            ry = y1 + layout["row_start_y"] + idx * layout["row_gap"] + 12
            val = (motor, mobil, truk)[idx]
            cv2.circle(frame, (pad_x + 4, ry - 4), 4, (rgb[2], rgb[1], rgb[0]), -1)
            cv2.putText(frame, f"{label_text}: {val:,}", (pad_x + 14, ry),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)
    return frame


class ZoneEditor:
    """Mouse vertex dragging on the display window. Sets .dirty for S-save."""
    GRAB_R = 14

    def __init__(self, zones, zone_cfgs):
        self.zones = zones
        self.zone_cfgs = zone_cfgs
        self.drag = None
        self.dirty = False

    def on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            best, bd = None, self.GRAB_R ** 2
            for zi, z in enumerate(self.zones):
                for vi, p in enumerate(z.polygon):
                    d = (p[0] - x) ** 2 + (p[1] - y) ** 2
                    if d < bd:
                        bd, best = d, (zi, vi)
            self.drag = best
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            zi, vi = self.drag
            self.zones[zi].polygon[vi] = np.array([x, y], dtype=np.float32)
            self.dirty = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None


class Renderer:
    def __init__(self, zones: List[sv.PolygonZone], show_dims: bool = True,
                 debug: bool = False, show_diagnostics: Optional[bool] = None,
                 counter=None, car_min_area: Optional[float] = None,
                 truck_min_area: Optional[float] = None):
        self.show_dims = show_dims
        self.debug = debug
        # Read-only telemetry source for the diagnostic HUD; None keeps the
        # renderer usable standalone (production appearance unchanged).
        self.counter = counter
        self.car_min_area = car_min_area
        self.truck_min_area = truck_min_area
        self.show_diagnostics = resolve_diagnostics(show_diagnostics)
        self._zone_lock = threading.Lock()
        self.zones = list(zones)
        self.zone_anns = [self._build_zone_ann(z) for z in self.zones]

    @staticmethod
    def _build_zone_ann(zone: sv.PolygonZone) -> sv.PolygonZoneAnnotator:
        r, g, b = _hex_to_rgb(getattr(zone, "color", None))
        return sv.PolygonZoneAnnotator(
            zone=zone, color=sv.Color(r, g, b), thickness=2,
            text_color=sv.Color.WHITE, text_scale=0.5, text_thickness=1,
            display_in_zone_count=False,
        )

    def update_zones(self, zones: List[sv.PolygonZone]) -> None:
        """Replace displayed polygon zones atomically across AI/display threads."""
        new_zones = list(zones)
        new_anns = [self._build_zone_ann(z) for z in new_zones]
        with self._zone_lock:
            self.zones = new_zones
            self.zone_anns = new_anns

    def draw_zones(self, frame: np.ndarray) -> None:
        with self._zone_lock:
            zone_anns = list(self.zone_anns)
            zones = list(self.zones)
        for ann in zone_anns:
            ann.annotate(scene=frame)
        for zone in zones:
            r, g, b = _hex_to_rgb(getattr(zone, "color", None))
            bgr = (b, g, r)
            pts = np.asarray(zone.polygon, dtype=np.int32).reshape(-1, 2)
            for p in pts:
                cv2.circle(frame, tuple(p), 6, (255, 255, 255), 2)
            label = str(getattr(zone, "zone_name", "") or "").strip()
            if label:
                _draw_zone_label(frame, pts, label, bgr)

    def draw(self, frame: np.ndarray,
             snap: Optional[Tuple], counts: Dict[str, int],
             trails: Optional[dict] = None) -> None:
        """Mutates frame in place."""
        self.draw_zones(frame)

        if self.debug and trails and snap is not None:
            for tid, trail in trails.items():
                pts = np.array(list(trail), dtype=np.int32)
                if len(pts) > 1:
                    cv2.polylines(frame, [pts.reshape(-1, 1, 2)], False,
                                  (255, 0, 255), 1, cv2.LINE_AA)

        if snap is not None:
            xyxy, tids, clss, cents, confs = snap
            for i in range(len(cents)):
                cls = int(clss[i]) if clss is not None else -1
                info = CLASS_INFO.get(cls)
                color = info[1] if info else (255, 255, 255)
                lbl = info[0] if info else "?"
                x1, y1, x2, y2 = xyxy[i].astype(int).tolist()
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"#{int(tids[i])} {lbl}"
                if self.debug and confs is not None:
                    text += f" {confs[i]:.2f}"
                if self.show_diagnostics and self.counter is not None:
                    text = self._diag_label(int(tids[i]), text, xyxy[i])
                elif self.show_dims:
                    text += f" {x2-x1}x{y2-y1}"
                cv2.putText(frame, text, (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
                cv2.circle(frame, tuple(cents[i]), 3, (0, 255, 255), -1)

        self._draw_counts(frame, counts)
        if self.show_diagnostics:
            self._draw_diag_strip(frame)
        cv2.putText(frame, "drag zone | C=record | S=save | R=reset | Q=quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    draw_hud = staticmethod(draw_hud)

    @staticmethod
    def _draw_counts(frame, counts: Dict[str, int]):
        draw_hud(frame, counts)

    def _diag_label(self, tid: int, prefix: str, box) -> str:
        """`#12 mobil | 6420px2 | d:48px [LOCK,CNT]` for per-node calibration."""
        d = self.counter.get_track_diagnostics(tid, box)
        text = prefix
        if d.get("area_px") is not None:
            text += f" | {d['area_px']}px2"
        if d.get("displacement_px") is not None:
            text += f" | d:{d['displacement_px']:g}px"
        flags = []
        if d.get("car_locked") or d.get("motor_locked"):
            flags.append("LOCK")
        if d.get("counted_zones"):
            flags.append("CNT")
        return f"{text} [{','.join(flags)}]" if flags else text

    def _draw_diag_strip(self, frame: np.ndarray) -> None:
        """Semi-transparent counter-health strip, top-right (the counts panel
        already owns the top-left corner)."""
        if self.counter is None:
            return
        s = self.counter.diagnostics_summary()
        text = (f"DIAG | Handovers: {s.get('handovers', 0)} | "
                f"Suppressed: {s.get('suppressed', 0)}")
        if self.truck_min_area:
            text += f" | truck_min: {int(self.truck_min_area)}"
        if self.car_min_area:
            text += f" | car_min: {int(self.car_min_area)}"
        scale, pad = 0.45, 6
        (tw, t_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, w - tw - pad * 2))
        y2 = min(h, t_h + pad * 2)
        roi = frame[0:y2, x1:w]
        dark = np.full(roi.shape, (20, 20, 20), dtype=np.uint8)
        frame[0:y2, x1:w] = cv2.addWeighted(roi, 0.45, dark, 0.55, 0)
        cv2.putText(frame, text, (x1 + pad, pad + t_h),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), 1, cv2.LINE_AA)
