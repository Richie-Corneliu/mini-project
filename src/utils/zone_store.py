"""Persist web-drawn zones and node registry entries back to config/nodes.yaml.

PyYAML round-trips comments away, so the leading comment header is
re-attached after the dump; inline comments inside the node list are lost
(ponytail: switch to ruamel.yaml only if nodes.yaml gains inline comments).
Writes are atomic (tmp file + os.replace) and lock-guarded so two node
workers saving at once cannot interleave or leave a half-written file.
"""
from __future__ import annotations

import copy
import math
import os
import re
import threading
from pathlib import Path

import yaml

_LOCK = threading.Lock()
_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "nodes.yaml"
_NODE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
_AUTO_ID_RE = re.compile(r"^node_(\d+)$")

DEFAULT_NODE_ZONE_POLYGON = [[100, 360], [1180, 360], [1180, 680], [100, 680]]
DEFAULT_NODE_TRUCK_MIN_AREA = 14000
DEFAULT_NODE_SCALE_FAR = 0.45
DEFAULT_NODE_SCALE_NEAR = 1.85

ZONE_COLOR_PALETTE = ("#22c55e", "#38bdf8", "#eab308", "#f97316")
LEGACY_DEFAULT_COLOR = "#eab308"
VALID_DIRECTIONS = frozenset({"all", "up", "down", "left", "right"})
_HEX_COLOR_RE = re.compile(r"^#([0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})$")


def _leading_comments(text: str) -> str:
    """Everything before the first YAML content line (the file header)."""
    lines = []
    for line in text.splitlines():
        if line.strip() == "" or line.lstrip().startswith("#"):
            lines.append(line)
        else:
            break
    return "\n".join(lines)


def _atomic_write_doc(path: Path, raw_text: str, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)
    header = _leading_comments(raw_text)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(header + ("\n" if header else "") + body, encoding="utf-8")
    os.replace(tmp, path)


def _next_node_id(existing_ids: set[str]) -> str:
    max_num = 0
    for nid in existing_ids:
        m = _AUTO_ID_RE.match(str(nid))
        if m:
            max_num = max(max_num, int(m.group(1)))
    cand_num = max_num + 1
    while f"node_{cand_num:02d}" in existing_ids:
        cand_num += 1
    return f"node_{cand_num:02d}"


def _validate_coord(val, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"{name} is required")
    try:
        num = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(num) or num < lo or num > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return round(num, 6)


def _validate_source(val):
    if isinstance(val, bool) or val is None:
        raise ValueError("source is required")
    if isinstance(val, int):
        if val < 0:
            raise ValueError("source index must be >= 0")
        return val
    text = str(val).strip()
    if not text:
        raise ValueError("source is required")
    if text.isdigit():
        return int(text)
    return text


def _clean_polygon_points(pts, label: str) -> list[list[int]]:
    if not isinstance(pts, (list, tuple)) or len(pts) < 3:
        raise ValueError(f"{label} needs >= 3 points")
    clean_pts: list[list[int]] = []
    for p in pts:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"{label} points must be [x, y]")
        if isinstance(p[0], bool) or isinstance(p[1], bool):
            raise ValueError(f"{label} points must be numeric")
        try:
            x = float(p[0])
            y = float(p[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} points must be numeric") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{label} points must be finite")
        clean_pts.append([int(round(x)), int(round(y))])
    return clean_pts


def _is_point_pair(item) -> bool:
    return (
        isinstance(item, (list, tuple))
        and len(item) == 2
        and not isinstance(item[0], bool)
        and not isinstance(item[1], bool)
        and isinstance(item[0], (int, float))
        and isinstance(item[1], (int, float))
    )


def _next_zone_id(used_ids: set[str]) -> str:
    idx = 1
    while f"zone_{idx}" in used_ids:
        idx += 1
    cand = f"zone_{idx}"
    used_ids.add(cand)
    return cand


def _default_zone_entry() -> dict:
    pts = [list(p) for p in DEFAULT_NODE_ZONE_POLYGON]
    return {
        "id": "zone_1",
        "name": "Utama",
        "direction": "all",
        "color": LEGACY_DEFAULT_COLOR,
        "points": pts,
        "polygon": [list(p) for p in pts],
    }


def normalize_zones(
    raw_zones,
    *,
    allow_empty: bool = False,
    default_on_none: bool = False,
) -> list[dict]:
    """Normalize legacy polygons and labeled zone dicts into canonical dicts."""
    if raw_zones is None:
        if default_on_none:
            return [_default_zone_entry()]
        if allow_empty:
            return []
        raise ValueError("zones is required")
    if not isinstance(raw_zones, list):
        raise ValueError("zones must be a list")
    if len(raw_zones) == 0:
        if default_on_none:
            return [_default_zone_entry()]
        if allow_empty:
            return []
        raise ValueError("zones must contain at least 1 zone")

    if len(raw_zones) >= 3 and all(_is_point_pair(item) for item in raw_zones):
        raw_zones = [raw_zones]

    used_ids: set[str] = set()
    for idx, z in enumerate(raw_zones):
        if isinstance(z, dict):
            raw_id = z.get("id")
            if raw_id is not None and str(raw_id).strip() != "":
                zid = str(raw_id).strip()
                if zid in used_ids:
                    raise ValueError(f"duplicate zone id: {zid}")
                used_ids.add(zid)

    total_zones = len(raw_zones)
    out: list[dict] = []
    for idx, z in enumerate(raw_zones):
        if isinstance(z, (list, tuple)):
            clean_pts = _clean_polygon_points(z, f"zone[{idx}].points")
            zid = _next_zone_id(used_ids)
            name = "Utama" if total_zones == 1 else f"Zona {idx + 1}"
            color = LEGACY_DEFAULT_COLOR if total_zones == 1 else ZONE_COLOR_PALETTE[idx % len(ZONE_COLOR_PALETTE)]
            out.append({
                "id": zid,
                "name": name,
                "direction": "all",
                "color": color,
                "points": clean_pts,
                "polygon": [list(p) for p in clean_pts],
            })
            continue

        if not isinstance(z, dict):
            raise ValueError(f"zone[{idx}] must be an object or polygon")

        pts = z.get("points") if z.get("points") is not None else z.get("polygon")
        clean_pts = _clean_polygon_points(pts, f"zone[{idx}].points")

        raw_id = z.get("id")
        if raw_id is not None and str(raw_id).strip() != "":
            zid = str(raw_id).strip()
        else:
            zid = _next_zone_id(used_ids)

        if "name" in z:
            raw_name = "" if z.get("name") is None else str(z.get("name")).strip()
            if not raw_name:
                raise ValueError(f"zone[{idx}].name cannot be empty")
            name = raw_name
        elif "points" in z and "polygon" not in z:
            raise ValueError(f"zone[{idx}].name is required")
        else:
            name = "Utama" if total_zones == 1 else f"Zona {idx + 1}"

        raw_dir = z.get("direction")
        if raw_dir is not None and str(raw_dir).strip() != "":
            direction = str(raw_dir).strip().lower()
            if direction not in VALID_DIRECTIONS:
                raise ValueError(f"zone[{idx}].direction must be one of {sorted(VALID_DIRECTIONS)}")
        else:
            ad = z.get("allowed_directions")
            if isinstance(ad, list) and len(ad) == 1 and isinstance(ad[0], str):
                cand = ad[0].strip().lower()
                direction = cand if cand in {"up", "down", "left", "right"} else "all"
            else:
                direction = "all"

        raw_color = z.get("color")
        if raw_color is None or str(raw_color).strip() == "":
            color = ZONE_COLOR_PALETTE[idx % len(ZONE_COLOR_PALETTE)]
        else:
            color_str = str(raw_color).strip()
            if not _HEX_COLOR_RE.match(color_str):
                raise ValueError(f"zone[{idx}].color must be a hex color")
            color = color_str.lower()

        item = dict(z)
        item["id"] = zid
        item["name"] = name
        item["direction"] = direction
        item["color"] = color
        item["points"] = clean_pts
        item["polygon"] = [list(p) for p in clean_pts]
        out.append(item)
    return out


def _normalize_zones(raw_zones) -> list[dict]:
    return normalize_zones(raw_zones, default_on_none=True)


def read_raw_nodes(path=None) -> list[dict]:
    """Read raw node dicts from nodes.yaml without expanding {user}/{pass}."""
    path = Path(path) if path else _DEFAULT_PATH
    with _LOCK:
        if not path.exists():
            return []
        raw = path.read_text(encoding="utf-8")
        doc = yaml.safe_load(raw) or {}
        nodes = doc.get("nodes") or []
        out = []
        for n in nodes:
            if not isinstance(n, dict):
                continue
            item = copy.deepcopy(n)
            if "zones" in item and item["zones"] is not None:
                item["zones"] = normalize_zones(item["zones"], allow_empty=True)
            out.append(item)
        return out


def create_node_entry(payload: dict, path=None) -> dict:
    """Validate and append a new node entry atomically to nodes.yaml."""
    if not isinstance(payload, dict):
        raise ValueError("invalid node payload")
    nama = str(payload.get("nama") or "").strip()
    if not nama:
        raise ValueError("nama is required")
    lat = _validate_coord(payload.get("lat"), "lat", -90.0, 90.0)
    lng = _validate_coord(payload.get("lng"), "lng", -180.0, 180.0)
    source = _validate_source(payload.get("source"))

    path = Path(path) if path else _DEFAULT_PATH
    with _LOCK:
        raw = path.read_text(encoding="utf-8") if path.exists() else ""
        doc = yaml.safe_load(raw) or {}
        nodes = list(doc.get("nodes") or [])
        existing_ids = {str(n.get("id")) for n in nodes if isinstance(n, dict) and n.get("id")}

        raw_id = payload.get("id")
        if raw_id is None or str(raw_id).strip() == "":
            node_id = _next_node_id(existing_ids)
        else:
            node_id = str(raw_id).strip()
            if not _NODE_ID_RE.match(node_id):
                raise ValueError("id must match [A-Za-z0-9_-]{1,48}")
            if node_id in existing_ids:
                raise ValueError(f"duplicate node id: {node_id}")

        entry: dict = {
            "id": node_id,
            "nama": nama,
            "lat": lat,
            "lng": lng,
            "source": source,
            "truck_min_area": float(
                payload.get("truck_min_area")
                if payload.get("truck_min_area") is not None
                else DEFAULT_NODE_TRUCK_MIN_AREA
            ),
            "scale_far": float(
                payload.get("scale_far")
                if payload.get("scale_far") is not None
                else DEFAULT_NODE_SCALE_FAR
            ),
            "scale_near": float(
                payload.get("scale_near")
                if payload.get("scale_near") is not None
                else DEFAULT_NODE_SCALE_NEAR
            ),
        }
        if payload.get("truck_min_height_ratio") is not None:
            ratio = float(payload["truck_min_height_ratio"])
            if ratio < 0.0:
                raise ValueError("truck_min_height_ratio must be >= 0")
            entry["truck_min_height_ratio"] = ratio
        if payload.get("allowed_directions") is not None:
            dirs = payload["allowed_directions"]
            if not isinstance(dirs, list):
                raise ValueError("allowed_directions must be a list")
            entry["allowed_directions"] = list(dirs)
        entry["zones"] = _normalize_zones(payload.get("zones"))

        nodes.append(entry)
        doc["nodes"] = nodes
        _atomic_write_doc(path, raw, doc)
        return copy.deepcopy(entry)


def update_node_entry(
    node_id: str,
    updates: dict,
    path=None,
    redacted_source_matcher=None,
) -> tuple[dict, bool]:
    """Update an existing node entry in nodes.yaml; returns (saved_node, source_changed)."""
    if not isinstance(updates, dict):
        raise ValueError("invalid node payload")
    path = Path(path) if path else _DEFAULT_PATH
    with _LOCK:
        raw = path.read_text(encoding="utf-8") if path.exists() else ""
        doc = yaml.safe_load(raw) or {}
        nodes = list(doc.get("nodes") or [])
        target = next((n for n in nodes if isinstance(n, dict) and n.get("id") == node_id), None)
        if target is None:
            raise KeyError(f"node {node_id} not found in {path.name}")

        if "nama" in updates and updates["nama"] is not None:
            nama = str(updates["nama"]).strip()
            if not nama:
                raise ValueError("nama cannot be empty")
            target["nama"] = nama
        if "lat" in updates and updates["lat"] is not None:
            target["lat"] = _validate_coord(updates["lat"], "lat", -90.0, 90.0)
        if "lng" in updates and updates["lng"] is not None:
            target["lng"] = _validate_coord(updates["lng"], "lng", -180.0, 180.0)

        source_changed = False
        if "source" in updates:
            raw_src = updates["source"]
            old_src = target.get("source")
            if raw_src is not None:
                text_src = str(raw_src).strip()
                keep_old = (
                    text_src == ""
                    or "***:***@" in text_src
                    or (
                        redacted_source_matcher is not None
                        and old_src is not None
                        and bool(redacted_source_matcher(old_src, text_src))
                    )
                )
                if not keep_old:
                    new_src = _validate_source(raw_src)
                    if new_src != old_src:
                        target["source"] = new_src
                        source_changed = True

        for num_key in ("truck_min_area", "scale_far", "scale_near"):
            if num_key in updates and updates[num_key] is not None:
                target[num_key] = float(updates[num_key])
        if "truck_min_height_ratio" in updates:
            if updates["truck_min_height_ratio"] is None:
                target.pop("truck_min_height_ratio", None)
            else:
                ratio = float(updates["truck_min_height_ratio"])
                if ratio < 0.0:
                    raise ValueError("truck_min_height_ratio must be >= 0")
                target["truck_min_height_ratio"] = ratio
        if "allowed_directions" in updates:
            dirs = updates["allowed_directions"]
            if dirs is None or dirs == []:
                target.pop("allowed_directions", None)
            elif isinstance(dirs, list):
                target["allowed_directions"] = list(dirs)
            else:
                raise ValueError("allowed_directions must be a list")
        if "zones" in updates and updates["zones"] is not None:
            target["zones"] = _normalize_zones(updates["zones"])

        doc["nodes"] = nodes
        _atomic_write_doc(path, raw, doc)
        return copy.deepcopy(target), source_changed


def delete_node_entry(node_id: str, path=None) -> dict:
    """Remove `node_id` from nodes.yaml atomically and return the removed entry."""
    path = Path(path) if path else _DEFAULT_PATH
    with _LOCK:
        raw = path.read_text(encoding="utf-8") if path.exists() else ""
        doc = yaml.safe_load(raw) or {}
        nodes = list(doc.get("nodes") or [])
        removed = None
        kept = []
        for n in nodes:
            if isinstance(n, dict) and n.get("id") == node_id and removed is None:
                removed = copy.deepcopy(n)
            else:
                kept.append(n)
        if removed is None:
            raise KeyError(f"node {node_id} not found in {path.name}")
        doc["nodes"] = kept
        _atomic_write_doc(path, raw, doc)
        return removed


def save_zones(node_id: str, zones, path=None) -> list[dict]:
    """Normalize and atomically replace `node_id`'s zones list in nodes.yaml."""
    normalized = normalize_zones(zones, allow_empty=False, default_on_none=False)
    path = Path(path) if path else _DEFAULT_PATH
    with _LOCK:
        raw = path.read_text(encoding="utf-8") if path.exists() else ""
        doc = yaml.safe_load(raw) or {}
        nodes = doc.get("nodes") or []
        for node in nodes:
            if isinstance(node, dict) and node.get("id") == node_id:
                node["zones"] = copy.deepcopy(normalized)
                break
        else:
            raise KeyError(f"node {node_id} not found in {path.name}")
        _atomic_write_doc(path, raw, doc)
        return copy.deepcopy(normalized)


def persist_zone(node_id: str, pixel_points, zone_name: str = "zone",
                 path=None) -> list:
    """Overwrite `node_id`'s zones[0] polygon while keeping zone attrs & extra zones.

    Returns a shallow copy of the saved zones list. Raises KeyError when the
    node id is not in the registry file; callers log it and keep the in-memory zone."""
    path = Path(path) if path else _DEFAULT_PATH
    with _LOCK:
        raw = path.read_text(encoding="utf-8") if path.exists() else ""
        doc = yaml.safe_load(raw) or {}
        nodes = doc.get("nodes") or []
        saved_zones = None
        for node in nodes:
            if node.get("id") == node_id:
                existing_zones = node.get("zones")
                poly = [[int(x), int(y)] for x, y in pixel_points]
                if (isinstance(existing_zones, list) and existing_zones
                        and isinstance(existing_zones[0], dict)):
                    first = dict(existing_zones[0])
                    first["polygon"] = poly
                    first["points"] = [list(p) for p in poly]
                    first.setdefault("id", "zone_1")
                    first.setdefault("name", zone_name)
                    first.setdefault("direction", "all")
                    first.setdefault("color", LEGACY_DEFAULT_COLOR)
                    saved_zones = [first, *[dict(z) if isinstance(z, dict) else z for z in existing_zones[1:]]]
                else:
                    saved_zones = [{
                        "id": "zone_1",
                        "name": zone_name,
                        "direction": "all",
                        "color": LEGACY_DEFAULT_COLOR,
                        "points": [list(p) for p in poly],
                        "polygon": poly,
                    }]
                node["zones"] = saved_zones
                break
        else:
            raise KeyError(f"node {node_id} not found in {path.name}")
        _atomic_write_doc(path, raw, doc)
        return [dict(z) if isinstance(z, dict) else z for z in saved_zones]
