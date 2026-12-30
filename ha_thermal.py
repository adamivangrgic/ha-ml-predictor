#!/usr/bin/env python3
"""
HA ML Thermal: per-room temperature forecasts for Home Assistant (separate service, same container).

Started by the predictor (app.py) as a child process when THERMAL_CONFIG (default /data/thermal.yaml) exists.
It has its own SQLite DB (THERMAL_DB_PATH, default /data/thermal.db) and publishes via MQTT discovery.

Model (per room, first-order thermal model fitted with non-negative least squares):
    dT/dt = bias + loss*(T_out - T) + sun_am*S_am + sun_pm*S_pm + heat*H
            + win_loss*W*(T_out - T) + door_loss*D*(T_out - T) + presence*P
Learning stages:
  history_envelope  only room/outdoor temperature history exists (climate devices were pruned): loss + sun gain are
                    fitted on the lower envelope of the data; the heating rate is inferred from heat-up episodes.
  logged_heating    once enough heating states were logged by this service, everything is fitted properly.
Forecast bands and skill vs. "temperature stays the same" come from a chronological hold-out backtest and from
live scoring of the published forecasts.
"""
import json
import logging
import math
import os
import signal
import sqlite3
import sys
import time
import warnings
from collections import deque
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import paho.mqtt.client as mqtt
from scipy.optimize import nnls

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("ha-thermal")

HA_URL = os.getenv("HA_URL", "http://homeassistant.local:8123").rstrip("/")
HA_TOKEN = os.getenv("HA_TOKEN", "")
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USER = os.getenv("MQTT_USER", "")
MQTT_PASS = os.getenv("MQTT_PASS", "")
MQTT_PREFIX = os.getenv("MQTT_DISCOVERY_PREFIX", "homeassistant")
STATUS_TOPIC = os.getenv("THERMAL_STATUS_TOPIC", "ha_ml_thermal/availability")
CONFIG_PATH = os.getenv("THERMAL_CONFIG", "/data/thermal.yaml")
DB_PATH = os.getenv("THERMAL_DB_PATH", "/data/thermal.db")
LOOP_SECS = int(os.getenv("THERMAL_LOOP_SECS", "300"))
TRAIN_DAYS = int(os.getenv("THERMAL_TRAIN_DAYS", "28"))
MAX_ATTR_BYTES = 14000

HEADERS = {"Authorization": f"Bearer {HA_TOKEN}", "Content-Type": "application/json"}
STEP_MINS = 5
STEP_SECS = STEP_MINS * 60
DT_H = STEP_MINS / 60.0
K_FIT = 6  # fit on 30-minute temperature differences (averages out sensor quantisation)
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
HOME_COORDS = (None, None)
RUNTIME = {"errors": deque(maxlen=100), "loops": 0}
DEVICE_INFO = {
    "identifiers": ["ha_ml_thermal_service"], "name": "HA ML Thermal",
    "manufacturer": "Custom ML Service", "model": "Room Thermal Forecaster",
}

# --------------------------------------------------------------------------------------------
# Config (YAML). PyYAML is used when installed; otherwise a small built-in parser handles the simple schema.
# --------------------------------------------------------------------------------------------
def _strip_comment(line):
    out, quote_ch = [], None
    for i, ch in enumerate(line):
        if quote_ch:
            if ch == quote_ch:
                quote_ch = None
        elif ch in "\"'":
            quote_ch = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _split_top(text):
    parts, depth, cur, q = [], 0, [], None
    for ch in text:
        if q:
            cur.append(ch)
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
            cur.append(ch)
        elif ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def _scalar(tok):
    tok = tok.strip()
    if tok == "" or tok.lower() in ("null", "~"):
        return None
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
        return tok[1:-1]
    if tok.startswith("[") and tok.endswith("]"):
        inner = tok[1:-1].strip()
        return [] if not inner else [_scalar(x) for x in _split_top(inner)]
    if tok.lower() in ("true", "false"):
        return tok.lower() == "true"
    for cast in (int, float):
        try:
            return cast(tok)
        except ValueError:
            pass
    return tok


def _parse_block(lines, i, indent):
    if lines[i][1].startswith("- ") or lines[i][1] == "-":
        out = []
        while i < len(lines) and lines[i][0] == indent and (lines[i][1].startswith("- ") or lines[i][1] == "-"):
            out.append(_scalar(lines[i][1][1:]))
            i += 1
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == indent:
        key, sep, rest = lines[i][1].partition(":")
        if not sep:
            raise ValueError(f"cannot parse line: {lines[i][1]!r}")
        key, rest = key.strip(), rest.strip()
        i += 1
        if rest:
            out[key] = _scalar(rest)
        elif i < len(lines) and (lines[i][0] > indent or (lines[i][0] == indent and lines[i][1].startswith("- "))):
            out[key], i = _parse_block(lines, i, lines[i][0])
        else:
            out[key] = None
    return out, i


def mini_yaml(text):
    lines = []
    for raw in text.splitlines():
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ValueError("tabs are not allowed for indentation")
        line = _strip_comment(raw)
        if line.strip():
            lines.append((len(line) - len(line.lstrip(" ")), line.strip()))
    if not lines:
        return {}
    value, _ = _parse_block(lines, 0, lines[0][0])
    return value


def load_yaml(text):
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text) or {}
    except ImportError:
        return mini_yaml(text)


def _as_list(v):
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def parse_config(raw):
    """Validates the YAML structure and fills defaults. Raises ValueError with a readable message."""
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping with 'outdoor' and 'rooms'")
    st = raw.get("settings") or {}
    horizons = sorted({int(h) for h in _as_list(st.get("horizons_mins", [30, 60, 120, 240]))})
    main_h = int(st.get("main_horizon_mins", 60 if 60 in horizons else horizons[0]))
    if main_h not in horizons:
        horizons = sorted(horizons + [main_h])
    units = str(st.get("units", "celsius")).lower()
    if units not in ("celsius", "fahrenheit"):
        raise ValueError("settings.units must be 'celsius' or 'fahrenheit'")
    out = raw.get("outdoor") or {}
    if not out.get("temperature"):
        raise ValueError("outdoor.temperature is required (a temperature sensor or a weather.* entity)")
    rooms = raw.get("rooms")
    if not isinstance(rooms, dict) or not rooms:
        raise ValueError("define at least one room under 'rooms:'")
    parsed = {}
    for slug, r in rooms.items():
        r = r or {}
        if not r.get("temperature"):
            raise ValueError(f"room '{slug}': 'temperature' is required")
        logic = str(r.get("heating_logic", "any")).lower()
        if logic not in ("any", "all"):
            raise ValueError(f"room '{slug}': heating_logic must be 'any' or 'all'")
        parsed[str(slug)] = {
            "name": r.get("name") or str(slug).replace("_", " ").title(),
            "temperature": r["temperature"],
            "heating": _as_list(r.get("heating")),
            "heating_logic": logic,
            "windows": _as_list(r.get("windows")),
            "doors": _as_list(r.get("doors")),
            "presence": _as_list(r.get("presence")),
        }
    return {
        "settings": {
            "horizons_mins": horizons, "main_horizon_mins": main_h, "units": units,
            "retrain_minutes": int(st.get("retrain_minutes", 60)),
            "history_days": int(st.get("history_days", 14)),
        },
        "outdoor": {"temperature": out["temperature"], "cloud_coverage": out.get("cloud_coverage")},
        "rooms": parsed,
    }


def load_config(path=None):
    path = path or CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        return parse_config(load_yaml(fh.read()))


def build_registry(cfg):
    """entity_id -> set(kinds) that must be tracked: temp | cloud | binary | heat."""
    reg = {}

    def add(eid, kind):
        if eid:
            reg.setdefault(eid, set()).add(kind)

    add(cfg["outdoor"]["temperature"], "temp")
    add(cfg["outdoor"]["cloud_coverage"], "cloud")
    for r in cfg["rooms"].values():
        add(r["temperature"], "temp")
        for e in r["heating"]:
            add(e, "heat")
        for e in r["windows"] + r["doors"] + r["presence"]:
            add(e, "binary")
    return reg


def skey(kind, eid):
    return f"{kind}:{eid}"


# --------------------------------------------------------------------------------------------
# Time / value helpers
# --------------------------------------------------------------------------------------------
def parse_ts(s):
    dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def fmt_ts(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def norm_ts(s):
    try:
        return fmt_ts(parse_ts(s))
    except (ValueError, TypeError):
        return None


def note_error(msg):
    RUNTIME["errors"].append((datetime.now(timezone.utc), str(msg)[:300]))


def safe_round(x, n):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else round(x, n)


def sanitize(obj):
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


def to_attr_json(attrs, drop_order=()):
    attrs = sanitize(attrs)
    payload = json.dumps(attrs, default=str)
    for key in drop_order:
        if len(payload.encode("utf-8")) <= MAX_ATTR_BYTES:
            break
        attrs.pop(key, None)
        payload = json.dumps(attrs, default=str)
    return payload


def solar_features(ts, lat=None, lon=None):
    """Solar elevation (deg) and 'before solar noon' flag (NOAA approximation, no dependencies)."""
    n = len(ts)
    lat = HOME_COORDS[0] if lat is None else lat
    lon = HOME_COORDS[1] if lon is None else lon
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        return np.zeros(n), np.zeros(n, dtype=int)
    t = ts.tz_convert("UTC")
    doy = np.asarray(t.dayofyear, dtype=float)
    hour = np.asarray(t.hour + t.minute / 60.0 + t.second / 3600.0, dtype=float)
    g = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = (hour * 60.0 + eqtime + 4.0 * lon) % 1440.0
    ha = np.radians(tst / 4.0 - 180.0)
    latr = math.radians(lat)
    cosz = np.sin(latr) * np.sin(decl) + np.cos(latr) * np.cos(decl) * np.cos(ha)
    elev = 90.0 - np.degrees(np.arccos(np.clip(cosz, -1.0, 1.0)))
    return elev, (ha < 0).astype(int)


def sun_components(ts_mid, cloud_pct=None):
    """Sun gain drivers for bin midpoints: (morning-sun index, afternoon-sun index), each 0..1."""
    elev, rising = solar_features(ts_mid)
    idx = np.clip(np.sin(np.radians(elev)), 0.0, None)
    if cloud_pct is not None:
        idx = idx * (1.0 - 0.75 * np.clip(np.nan_to_num(np.asarray(cloud_pct, dtype=float), nan=0.0), 0, 100) / 100.0)
    return idx * rising, idx * (1 - rising)


# --------------------------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------------------------
def init_db(path=None):
    path = path or DB_PATH
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS samples (key TEXT, ts TEXT, value REAL, PRIMARY KEY (key, ts))")
    conn.execute("CREATE TABLE IF NOT EXISTS sync (key TEXT PRIMARY KEY, synced_until TEXT)")
    conn.execute("""CREATE TABLE IF NOT EXISTS forecast_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT, room TEXT, predicted_at TEXT, horizon_mins INTEGER,
        target_ts TEXT, predicted REAL, persist REAL, actual REAL)""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_fl ON forecast_log(room, target_ts)")
    conn.commit()
    return conn


def prune(conn, now_dt):
    cutoff = fmt_ts(now_dt - timedelta(days=TRAIN_DAYS + 1))
    for (key,) in conn.execute("SELECT DISTINCT key FROM samples").fetchall():
        row = conn.execute("SELECT MAX(ts) FROM samples WHERE key = ? AND ts < ?", (key, cutoff)).fetchone()
        if row and row[0]:  # keep one anchor row older than the window
            conn.execute("DELETE FROM samples WHERE key = ? AND ts < ?", (key, row[0]))
    conn.execute("DELETE FROM forecast_log WHERE predicted_at < ?", (fmt_ts(now_dt - timedelta(days=30)),))
    conn.commit()


def load_series(conn, key, start_dt):
    rows = conn.execute("SELECT ts, value FROM samples WHERE key = ? AND ts >= ? ORDER BY ts",
                        (key, fmt_ts(start_dt))).fetchall()
    anchor = conn.execute("SELECT ts, value FROM samples WHERE key = ? AND ts < ? ORDER BY ts DESC LIMIT 1",
                          (key, fmt_ts(start_dt))).fetchone()
    if anchor:
        rows = [anchor] + rows
    if not rows:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([r[0] for r in rows], format="ISO8601", utc=True)
    return pd.Series([r[1] for r in rows], index=idx, dtype=float)


def binned_mean(s, grid_start, n_bins):
    """Time-weighted mean per bin of a piecewise-constant series; NaN for bins starting before the first sample."""
    out = np.full(max(n_bins, 0), np.nan)
    if s.empty or n_bins <= 0:
        return out
    secs = (s.index - EPOCH).total_seconds().to_numpy()
    vals = s.to_numpy(float)
    g0 = (grid_start - EPOCH).total_seconds()
    edges = g0 + STEP_SECS * np.arange(n_bins + 1)
    ext = np.append(secs, max(edges[-1], secs[-1]) + 1.0)
    cum = np.concatenate([[0.0], np.cumsum(vals * np.diff(ext))])
    c = np.interp(edges, ext, cum)
    out = np.diff(c) / STEP_SECS
    out[edges[:-1] < secs[0]] = np.nan
    return out


# --------------------------------------------------------------------------------------------
# Home Assistant sync
# --------------------------------------------------------------------------------------------
UNITS = "celsius"


def to_c(x):
    return (x - 32.0) * 5.0 / 9.0 if UNITS == "fahrenheit" else x


def value_for(kind, eid, entry):
    state = entry.get("state")
    attrs = entry.get("attributes") or {}
    dom = eid.split(".", 1)[0]
    try:
        if kind == "temp":
            raw = attrs.get("temperature") if dom == "weather" else (
                attrs.get("current_temperature") if dom == "climate" else state)
            return None if raw in (None, "unknown", "unavailable", "") else to_c(float(raw))
        if kind == "cloud":
            raw = attrs.get("cloud_coverage", attrs.get("cloud_cover"))
            return None if raw is None else float(raw)
        if state in (None, "unknown", "unavailable"):
            return None
        if kind == "binary":
            return 1.0 if state == "on" else 0.0
        if kind == "heat":
            if dom == "climate":
                act = attrs.get("hvac_action")
                if act is not None:
                    return 1.0 if act == "heating" else 0.0
                return 1.0 if state == "heat" else 0.0  # mode only (less accurate)
            if dom in ("sensor", "number"):
                return min(1.0, max(0.0, float(state) / 100.0))  # valve / modulation percent
            return 1.0 if state == "on" else 0.0
    except (TypeError, ValueError):
        return None
    return None


def needs_attributes(eid, kinds):
    return eid.split(".", 1)[0] in ("weather", "climate") or "heat" in kinds and eid.startswith("climate.")


def _last_values(conn, keys):
    out = {}
    for k in keys:
        r = conn.execute("SELECT value FROM samples WHERE key = ? ORDER BY ts DESC LIMIT 1", (k,)).fetchone()
        out[k] = r[0] if r else None
    return out


def _store(conn, eid, kinds, entries, last):
    n = 0
    for e in entries:
        ts = norm_ts(e.get("last_updated") or e.get("last_changed") or "")
        if not ts:
            continue
        for kind in kinds:
            v = value_for(kind, eid, e)
            k = skey(kind, eid)
            if v is None or (last.get(k) is not None and abs(last[k] - v) < 1e-9):
                continue
            n += conn.execute("INSERT OR IGNORE INTO samples (key, ts, value) VALUES (?, ?, ?)", (k, ts, v)).rowcount
            last[k] = v
    return n


def sync_history(conn, registry, history_days, now_dt, live_states=None):
    """Fetches history since each entity's watermark (full attributes only where needed), then the live state."""
    earliest = now_dt - timedelta(days=TRAIN_DAYS)
    default_start = now_dt - timedelta(days=history_days)
    synced = {r[0]: parse_ts(r[1]) for r in conn.execute("SELECT key, synced_until FROM sync")}
    groups = {True: [], False: []}
    for eid, kinds in registry.items():
        groups[needs_attributes(eid, kinds)].append(eid)

    total = 0
    for attrs_needed, ids in groups.items():
        for i in range(0, len(ids), 20):
            chunk = ids[i:i + 20]
            keys = [skey(k, e) for e in chunk for k in registry[e]]
            start = max(min(synced.get(k, default_start) for k in keys), earliest)
            params = {"filter_entity_id": ",".join(chunk), "end_time": fmt_ts(now_dt)}
            if attrs_needed:
                params["significant_changes_only"] = "0"
            else:
                params["minimal_response"] = "1"
                params["no_attributes"] = "1"
            try:
                resp = requests.get(f"{HA_URL}/api/history/period/{quote(fmt_ts(start), safe='')}",
                                    headers=HEADERS, params=params, timeout=90)
                if resp.status_code != 200:
                    log.warning(f"History fetch returned HTTP {resp.status_code}")
                    note_error(f"history HTTP {resp.status_code}")
                    continue
                last = _last_values(conn, keys)
                for entity_history in resp.json():
                    if not entity_history:
                        continue
                    eid = entity_history[0].get("entity_id")
                    if eid in registry:
                        total += _store(conn, eid, registry[eid], entity_history, last)
                conn.executemany("INSERT OR REPLACE INTO sync (key, synced_until) VALUES (?, ?)",
                                 [(k, fmt_ts(now_dt)) for k in keys])
                conn.commit()
            except Exception as e:
                log.warning(f"History sync failed: {e}")
                note_error(f"history sync: {e}")

    if live_states:  # make sure the very latest state is stored even if history lags
        last = _last_values(conn, [skey(k, e) for e, ks in registry.items() for k in ks])
        for eid, kinds in registry.items():
            if eid in live_states:
                total += _store(conn, eid, kinds, [live_states[eid]], last)
        conn.commit()
    return total


def fetch_live_states(registry):
    resp = requests.get(f"{HA_URL}/api/states", headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return {s["entity_id"]: s for s in resp.json() if s["entity_id"] in registry}


def fetch_home_coords():
    global HOME_COORDS
    try:
        r = requests.get(f"{HA_URL}/api/states/zone.home", headers=HEADERS, timeout=10)
        if r.status_code == 200:
            a = r.json().get("attributes", {})
            if a.get("latitude") is not None and a.get("longitude") is not None:
                HOME_COORDS = (a["latitude"], a["longitude"])
                return True
    except Exception as e:
        log.warning(f"Could not fetch zone.home: {e}")
    return False


# --------------------------------------------------------------------------------------------
# Room frame, fitting, simulation, backtest
# --------------------------------------------------------------------------------------------
def _combine(stack, logic):
    """stack: (n_devices, n_bins) fractions with NaN = unknown."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if logic == "all":
            out = np.nanmin(stack, axis=0)
            out[np.isnan(stack).any(axis=0)] = np.nan
        else:
            out = np.nanmax(stack, axis=0)
    return out


def build_room_frame(conn, room, cfg, now_dt):
    """5-minute feature grid for one room. Returns (frame, status_message)."""
    start_limit = now_dt - timedelta(days=TRAIN_DAYS)
    temp_s = load_series(conn, skey("temp", room["temperature"]), start_limit)
    out_s = load_series(conn, skey("temp", cfg["outdoor"]["temperature"]), start_limit)
    if temp_s.empty:
        return None, "waiting for room temperature history"
    if out_s.empty:
        return None, "waiting for outdoor temperature history"
    step = f"{STEP_MINS}min"
    start_bin = max(temp_s.index[0].ceil(step), pd.Timestamp(start_limit).ceil(step))
    end_bin = pd.Timestamp(now_dt).floor(step)
    n = int((end_bin - start_bin) / pd.Timedelta(step))
    if n < 24:
        return None, "not enough temperature history yet"
    idx = pd.date_range(start_bin, periods=n, freq=step)

    cloud = None
    if cfg["outdoor"]["cloud_coverage"]:
        cs = load_series(conn, skey("cloud", cfg["outdoor"]["cloud_coverage"]), start_limit)
        if not cs.empty:
            cloud = binned_mean(cs, start_bin, n)
    sun_am, sun_pm = sun_components(idx + pd.Timedelta(minutes=STEP_MINS / 2), cloud)

    def device_stack(eids, kind):
        return np.vstack([binned_mean(load_series(conn, skey(kind, e), start_limit), start_bin, n) for e in eids]) \
            if eids else None

    heat = None
    hs = device_stack(room["heating"], "heat")
    if hs is not None:
        heat = _combine(hs, room["heating_logic"])

    def open_fraction(eids):
        st = device_stack(eids, "binary")
        return np.zeros(n) if st is None else np.nan_to_num(_combine(st, "any"), nan=0.0)

    frame = pd.DataFrame({
        "T": binned_mean(temp_s, start_bin, n),
        "Tout": binned_mean(out_s, start_bin, n),
        "sun_am": sun_am, "sun_pm": sun_pm,
        "H": heat if heat is not None else np.full(n, np.nan),
        "W": open_fraction(room["windows"]), "D": open_fraction(room["doors"]),
        "P": open_fraction(room["presence"]),
    }, index=idx)
    return frame, "ok"


def design(frame):
    loss = frame["Tout"] - frame["T"]
    X = pd.DataFrame({
        "loss": loss, "sun_am": frame["sun_am"], "sun_pm": frame["sun_pm"], "heat": frame["H"],
        "win_loss": frame["W"] * loss, "door_loss": frame["D"] * loss, "presence": frame["P"],
    }, index=frame.index)
    Xm = X.rolling(K_FIT).mean().shift(-(K_FIT - 1))  # mean over [t, t+K)
    y = ((frame["T"].shift(-K_FIT) - frame["T"]) / (K_FIT * DT_H)).clip(-8, 8)
    return Xm, y


MIN_H_ROWS, MIN_H_ON_ROWS, MIN_H_OFF_ROWS = 144, 24, 72  # 12 h known, >=2 h on, >=6 h off


def _nnls_with_bias(A, y, weights=None, free_bias=True):
    """Non-negative least squares; the optional free-sign intercept is split into two non-negative columns."""
    Aaug = np.hstack([A, np.ones((len(A), 1)), -np.ones((len(A), 1))]) if free_bias else A
    if weights is not None:
        sw = np.sqrt(weights)
        coef, _ = nnls(Aaug * sw[:, None], y * sw, maxiter=5000)
    else:
        coef, _ = nnls(Aaug, y, maxiter=5000)
    return (coef[:-2], coef[-2] - coef[-1]) if free_bias else (coef, 0.0)


def fit_room(frame, has_heating_devices):
    """Returns (params, message). params = {stage, coef{name: value}, bias, heat_source, n_rows, ...}."""
    X, y = design(frame)
    names = ["loss", "sun_am", "sun_pm"]
    if frame["W"].max() > 0:
        names.append("win_loss")
    if frame["D"].max() > 0:
        names.append("door_loss")
    if frame["P"].std() > 0:
        names.append("presence")

    known = X["heat"].notna() & y.notna() & X[names].notna().all(axis=1)
    n_known = int(known.sum())
    n_on = int((X.loc[known, "heat"] > 0.5).sum())
    n_off = int((X.loc[known, "heat"] <= 0.5).sum())
    stage_b = has_heating_devices and n_known >= MIN_H_ROWS and n_on >= MIN_H_ON_ROWS and n_off >= MIN_H_OFF_ROWS

    if stage_b:
        cols = names + ["heat"]
        d = X.loc[known, cols]
        coef, bias = _nnls_with_bias(d.to_numpy(), y.loc[known].to_numpy())
        c = dict(zip(cols, coef))
        params = {"stage": "logged_heating", "coef": c, "bias": float(bias), "heat_source": "logged",
                  "n_rows": int(len(d))}
        resid = y.loc[known].to_numpy() - (d.to_numpy() @ coef + bias)
    else:
        ok = y.notna() & X[names].notna().all(axis=1)
        if int(ok.sum()) < 288:  # < 24 h of usable rows
            return None, "need at least 24 h of usable temperature history"
        A, yy = X.loc[ok, names].to_numpy(), y.loc[ok].to_numpy()
        w = np.ones(len(yy))
        for _ in range(20):
            # Lower-envelope (expectile) fit: positive residuals are heating (or sun), so they are down-weighted.
            # No intercept here: it would absorb the average heating, which is learned from logged data later.
            coef, bias = _nnls_with_bias(A, yy, w, free_bias=False)
            r = yy - (A @ coef + bias)
            w = np.where(r > 0, 0.05, 0.95)
        c = dict(zip(names, coef))
        resid = yy - (A @ coef + bias)
        params = {"stage": "history_envelope", "coef": c, "bias": float(bias), "n_rows": int(len(yy)),
                  "heat_source": None}
        if has_heating_devices:
            params["coef"]["heat"] = float(np.clip(np.quantile(resid, 0.9), 0.2, 6.0))
            params["heat_source"] = "inferred"
    params["coef"]["loss"] = float(np.clip(params["coef"].get("loss", 0.0), 0.0, 3.0))
    params["rmse"] = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else None
    params["heat_rows_logged"] = n_known
    return params, "ok"


def simulate(params, T0, Tout0, sun_am, sun_pm, W0, D0, P0, duty, steps):
    """Vectorised Euler simulation. T0.. are (n,), sun_* (n, steps), duty (n,). Returns (n, steps+1)."""
    c, b = params["coef"], params["bias"]
    T = np.empty((len(T0), steps + 1))
    T[:, 0] = T0
    for k in range(steps):
        loss = Tout0 - T[:, k]
        rate = (b + c.get("loss", 0) * loss + c.get("sun_am", 0) * sun_am[:, k] + c.get("sun_pm", 0) * sun_pm[:, k]
                + c.get("heat", 0) * duty + c.get("win_loss", 0) * W0 * loss + c.get("door_loss", 0) * D0 * loss
                + c.get("presence", 0) * P0)
        T[:, k + 1] = T[:, k] + DT_H * rate
    return T


def backtest(params, frame, start_pos, horizons):
    """Chronological hold-out: forecasts every 30 min with live-like assumptions (outdoor/windows/presence persist,
    heating at its last-hour duty). Returns {h: {mae, persist_mae, n, q10, q90}}."""
    steps = max(h // STEP_MINS for h in horizons)
    n = len(frame)
    origins = np.arange(start_pos, n - steps, 6)
    if len(origins) < 20:
        return {}
    T, Tout = frame["T"].to_numpy(), frame["Tout"].to_numpy()
    cols = origins[:, None] + np.arange(steps)[None, :]
    duty = frame["H"].fillna(0).rolling(12, min_periods=1).mean().to_numpy()[origins]
    traj = simulate(params, T[origins], Tout[origins], frame["sun_am"].to_numpy()[cols], frame["sun_pm"].to_numpy()[cols],
                    frame["W"].to_numpy()[origins], frame["D"].to_numpy()[origins], frame["P"].to_numpy()[origins],
                    duty, steps)
    out = {}
    for h in horizons:
        hs = h // STEP_MINS
        actual = T[origins + hs]
        pred = traj[:, hs]
        ok = np.isfinite(actual) & np.isfinite(pred) & np.isfinite(T[origins])
        if int(ok.sum()) < 20:
            continue
        err = actual[ok] - pred[ok]
        out[h] = {
            "mae": float(np.mean(np.abs(err))),
            "persist_mae": float(np.mean(np.abs(actual[ok] - T[origins][ok]))),
            "n": int(ok.sum()), "q10": float(np.quantile(err, 0.1)), "q90": float(np.quantile(err, 0.9)),
        }
    return out


def train_room(frame, has_heating, horizons):
    """Fit on everything for the live model; a model fitted on the first 75 % is back-tested on the last 25 %."""
    params, msg = fit_room(frame, has_heating)
    if params is None:
        return None, msg
    params["horizons"] = horizons
    params["backtest"] = {}
    split = int(len(frame) * 0.75)
    if split >= 288 * 4 and len(frame) - split >= 288:
        sub, _ = fit_room(frame.iloc[:split], has_heating)
        if sub is not None:
            if "heat" in params["coef"] and "heat" not in sub["coef"]:
                sub["coef"]["heat"] = params["coef"]["heat"]
            params["backtest"] = backtest(sub, frame, split, horizons)
    return params, "ok"


# --------------------------------------------------------------------------------------------
# Live forecast, scoring
# --------------------------------------------------------------------------------------------
def latest_value(conn, key):
    r = conn.execute("SELECT ts, value FROM samples WHERE key = ? ORDER BY ts DESC LIMIT 1", (key,)).fetchone()
    return (parse_ts(r[0]), r[1]) if r else (None, None)


def forecast_room(conn, params, room, cfg, now_dt, horizons):
    """Live forecast. Returns (attributes dict, {h: predicted}) or (None, msg)."""
    t_ts, T_now = latest_value(conn, skey("temp", room["temperature"]))
    o_ts, Tout_now = latest_value(conn, skey("temp", cfg["outdoor"]["temperature"]))
    if T_now is None or Tout_now is None:
        return None, "no current temperature"
    stale = (now_dt - t_ts).total_seconds() / 3600.0
    steps = max(h // STEP_MINS for h in horizons)

    cloud_now = None
    if cfg["outdoor"]["cloud_coverage"]:
        _, cloud_now = latest_value(conn, skey("cloud", cfg["outdoor"]["cloud_coverage"]))
    mids = pd.DatetimeIndex([now_dt + timedelta(minutes=STEP_MINS * (k + 0.5)) for k in range(steps)])
    sun_am, sun_pm = sun_components(mids, None if cloud_now is None else np.full(steps, cloud_now))

    def now_open(eids, kind="binary"):
        vals = [latest_value(conn, skey(kind, e))[1] for e in eids]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else 0.0

    W0, D0, P0 = now_open(room["windows"]), now_open(room["doors"]), now_open(room["presence"])

    duty = None
    if room["heating"]:
        start = pd.Timestamp(now_dt).floor(f"{STEP_MINS}min") - pd.Timedelta(minutes=60)
        stack = np.vstack([binned_mean(load_series(conn, skey("heat", e), now_dt - timedelta(hours=3)), start, 12)
                           for e in room["heating"]])
        comb = _combine(stack, room["heating_logic"])
        if np.isfinite(comb).any():
            duty = float(np.nanmean(comb))

    def run(d):
        return simulate(params, np.array([T_now]), np.array([Tout_now]), sun_am[None, :], sun_pm[None, :],
                        np.array([W0]), np.array([D0]), np.array([P0]), np.array([d]), steps)[0]

    traj = run(duty or 0.0)
    has_heat = "heat" in params["coef"]
    on_traj = run(1.0) if has_heat else None
    off_traj = run(0.0) if has_heat else None
    bt = params.get("backtest", {})
    attrs, preds = {}, {}
    for h in horizons:
        hs = h // STEP_MINS
        p = float(traj[hs])
        preds[h] = p
        attrs[f"predicted_temp_{h}m"] = round(p, 2)
        if h in bt:
            attrs[f"predicted_temp_{h}m_p10"] = round(p + bt[h]["q10"], 2)
            attrs[f"predicted_temp_{h}m_p90"] = round(p + bt[h]["q90"], 2)
        if has_heat:
            attrs[f"predicted_temp_{h}m_heating_on"] = round(float(on_traj[hs]), 2)
            attrs[f"predicted_temp_{h}m_heating_off"] = round(float(off_traj[hs]), 2)
    attrs.update({
        "current_temperature": round(T_now, 2), "outdoor_temperature": round(Tout_now, 2),
        "heating_duty_last_hour": safe_round(duty, 2),
        "heating_state_known": duty is not None,
        "windows_open": bool(W0 > 0.5), "doors_open": bool(D0 > 0.5), "presence": bool(P0 > 0.5),
        "temperature_sensor_age_h": round(stale, 1),
    })
    return attrs, preds


def record_forecast(conn, room_slug, now_dt, preds, T_now):
    cutoff = fmt_ts(now_dt - timedelta(minutes=14))
    if conn.execute("SELECT 1 FROM forecast_log WHERE room = ? AND predicted_at >= ? LIMIT 1",
                    (room_slug, cutoff)).fetchone():
        return
    conn.executemany(
        "INSERT INTO forecast_log (room, predicted_at, horizon_mins, target_ts, predicted, persist) VALUES (?,?,?,?,?,?)",
        [(room_slug, fmt_ts(now_dt), h, fmt_ts(now_dt + timedelta(minutes=h)), p, T_now) for h, p in preds.items()])
    conn.commit()


def evaluate_forecasts(conn, room_slug, temp_key, now_dt):
    """Fills in actuals for due forecasts and returns 7-day live scores {horizon: {...}}."""
    pending = conn.execute("SELECT id, target_ts FROM forecast_log WHERE room = ? AND actual IS NULL AND target_ts <= ?",
                           (room_slug, fmt_ts(now_dt))).fetchall()
    for row_id, target_ts in pending:
        r = conn.execute("SELECT value FROM samples WHERE key = ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                         (temp_key, target_ts)).fetchone()
        if r:
            conn.execute("UPDATE forecast_log SET actual = ? WHERE id = ?", (r[0], row_id))
    conn.commit()
    rows = conn.execute(
        "SELECT horizon_mins, predicted, persist, actual FROM forecast_log WHERE room = ? AND actual IS NOT NULL "
        "AND predicted_at >= ?", (room_slug, fmt_ts(now_dt - timedelta(days=7)))).fetchall()
    scores = {}
    if rows:
        df = pd.DataFrame(rows, columns=["h", "pred", "persist", "actual"])
        for h, g in df.groupby("h"):
            mae, pmae = float((g["actual"] - g["pred"]).abs().mean()), float((g["actual"] - g["persist"]).abs().mean())
            scores[f"{int(h)}m"] = {"n": int(len(g)), "mae": round(mae, 3), "persist_mae": round(pmae, 3),
                                    "skill": round(1 - mae / pmae, 3) if pmae > 1e-9 else None}
    return scores


# --------------------------------------------------------------------------------------------
# MQTT
# --------------------------------------------------------------------------------------------
def setup_mqtt():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if MQTT_USER:
        client.username_pw_set(MQTT_USER, MQTT_PASS)
    client.will_set(STATUS_TOPIC, "offline", retain=True)
    client.on_connect = lambda c, userdata, flags, reason_code, properties=None: c.publish(
        STATUS_TOPIC, "online", retain=True)
    client.reconnect_delay_set(min_delay=1, max_delay=60)
    client.connect(MQTT_HOST, MQTT_PORT, 60)
    client.loop_start()
    return client


def publish_entity(client, component, unique_id, name, state, attributes=None, extra=None, drop_order=()):
    base = f"{MQTT_PREFIX}/{component}/{unique_id}"
    cfg = {"name": name, "default_entity_id": f"{component}.{unique_id}", "unique_id": unique_id,
           "state_topic": f"{base}/state", "availability_topic": STATUS_TOPIC, "device": DEVICE_INFO}
    if attributes is not None:
        cfg["json_attributes_topic"] = f"{base}/attributes"
    if extra:
        cfg.update(extra)
    client.publish(f"{base}/config", json.dumps(cfg), retain=True)
    client.publish(f"{base}/state", str(state), retain=True)
    if attributes is not None:
        client.publish(f"{base}/attributes", to_attr_json(attributes, drop_order), retain=True)


# --------------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------------
ROOM_STATE = {}


def process_room(conn, client, slug, room, cfg, now_dt):
    st = ROOM_STATE.setdefault(slug, {"params": None, "trained_at": None})
    horizons = cfg["settings"]["horizons_mins"]
    main_h = cfg["settings"]["main_horizon_mins"]
    status = {"room": slug}
    frame, msg = build_room_frame(conn, room, cfg, now_dt)
    if frame is None:
        status["status"] = msg
        publish_entity(client, "sensor", f"thermal_{slug}_forecast", f"{room['name']} Temperature Forecast",
                       "unknown", {"status": msg}, extra={"device_class": "temperature", "unit_of_measurement": "°C"})
        return status

    status["data_hours_temperature"] = round(len(frame) * STEP_MINS / 60.0, 1)
    status["data_hours_heating_logged"] = round(float(frame["H"].notna().sum()) * STEP_MINS / 60.0, 1)

    retrain = (st["params"] is None or st["trained_at"] is None
               or (now_dt - st["trained_at"]).total_seconds() >= cfg["settings"]["retrain_minutes"] * 60)
    if retrain:
        params, msg = train_room(frame, bool(room["heating"]), horizons)
        if params is not None:
            if st["params"] is None or st["params"]["stage"] != params["stage"]:
                log.info(f"{slug}: model stage '{params['stage']}' (rows={params['n_rows']}, "
                         f"heat={params['coef'].get('heat')}, source={params['heat_source']})")
            st["params"], st["trained_at"] = params, now_dt
        else:
            st["params"] = None
            status["status"] = msg
    params = st["params"]
    if params is None:
        status.setdefault("status", "learning")
        publish_entity(client, "sensor", f"thermal_{slug}_forecast", f"{room['name']} Temperature Forecast", "unknown",
                       {"status": status["status"], **{k: v for k, v in status.items() if k != "room"}},
                       extra={"device_class": "temperature", "unit_of_measurement": "°C"})
        return status

    attrs, preds = forecast_room(conn, params, room, cfg, now_dt, horizons)
    if attrs is None:
        status["status"] = preds
        return status
    record_forecast(conn, slug, now_dt, preds, attrs["current_temperature"])
    live = evaluate_forecasts(conn, slug, skey("temp", room["temperature"]), now_dt)

    c = params["coef"]
    bt_scores = {f"{h}m": {"mae": round(v["mae"], 3), "persist_mae": round(v["persist_mae"], 3),
                           "skill": round(1 - v["mae"] / v["persist_mae"], 3) if v["persist_mae"] > 1e-9 else None,
                           "n": v["n"]} for h, v in params.get("backtest", {}).items()}
    learning_note = None
    if room["heating"] and params["stage"] == "history_envelope":
        learning_note = (f"heating rate is inferred; logging heating states ({status['data_hours_heating_logged']} h "
                         f"so far, needs about 12 h incl. on/off periods)")
    elif not room["heating"]:
        learning_note = "no heating devices configured: forecasts assume free-running temperature"
    elif attrs["heating_state_known"] is False:
        learning_note = "heating state not available yet: forecast assumes heating off"
    attrs.update({
        "status": "ok", "note": learning_note, "model_stage": params["stage"],
        "heat_rate_c_per_h": safe_round(c.get("heat"), 2), "heat_rate_source": params["heat_source"],
        "heat_loss_per_h": safe_round(c.get("loss"), 3),
        "time_constant_h": safe_round(1.0 / c["loss"], 1) if c.get("loss", 0) > 1e-3 else None,
        "solar_gain_morning_c_per_h": safe_round(c.get("sun_am"), 2),
        "solar_gain_afternoon_c_per_h": safe_round(c.get("sun_pm"), 2),
        "window_open_extra_loss_per_h": safe_round(c.get("win_loss"), 3),
        "door_open_extra_loss_per_h": safe_round(c.get("door_loss"), 3),
        "fit_rmse_c_per_h": safe_round(params.get("rmse"), 3),
        "holdout_scores": bt_scores, "live_scores_7d": live,
        "data_hours_temperature": status["data_hours_temperature"],
        "data_hours_heating_logged": status["data_hours_heating_logged"],
        "model_trained_at": st["trained_at"].isoformat(),
    })
    publish_entity(
        client, "sensor", f"thermal_{slug}_forecast", f"{room['name']} Temperature Forecast",
        round(preds[main_h], 1), attrs,
        extra={"device_class": "temperature", "unit_of_measurement": "°C", "state_class": "measurement",
               "icon": "mdi:thermometer-chevron-up"},
        drop_order=("holdout_scores", "live_scores_7d"),
    )
    status.update({"status": "ok", "stage": params["stage"], "heat_rate_c_per_h": safe_round(c.get("heat"), 2),
                   "heat_rate_source": params["heat_source"]})
    return status


def publish_status(client, conn, statuses):
    now = datetime.now(timezone.utc)
    errs24 = sum(1 for ts, _ in RUNTIME["errors"] if (now - ts).total_seconds() < 86400)
    attrs = {
        "rooms": {s["room"]: {k: v for k, v in s.items() if k != "room"} for s in statuses},
        "db_size_mb": round(os.path.getsize(DB_PATH) / 1e6, 2) if os.path.exists(DB_PATH) else None,
        "loops_completed": RUNTIME["loops"], "errors_24h": errs24,
        "last_error": RUNTIME["errors"][-1][1] if RUNTIME["errors"] else None,
        "home_coordinates_known": HOME_COORDS[0] is not None,
    }
    publish_entity(client, "sensor", "thermal_status", "HA ML Thermal Status", now.isoformat(), attrs,
                   extra={"device_class": "timestamp", "entity_category": "diagnostic", "icon": "mdi:thermometer-check"})


def main():
    global UNITS
    if not HA_TOKEN:
        raise SystemExit("HA_TOKEN environment variable is required.")
    cfg = load_config()
    UNITS = cfg["settings"]["units"]
    registry = build_registry(cfg)
    log.info(f"Thermal service: {len(cfg['rooms'])} room(s), {len(registry)} entities, "
             f"horizons {cfg['settings']['horizons_mins']} min")

    def _term(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _term)
    conn = init_db()
    client = setup_mqtt()
    fetch_home_coords()
    last_prune = None
    try:
        while True:
            started = time.time()
            statuses = []
            try:
                now_dt = datetime.now(timezone.utc)
                if HOME_COORDS[0] is None:
                    fetch_home_coords()
                live = fetch_live_states(registry)
                sync_history(conn, registry, cfg["settings"]["history_days"], now_dt, live)
                for slug, room in cfg["rooms"].items():
                    try:
                        statuses.append(process_room(conn, client, slug, room, cfg, now_dt))
                    except Exception as e:
                        log.error(f"Room {slug} failed: {e}", exc_info=True)
                        note_error(f"{slug}: {e}")
                        statuses.append({"room": slug, "status": f"error: {e}"})
                if last_prune is None or (now_dt - last_prune).total_seconds() > 86400:
                    prune(conn, now_dt)
                    last_prune = now_dt
                RUNTIME["loops"] += 1
                publish_status(client, conn, statuses)
                log.info("; ".join(f"{s['room']}: {s.get('status')}"
                                   + (f" [{s.get('stage')}]" if s.get("stage") else "") for s in statuses))
            except Exception as e:
                log.error(f"Thermal loop error: {e}", exc_info=True)
                note_error(f"loop: {e}")
            time.sleep(max(5.0, LOOP_SECS - (time.time() - started)))
    finally:
        try:
            client.publish(STATUS_TOPIC, "offline", retain=True).wait_for_publish(timeout=3)
            client.loop_stop()
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
