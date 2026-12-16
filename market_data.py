"""Kalshi and Polymarket win probabilities at a given moment of an NFL game.

Successful responses are cached as JSON in wp_cache/. Delete the kalshi_list_* and
poly_events_* files there to pick up newly listed games.

kalshi_wp and polymarket_wp take a row dict with gameday ("YYYY-MM-DD"), target_team
and play_unix_ts (when the play started), and return the target team's win probability
(0-1) or None. Only prices from before the play started are used.
"""
import datetime as dt
import hashlib
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import requests

CACHE = "wp_cache"
os.makedirs(CACHE, exist_ok=True)
ET = ZoneInfo("America/New_York")


# ---- Request stats, HTTP + cache ---------------------------------------------------
STATS = Counter()
_lock = threading.Lock()
_tls = threading.local()


def bump(key):
    with _lock:
        STATS[key] += 1


def show_stats(prefix=""):
    for k, v in sorted(STATS.items()):
        if k.startswith(prefix):
            print(f"  {k:<40} {v}")


def _session():
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
        _tls.s.headers["User-Agent"] = "Mozilla/5.0 (nfl-wp-research)"
    return _tls.s


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)          # atomic: no half-written cache files


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError):
        os.remove(path)            # corrupt file -> refetch
        return None


def get_json(url, params=None, cache_name=None, tag=""):
    # GET with cache + retry on 429/5xx. Only caches successful, non-empty JSON.
    path = os.path.join(CACHE, cache_name) if cache_name else None
    if path and os.path.exists(path):
        data = read_json(path)
        if data is not None:
            return data
    for attempt in range(4):
        try:
            r = _session().get(url, params=params, timeout=20)
        except requests.RequestException:
            bump(f"{tag} network_error")
            time.sleep(1 + attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 1 + 2 * attempt)))
            continue
        if r.status_code != 200:
            bump(f"{tag} http_{r.status_code}")
            return None
        try:
            data = r.json()
        except ValueError:
            bump(f"{tag} not_json")
            return None
        if path and data:
            write_json(path, data)
        time.sleep(0.06)
        return data
    bump(f"{tag} retries_exhausted")
    return None


def short_hash(s):
    return hashlib.md5(str(s).encode()).hexdigest()[:12]


def run_parallel(fn, rows, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, rows))


# ---- Play timestamp (nflfastR time_of_day is UTC wall clock) ---------------------
def play_unix_ts(row):
    """Unix time the play started, or None when the play-by-play has no clock time."""
    tod = str(row.get("time_of_day") or "").strip()
    try:
        if "T" in tod:
            return int(dt.datetime.fromisoformat(tod.replace("Z", "+00:00")).timestamp())
        t = dt.time.fromisoformat(tod[:8])
        d = dt.date.fromisoformat(str(row["gameday"]))
    except ValueError:
        return None
    if t.hour < 12:                              # late games roll past midnight UTC
        d += dt.timedelta(days=1)
    return int(dt.datetime.combine(d, t, tzinfo=dt.timezone.utc).timestamp())


# ---- Kalshi: 1-minute candle mid-price ---------------------------------------------
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_TEAM = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS"}        # Kalshi -> nflverse
KALSHI_ABBR = {v: k for k, v in KALSHI_TEAM.items()}           # nflverse -> Kalshi


def build_kalshi_lookup():
    lookup = {}
    for endpoint, is_hist in ((f"{KALSHI}/markets", False), (f"{KALSHI}/historical/markets", True)):
        cursor = None
        while True:
            params = {"series_ticker": "KXNFLGAME", "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            data = get_json(endpoint, params=params, tag="kalshi_list",
                            cache_name=f"kalshi_list_{int(is_hist)}_{short_hash(cursor or 'start')}.json")
            if not data:
                break
            for m in data.get("markets", []):
                parts = m.get("ticker", "").split("-")   # KXNFLGAME-25SEP04DALPHI-PHI
                if len(parts) != 3 or len(parts[1]) < 7:
                    continue
                try:
                    d = dt.datetime.strptime(parts[1][:7], "%y%b%d").strftime("%Y-%m-%d")
                except ValueError:
                    continue
                lookup.setdefault((d, KALSHI_TEAM.get(parts[2], parts[2])), (m["ticker"], is_hist))
            cursor = data.get("cursor")
            if not cursor:
                break
    return lookup


def _kpx(obj, key):
    # Kalshi price -> 0-1 probability, from either API format
    if not obj:
        return None
    v = obj.get(f"{key}_dollars")
    if v is None:
        v = obj.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1:
            return v / 100.0          # legacy integer cents
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def kalshi_wp(row, lookup):
    info, ts = lookup.get((row["gameday"], row["target_team"])), row["play_unix_ts"]
    if not info:
        bump("kalshi no_market_for_game")
        return None
    if not ts:
        bump("kalshi no_timestamp")
        return None
    ticker, is_hist = info
    params = {"start_ts": ts - 1800, "end_ts": ts + 300, "period_interval": 1}
    urls = [f"{KALSHI}/series/KXNFLGAME/markets/{ticker}/candlesticks",
            f"{KALSHI}/historical/markets/{ticker}/candlesticks"]
    if is_hist:
        urls.reverse()
    candles = None
    for i, u in enumerate(urls):
        d = get_json(u, params=params, cache_name=f"kalshi_{ticker}_{ts}_{i}.json", tag="kalshi_candles")
        if d and d.get("candlesticks"):
            candles = d["candlesticks"]
            break
    if not candles:
        bump("kalshi no_candles")
        return None
    before = [c for c in candles if c.get("end_period_ts", 0) <= ts]
    if not before:
        bump("kalshi no_candle_before_play")
        return None
    c = max(before, key=lambda c: c.get("end_period_ts", 0))
    bid, ask = _kpx(c.get("yes_bid"), "close"), _kpx(c.get("yes_ask"), "close")
    if bid is not None and ask is not None and 0 < ask - bid <= 0.10:
        bump("kalshi ok")
        return round((bid + ask) / 2, 4)          # mid of a tight book
    p = c.get("price") or {}
    px = _kpx(p, "close") or _kpx(p, "previous")
    if px is None:
        bump("kalshi candle_without_price")
        return None
    bump("kalshi ok")
    return round(px, 4)


# ---- Polymarket: size-weighted last trades before the snap ------------------------
NFL_TEAM_NAMES = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills",
    "CAR": "Panthers", "CHI": "Bears", "CIN": "Bengals", "CLE": "Browns",
    "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers",
    "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs",
    "LV": "Raiders", "LAC": "Chargers", "LA": "Rams", "MIA": "Dolphins",
    "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants",
    "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SF": "49ers",
    "SEA": "Seahawks", "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders",
}
MASCOT_TO_ABBR = {v.lower(): k for k, v in NFL_TEAM_NAMES.items()}
NOT_MONEYLINE = ("spread", "o/u", "over", "under", "total", "1h", "2h", "half",
                 "quarter", "points", "yards", "touchdown", "mvp", "super bowl", "division", "conference")


def _as_list(v):
    return json.loads(v) if isinstance(v, str) else (v or [])


def _poly_add_event(ev, lookup):
    # Add an event's moneyline market to lookup[(date, team)]
    for m in ev.get("markets", []):
        smt, q = (m.get("sportsMarketType") or "").lower(), (m.get("question") or "").lower()
        if (smt and smt != "moneyline") or (not smt and any(w in q for w in NOT_MONEYLINE)):
            continue
        outcomes, tokens = _as_list(m.get("outcomes")), _as_list(m.get("clobTokenIds"))
        if len(outcomes) != 2 or len(tokens) != 2:
            continue
        abbrs = [MASCOT_TO_ABBR.get(str(o).strip().lower()) for o in outcomes]
        start = m.get("gameStartTime") or ev.get("startTime") or ev.get("endDate")
        if None in abbrs or not start:
            continue
        try:
            s = str(start).replace("Z", "+00:00").replace(" ", "T")
            if s.endswith("+00"):
                s += ":00"
            utc = dt.datetime.fromisoformat(s)
            if utc.tzinfo is None:
                utc = utc.replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
        d = utc.astimezone(ET).strftime("%Y-%m-%d")
        for abbr, tok in zip(abbrs, tokens):
            lookup[(d, abbr)] = {"token": str(tok), "condition": m.get("conditionId")}


def build_polymarket_lookup():
    lookup, offset = {}, 0
    while True:
        events = get_json("https://gamma-api.polymarket.com/events",
                          params={"tag_slug": "nfl", "closed": "true", "limit": 100, "offset": offset},
                          cache_name=f"poly_events_{offset}.json", tag="poly_events")
        if not events:
            break                      # a 422 here just means "past the last page"
        for ev in events:
            _poly_add_event(ev, lookup)
        offset += 100
    return lookup


def _poly_trades_until(condition_id, oldest_ts):
    # Walk /v2/trades (newest first) back until we pass oldest_ts
    path = os.path.join(CACHE, f"poly_trades_{condition_id}_{oldest_ts}.json")
    if os.path.exists(path):
        data = read_json(path)
        if data is not None:
            return data
    rows, cursor, complete = [], None, False
    for _ in range(200):                       # safety cap
        params = {"condition": condition_id, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        d = get_json("https://data-api.polymarket.com/v2/trades", params=params, tag="poly_trades")
        if d is None:
            break                              # request failed -> don't cache a partial walk
        batch = d.get("data") or []
        if not batch:
            complete = True
            break
        rows += [{"t": int(r["timestamp"]), "p": float(r["price"]), "tok": str(r["token_id"]),
                  "sz": float(r.get("size") or 0)} for r in batch]
        cursor = (d.get("pagination") or {}).get("next_cursor")
        if min(int(r["timestamp"]) for r in batch) < oldest_ts or not cursor:
            complete = True
            break
    if complete:
        write_json(path, rows)
    return rows


def polymarket_wp(row, lookup):
    info, ts = lookup.get((row["gameday"], row["target_team"])), row["play_unix_ts"]
    if not info:
        bump("poly no_market_for_game")
        return None
    if not ts or not info.get("condition"):
        bump("poly no_timestamp_or_condition")
        return None
    trades = _poly_trades_until(info["condition"], ts - 600)
    window = sorted((r for r in trades if ts - 300 <= r["t"] <= ts), key=lambda r: r["t"])  # 5 min before
    if not window:
        bump("poly no_trades_in_window")
        return None
    px = [(r["p"] if r["tok"] == info["token"] else 1 - r["p"], max(r["sz"], 1e-9)) for r in window[-10:]]
    bump("poly ok")
    return round(sum(p * w for p, w in px) / sum(w for _, w in px), 4)
