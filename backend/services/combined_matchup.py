"""Serve the paired W1 and W2 fit. Only the optional W2 input needs a live feed."""

import asyncio
import hashlib
import json
import logging
import math
from functools import lru_cache
from http.client import HTTPException
from io import BytesIO
from threading import Lock
from urllib.request import Request, urlopen

import pandas as pd

from backend.services import availability
from backend.services import forward_matchup as fm
from backend.services import verified_matchup as vm
from backend.services.matchup_scores import LEAD

VERSION = "matchup-v6"
FILE = vm.FILE.with_name("matchup_scores_v6.json")
EXPECTED = "97414a9639a97c0bcadabbad33ac4b8453d4c9dc1a952492378772f4f7e92300"
URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{}.csv"
_lock = Lock()
_cache = {}


@lru_cache(maxsize=1)
def parameters():
    raw = FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Combined scorer checksum mismatch")
    model = json.loads(raw)
    core, weights = model["core"], model["correction"]
    fm.validate(core, identity=(vm.VERSION, (2026, 16), 4602))
    if (
        model["version"] != VERSION
        or weights["fit_games"] != 1900
        or weights["report_games"] != 1394
        or weights["cutoff"] != model["forecast_cutoff"]
        or not pd.Timestamp(core["last_training_kickoff"])
        < pd.Timestamp(core["forecast_cutoff"])
        <= pd.Timestamp(model["forecast_cutoff"])
        or not all(
            math.isfinite(weights[k])
            for k in ("rest", "late", "offense", "defense", "quarterback")
        )
    ):
        raise ValueError("Invalid combined scorer")
    return model


def download(year):
    # Keep signed redirect URLs out of HTTP client access logs.
    request = Request(URL.format(year), headers={"User-Agent": "NFL-Predict/6"})
    limit = 8 * 1024 * 1024
    with urlopen(request, timeout=5) as response:
        payload = response.read(limit + 1)
    received = pd.Timestamp.now(tz="UTC")
    if len(payload) > limit:
        raise ValueError("Oversized injury feed")
    raw = pd.read_csv(BytesIO(payload), low_memory=False)
    if raw.empty or not raw.season.eq(year).all():
        raise ValueError("Invalid injury season")
    return availability.index_reports(raw, received=received)


def snapshot(year):
    # One refresh per worker, including on feed failures. Never reuse stale reports.
    with _lock:
        cached = _cache.get(year)
        if cached and pd.Timestamp.now(tz="UTC") < cached[1]:
            return cached
        try:
            reports = download(year)
        except (
            HTTPException,
            OSError,
            ValueError,
            ArithmeticError,
            KeyError,
            TypeError,
            AttributeError,
        ):
            logging.getLogger(__name__).warning(
                "[Matchup] No current injury report. Using W1 only."
            )
            reports = {}
        expires = pd.Timestamp.now(tz="UTC") + pd.Timedelta(
            seconds=300 if reports else 60
        )
        _cache[year] = reports, expires
        return reports, expires


async def context(year, kickoff, now, *, budget):
    if not kickoff - pd.Timedelta(days=7) < now <= kickoff - LEAD:
        return {}, None
    if budget <= 0:
        return {}, now + pd.Timedelta(seconds=60)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(snapshot, year), timeout=min(budget, 7.5)
        )
    except TimeoutError:
        return {}, now + pd.Timedelta(seconds=60)


def project(row, base_home, base_away, model, reports, expires, now):
    core, weights = model["core"], model["correction"]
    baseline = vm.project(row, base_home, base_away, model=core)
    info = baseline[3]
    status = None
    # Injury receipt can be newer than the team-form snapshot. Keep the latter frozen.
    if expires is not None and now < expires and now <= row["kickoff_utc"] - LEAD:
        status = availability.availability(dict(row, cutoff=now), reports)
        info["valid_until"] = min(
            pd.Timestamp(info["valid_until"]), expires
        ).isoformat()
    slope = core["logit_slope"] if info["spread_line_share"] else core["team_slope"]
    paired = availability.compare(row, baseline, status, weights, slope)
    result, w1 = paired["combined"], paired["w1"]
    info.update(
        version=VERSION,
        artifact_sha256=EXPECTED,
        training_cutoff=model["forecast_cutoff"],
        total_interval_80=[result["lo"], result["hi"]],
        w1_total_adjustment=2 * (w1["h"] - baseline[0]),
        w2_applied=status is not None,
        w2_home_adjustment=result["h"] - w1["h"],
        w2_away_adjustment=result["a"] - w1["a"],
        report_received=status["home_asof"] if status else None,
    )
    return result["h"], result["a"], result["p"], info
