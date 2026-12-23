"""Read-only game-day display feeds. Never write to forecasts, history, or grading."""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import monotonic

import httpx
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from backend.services.game_weather import location, number, weather_for
from backend.services.schedule_ingestion import ESPN_SCOREBOARD_URL, normalize_team_code, parse_espn_datetime

router = APIRouter(prefix="/schedule")
log = logging.getLogger(__name__)
INTERRUPTED = {"DELAYED": "delayed", "SUSPENDED": "suspended", "POSTPONED": "postponed",
               "CANCELED": "canceled", "CANCELLED": "canceled"}
FAILURES = (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError, AttributeError, IndexError)
LIMIT = asyncio.Semaphore(6)


async def _fetch(url, params):
    async with asyncio.timeout(6), LIMIT:
        async with httpx.AsyncClient(timeout=5, headers={"Accept": "application/json"}) as client:
            async with client.stream("GET", url, params=params) as response:
                response.raise_for_status()
                data = bytearray()
                async for part in response.aiter_bytes():
                    if len(data) + len(part) > 2_000_000:
                        raise ValueError("Unexpected provider payload size")
                    data.extend(part)
    return json.loads(data)


def _score(value):
    # Pregame zeros and missing scores must never be interpreted as a live tie.
    return int(value) if re.fullmatch(r"[0-9]{1,3}", str(value)) else None


def _event(event, season, week, phase, round_no):
    if (int(event["season"]["year"]) != season or int(event["season"]["type"]) != phase
            or int(event["week"]["number"]) != round_no):
        return None
    comp = event["competitions"][0]
    sides = {c.get("homeAway"): c for c in comp["competitors"]}
    away, home = sides["away"], sides["home"]
    codes = [normalize_team_code(side["team"]["abbreviation"]) for side in (away, home)]
    if not all(codes) or codes[0] == codes[1] or any(c in {"NFC", "AFC"} for c in codes):
        return None
    status = comp.get("status") or event["status"]
    info = status["type"]
    name = str(info.get("name") or "").upper().removeprefix("STATUS_")
    period = number(status.get("period"), 0, 20)
    if name in INTERRUPTED:
        state = INTERRUPTED[name]
    elif info.get("completed") is True and info.get("state") == "post":
        state = "final"
    elif info.get("state") == "in":
        state = "halftime" if name in {"HALF_TIME", "HALFTIME"} else "live"
    elif info.get("state") == "pre":
        state = "scheduled"
    else:
        return None
    venue = (comp.get("venue") or {}).get("fullName") or ""
    coords = location(venue, season)
    start = parse_espn_datetime(event.get("date")) if comp.get("timeValid") is not False else None
    clock = str(status.get("displayClock") or "")
    result = dict(season=season, week=week, away_team=codes[0], home_team=codes[1],
                  kickoff=start.isoformat() if start else None, venue=venue[:100],
                  roof=coords[2] if coords else None, state=state, period=period,
                  clock=clock if state == "live" and re.fullmatch(r"\d{1,2}:[0-5]\d", clock) else None,
                  away_score=None, home_score=None, weather=None)
    if state in {"live", "halftime", "final"} or (state in {"delayed", "suspended"} and period):
        points = [_score(side.get("score")) for side in (away, home)]
        if None not in points:
            result.update(away_score=points[0], home_score=points[1])
    weather = event.get("weather")
    if isinstance(weather, dict) and start and state == "scheduled":
        temp = number(weather.get("temperature"), -110, 150)
        if temp is not None:
            result["weather"] = {"temperature_f": temp, "source": "espn",
                                 "summary": str(weather.get("displayValue") or "")[:40]}
    return result


def parse_board(payload, season, week, phase, round_no):
    rows = {}
    for event in payload["events"]:
        try:
            game = _event(event, season, week, phase, round_no)
        except (KeyError, ValueError, TypeError, AttributeError, IndexError):
            continue
        if game:
            rows[game["away_team"], game["home_team"]] = game
    if not rows:
        raise ValueError("No events for this slate")
    return list(rows.values())


async def _scores(season, week):
    last = 18 if season >= 2021 else 17
    phase = 2 if week <= last else 3
    round_no = week if phase == 2 else week - last
    # ESPN uses postseason week 4 for the Pro Bowl, week 5 for the Super Bowl.
    if phase == 3 and round_no == 4:
        round_no = 5
    params = {"dates": season, "seasontype": phase, "week": round_no}
    return parse_board(await _fetch(ESPN_SCOREBOARD_URL, params), season, week, phase, round_no)


def _packaged(season, week):
    """Venue fallback only. Never treat archived fixture scores as live scores."""
    path = Path(__file__).resolve().parents[1] / "data" / f"Nfl_schedule_{season}.csv"
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            if int(raw["week"]) != week:
                continue
            venue = raw["venue"]
            place = location(venue, season)
            start = raw["kickoff"] if "TBD" not in raw["status_detail"].upper() else None
            rows.append(dict(season=season, week=week, home_team=normalize_team_code(raw["home_team"]),
                             away_team=normalize_team_code(raw["away_team"]), venue=venue,
                             roof=place[2] if place else None, kickoff=start, state="scheduled"))
    return rows


def _ttl(feed, games, now):
    if feed == "weather":
        return 1800
    if all(g["state"] in ("final", "canceled") and
           (g["state"] == "canceled" or g["home_score"] is not None) for g in games):
        return 3600
    if any(g["state"] in {"live", "halftime", "delayed", "suspended"} for g in games):
        return 15
    starts = [(datetime.fromisoformat(g["kickoff"]) - now).total_seconds()
              for g in games if g["state"] == "scheduled" and g.get("kickoff")]
    return max(15, min(300, min(starts, default=60)))


class _Slot:
    """One refresh at a time per worker, including simultaneous scoreboard/weather reads."""
    def __init__(self):
        self.lock = asyncio.Lock()
        self.snapshot = None
        self.until = 0
        self.failed = False


@lru_cache(maxsize=96)
def _slot(feed, season, week):
    return _Slot()


async def _cached(feed, season, week):
    slot = _slot(feed, season, week)
    async with slot.lock:
        if slot.until <= monotonic():
            now = datetime.now(timezone.utc)
            try:
                if feed == "scoreboard":
                    games = await _scores(season, week)
                else:
                    try:
                        board = await _cached("scoreboard", season, week)
                        fixtures = board["games"]
                    except HTTPException:
                        fixtures = _packaged(season, week)
                    if not fixtures:
                        raise ValueError("No fixture locations")
                    games = await weather_for(fixtures, now, _fetch)
                ttl = _ttl(feed, games, now)
                slot.snapshot = dict(season=season, week=week, games=games,
                                     updated_at=datetime.now(timezone.utc).isoformat())
                slot.failed = False
                slot.until = monotonic() + ttl
            except FAILURES as error:
                log.warning("Game display feed %s unavailable (%s)", feed, type(error).__name__)
                slot.failed = True
                slot.until = monotonic() + (90 if feed == "weather" else 15)
        if slot.snapshot is None:
            raise HTTPException(503, "Game updates are temporarily unavailable.")
        return {**slot.snapshot, "stale": slot.failed}


async def _response(feed, season, week):
    snapshot = await _cached(feed, season, week)
    return JSONResponse(snapshot, headers={"Cache-Control": "no-store"})


@router.get("/scoreboard")
async def scoreboard(season: int = Query(ge=1999, le=2100), week: int = Query(ge=1, le=22)):
    return await _response("scoreboard", season, week)


@router.get("/weather")
async def conditions(season: int = Query(ge=1999, le=2100), week: int = Query(ge=1, le=22)):
    return await _response("weather", season, week)
