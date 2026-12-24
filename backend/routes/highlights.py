"""Official NFL YouTube metadata only; no media proxy or prediction writes."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

import httpx
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/schedule")
log = logging.getLogger(__name__)
CHANNEL = "UCDVYQ4Zhbm3S2dlz7P1GBDg"
UPLOADS = "UUDVYQ4Zhbm3S2dlz7P1GBDg"
BASE = "https://www.googleapis.com/youtube/v3/"
TEAMS = dict(zip(
    "ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split(),
    "Cardinals Falcons Ravens Bills Panthers Bears Bengals Browns Cowboys Broncos Lions Packers Texans Colts Jaguars Chiefs Chargers Rams Raiders Dolphins Vikings Patriots Saints Giants Jets Eagles Steelers Seahawks 49ers Buccaneers Titans Commanders".split(),
))
ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
LOCK = asyncio.Lock()
CATALOG = {"videos": [], "until": 0.0, "loaded": 0.0, "ok": False}
SEED = Path(__file__).resolve().parents[1] / "data" / "nfl_highlights_seed.json"


def matching(title, away, home, season, week):
    if not isinstance(title, str):
        return False
    title = title.lower()
    # Require official recap format, both mascots, and exact season/week boundaries.
    game = re.search(r"\bgame highlights\s*\|\s*(\d{4}) nfl season week (\d{1,2})\b", title)
    if not game or (int(game[1]), int(game[2])) != (season, week):
        return False
    teams = title[:game.start()]
    sides = re.split(r"\s+vs\.?\s+", teams)
    return len(sides) == 2 and (
        all(re.search(rf"\b{re.escape(TEAMS[code].lower())}\b", side) for code, side in zip((away, home), sides))
        or all(re.search(rf"\b{re.escape(TEAMS[code].lower())}\b", side) for code, side in zip((home, away), sides))
    )


def valid_video(row):
    return (isinstance(row, dict) and row.get("channel_id") == CHANNEL
            and isinstance(row.get("video_id"), str) and ID.fullmatch(row["video_id"])
            and isinstance(row.get("title"), str))


def seed_catalog():
    try:
        data = json.loads(SEED.read_text())
        observed = datetime.fromisoformat(data["observed_at"])
        # Cached YouTube metadata must not linger indefinitely.
        if datetime.now(timezone.utc) - timedelta(days=7) <= observed <= datetime.now(timezone.utc):
            return [x for x in data["videos"] if valid_video(x)]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return []


async def _youtube(client, resource, params, key):
    # Keep credentials out of URLs, exceptions, source, responses and browser.
    response = await client.get(BASE + resource, params=params, headers={"x-goog-api-key": key})
    response.raise_for_status()
    return response.json()


async def load_catalog(key):
    """Refresh a shared rolling upload catalog: at most 6 pages + 6 detail calls.
    Unlike per-matchup search.list, cost does not grow with users or fixture count.
    """
    videos = []
    async with asyncio.timeout(16), httpx.AsyncClient(timeout=5.0) as client:
        params = {"part": "snippet,contentDetails", "playlistId": UPLOADS, "maxResults": 50}
        for _ in range(6):
            page = await _youtube(client, "playlistItems", params, key)
            ids = [
                item.get("contentDetails", {}).get("videoId", "")
                for item in page.get("items", [])
                if "game highlights" in str(item.get("snippet", {}).get("title", "")).lower()
            ]
            ids = list(dict.fromkeys(video for video in ids if ID.fullmatch(video)))
            if ids:
                detail = await _youtube(client, "videos", {"part": "snippet,status", "id": ",".join(ids)}, key)
                for item in detail.get("items", []):
                    snippet, status = item.get("snippet", {}), item.get("status", {})
                    row = {"video_id": item.get("id"), "title": snippet.get("title"),
                           "channel_id": snippet.get("channelId"), "embeddable": status.get("embeddable") is True,
                           "published_at": snippet.get("publishedAt")}
                    if valid_video(row) and status.get("privacyStatus") == "public":
                        videos.append(row)
            token = page.get("nextPageToken")
            if not token:
                break
            params["pageToken"] = token
    # The provider should not return duplicate IDs, but avoid duplicate tiles.
    return list({v["video_id"]: v for v in videos}.values())


async def catalog():
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        values = seed_catalog()
        return values, "cached" if values else "link_only"
    async with LOCK:
        if monotonic() >= CATALOG["until"]:
            try:
                values = await load_catalog(key)
                CATALOG.update(videos=values, until=monotonic()+1800, loaded=monotonic(), ok=True)
            except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError):
                # Back off; never log a response URL or the key. Preserve existing metadata.
                log.warning("Official highlights provider unavailable")
                CATALOG.update(until=monotonic()+600, ok=False)
        if monotonic() - CATALOG["loaded"] > 7 * 86400:
            CATALOG["videos"] = []
        return CATALOG["videos"] or seed_catalog(), "ready" if CATALOG["ok"] else "cached"


@router.get("/highlights")
async def matchup_highlights(season: int = Query(ge=1999, le=2100),
                             week: int = Query(ge=1, le=22),
                             away_team: str = Query(min_length=2, max_length=3),
                             home_team: str = Query(min_length=2, max_length=3)):
    away, home = away_team.upper(), home_team.upper()
    if away not in TEAMS or home not in TEAMS or away == home:
        raise HTTPException(422, "Choose two different NFL teams")
    videos, status = await catalog()
    candidates = [v for v in videos if valid_video(v) and matching(v["title"], away, home, season, week)]
    # Prefer an embeddable official recap, then the latest publication; stable tie-break.
    candidates.sort(key=lambda v: (v.get("embeddable") is True, v.get("published_at") or "", v["video_id"]), reverse=True)
    result = [{"video_id": v["video_id"], "title": v["title"], "embeddable": v.get("embeddable") is True}
              for v in candidates[:1]]
    return {"season": season, "week": week, "away_team": away, "home_team": home,
            "status": status, "videos": result}
