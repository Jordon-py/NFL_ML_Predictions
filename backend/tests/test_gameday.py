"""Offline coverage of the public display feeds, including wrong/missing provider data."""
import asyncio
from datetime import datetime, timedelta, timezone

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.routes import gameday as day
from backend.services import game_weather as wx, api_runtime

api = TestClient(main.app)
NOW = datetime(2026, 12, 23, 18, tzinfo=timezone.utc)
START = NOW + timedelta(days=2, minutes=25)


def fixture(name="IN_PROGRESS", stage="in", period=3, away="0", home="17", done=False):
    status = {"type": {"name": "STATUS_" + name, "state": stage, "completed": done},
              "displayClock": "4:28", "period": period}
    return {"season": {"year": 2026, "type": 2}, "week": {"number": 16}, "date": START.isoformat(),
            "weather": {"temperature": 41, "displayValue": "Cloudy"}, "competitions": [{
                "venue": {"fullName": "Lincoln Financial Field"}, "status": status,
                "competitors": [{"team": {"abbreviation": "WSH"}, "score": away, "homeAway": "away"},
                                {"team": {"abbreviation": "PHI"}, "score": home, "homeAway": "home"}]}]}


def parse(e):
    return day.parse_board({"events": [e]}, 2026, 16, 2, 16)[0]


@pytest.fixture(autouse=True)
def clear_cache():
    day._slot.cache_clear()
    yield
    day._slot.cache_clear()


@pytest.mark.parametrize("name,stage,period,done,state,scored", [
    ("SCHEDULED", "pre", 0, False, "scheduled", False),
    ("IN_PROGRESS", "in", 1, False, "live", True),
    ("HALFTIME", "in", 2, False, "halftime", True),
    ("DELAYED", "pre", 0, False, "delayed", False),
    ("SUSPENDED", "in", 3, False, "suspended", True),
    ("CANCELED", "post", 0, True, "canceled", False),
    ("POSTPONED", "pre", 0, False, "postponed", False),
    ("FINAL", "post", 5, True, "final", True),
])
def test_status_home_away_and_zero(name, stage, period, done, state, scored):
    event = fixture(name, stage, period, done=done)
    event["competitions"][0]["competitors"].reverse()
    game = parse(event)
    assert game["away_team"] == "WAS" and game["home_team"] == "PHI"
    assert game["state"] == state
    assert [game["away_score"], game["home_score"]] == ([0, 17] if scored else [None, None])
    assert game["clock"] == ("4:28" if state == "live" else None)
    assert game["weather"] is None or state == "scheduled"


def test_never_grade_missing_or_unconfirmed_results():
    tied = parse(fixture(away="0", home="0"))
    assert tied["home_score"] == tied["away_score"] == 0
    pre = parse(fixture("SCHEDULED", "pre", period=0, away="0", home="0"))
    assert pre["home_score"] is None and pre["away_score"] is None
    for value in ("", None, "-7", "23.5", True, "nan"):
        g = parse(fixture(away=value))
        assert g["home_score"] is None and g["away_score"] is None
    event = fixture("FINAL", "post", 4, done=False)
    with pytest.raises(ValueError):
        parse(event)
    for bad in ({"week": {"number": 17}}, {"season": {"type": 2, "year": 2025}}, {"competitions": []}):
        with pytest.raises(ValueError):
            parse({**fixture(), **bad})


def test_real_api_shares_cache_and_keeps_stale_scores_labeled(monkeypatch):
    calls = []

    async def fetch(url, params):
        calls.append((url, params))
        if len(calls) > 1:
            raise httpx.ConnectError("provider error")
        return {"events": [fixture()]}

    monkeypatch.setattr(day, "_fetch", fetch)
    path = "/schedule/scoreboard?season=2026&week=16"
    result = api.get(path)
    assert result.status_code == 200 and result.headers["cache-control"] == "no-store"
    assert result.json()["games"][0]["home_score"] == 17
    assert api.get(path).json() == result.json() and len(calls) == 1
    day._slot("scoreboard", 2026, 16).until = 0
    assert api.get(path).json() == {**result.json(), "stale": True}
    assert len(calls) == 2
    assert api.get("/schedule/scoreboard?season=2026&week=17").status_code == 503
    assert api.get("/schedule/weather?season=2026&week=0").status_code == 422
    assert api.get("/schedule/scoreboard?season=2026&week=23").status_code == 422


def block(lat, lon, temp, when=START):
    return {"latitude": lat, "longitude": lon, "utc_offset_seconds": 0, "hourly": {
        "time": [int(when.replace(minute=0).timestamp())], "temperature_2m": [temp],
        "wind_speed_10m": [0], "weather_code": [73], "is_day": [1], "precipitation_probability": [0]}}


def test_batch_weather_honors_kickoff_utc_neutral_site_and_nulls():
    first = parse(fixture("SCHEDULED", "pre", 0))
    second = {**first, "venue": "Wembley Stadium", "home_team": "JAX"}
    tbd = {**first, "kickoff": None}
    far = {**first, "kickoff": (NOW + timedelta(days=17)).isoformat()}
    calls = []

    async def fetch(url, params):
        calls.append((url, params))
        return [block(39.901, -75.168, 0), block(51.556, -.280, 45)]

    rows = asyncio.run(wx.weather_for([first, second, tbd, far], NOW, fetch))
    assert len(calls) == 1 and calls[0][0] == wx.FORECAST
    params = calls[0][1]
    assert params["timeformat"] == "unixtime" and params["longitude"] == "-75.168,-0.28"
    assert rows[0]["weather"]["temperature_f"] == rows[0]["weather"]["wind_mph"] == 0
    assert rows[0]["weather"]["precipitation_pct"] == 0
    assert rows[1]["weather"]["temperature_f"] == 45
    assert rows[2]["availability"] == "tbd" and rows[3]["availability"] == "later"
    assert rows[2]["weather"] is None and rows[3]["weather"] is None
    assert all("home_score" not in row for row in rows)


def test_archive_never_uses_today_or_a_different_location():
    game = parse(fixture("FINAL", "post", 4, done=True))

    async def fetch(url, params):
        assert url == wx.ARCHIVE and "precipitation_probability" not in params["hourly"]
        return block(39.9, -75.17, 38)

    later = NOW + timedelta(days=50)
    result = asyncio.run(wx.weather_for([game], later, fetch))[0]["weather"]
    assert result["temperature_f"] == 38 and result["precipitation_pct"] is None
    for response in (block(11, 11, 5), block(39.9, -75.17, 65, NOW), block(39.9, -75.17, None)):
        async def wrong(url, params):
            return response
        with pytest.raises(ValueError):
            asyncio.run(wx.weather_for([game], later, wrong))


def test_shared_request_and_failed_weather_are_isolated(monkeypatch):
    calls = []

    async def fetch(url, params):
        calls.append(url)
        await asyncio.sleep(.005)
        if url == day.ESPN_SCOREBOARD_URL:
            e = fixture("SCHEDULED", "pre", 0)
            e["date"] = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
            return {"events": [e]}
        raise httpx.ReadTimeout("offline")

    async def run():
        return await asyncio.gather(day._cached("scoreboard", 2026, 16), day._cached("weather", 2026, 16),
                                    day._cached("scoreboard", 2026, 16), return_exceptions=True)

    monkeypatch.setattr(day, "_fetch", fetch)
    first, unavailable, last = asyncio.run(run())
    assert first == last and first["games"][0]["weather"]["source"] == "espn"
    assert unavailable.status_code == 503 and calls == [day.ESPN_SCOREBOARD_URL, wx.FORECAST]


def test_postseason_mapping_and_time_valid(monkeypatch):
    async def fetch(url, params):
        assert params == {"dates": 2025, "seasontype": 3, "week": 5}
        event = fixture()
        event.update(season={"year": 2025, "type": 3}, week={"number": 5})
        event["competitions"][0]["timeValid"] = False
        return {"events": [event]}

    monkeypatch.setattr(day, "_fetch", fetch)
    game = asyncio.run(day._scores(2025, 22))[0]
    assert game["kickoff"] is None and game["week"] == 22


def test_all_packaged_2026_nfl_venues_and_roof_types():
    games = [g for w in range(1, 19) for g in day._packaged(2026, w)]
    assert len(games) == 272 and all(g["roof"] for g in games)
    assert wx.location("Ford Field", 2026)[2] == "indoor"
    assert wx.location("AT&T Stadium", 2026)[2] == "retractable"
    assert wx.location("SoFi Stadium", 2026)[2] == "covered"
    assert wx.location("venue TBD", 2026) is None


def test_dashboard_keeps_monday_night_but_model_still_asks_for_next_week(monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    frame = pd.DataFrame([{"season": 2026, "week": 16, "dt": now - pd.Timedelta(hours=2)},
                          {"season": 2026, "week": 17, "dt": now + pd.Timedelta(days=3)}])
    monkeypatch.setattr(main, "_load_schedule_dataframe", lambda **kw: frame)
    monkeypatch.setattr(main.state, "sync_game_scores", lambda **kw: None)
    monkeypatch.setattr(main, "_serialize_schedule_rows", lambda df,season,week: [week])
    assert main.get_schedule(include_started=True) == [16]
    assert main.get_schedule() == [17]
    assert api_runtime._select_schedule_slice(frame, include_started=True)[2] == 16
    assert api_runtime._select_schedule_slice(frame)[2] == 17
