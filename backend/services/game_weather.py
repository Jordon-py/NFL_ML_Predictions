"""Outdoor stadium estimates for the kickoff hour, kept separate from model inputs."""
from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from unicodedata import normalize

FORECAST = "https://api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Venue centers, not home-team city centers. Roof describes construction, not its live position.
VENUES = {
    "State Farm Stadium": (33.528, -112.263, "retractable"),
    "Mercedes-Benz Stadium": (33.755, -84.401, "retractable"),
    "M&T Bank Stadium": (39.278, -76.623, "outdoor"),
    "Highmark Stadium": (42.773, -78.792, "outdoor"),
    "Bank of America Stadium": (35.226, -80.853, "outdoor"),
    "Soldier Field": (41.862, -87.617, "outdoor"),
    "Paycor Stadium": (39.095, -84.516, "outdoor"),
    "Huntington Bank Field": (41.506, -81.700, "outdoor"),
    "AT&T Stadium": (32.747, -97.094, "retractable"),
    "Empower Field at Mile High": (39.744, -105.020, "outdoor"),
    "Ford Field": (42.340, -83.046, "indoor"),
    "Lambeau Field": (44.501, -88.062, "outdoor"),
    "NRG Stadium": (29.685, -95.411, "retractable"),
    "Lucas Oil Stadium": (39.760, -86.164, "retractable"),
    "EverBank Stadium": (30.324, -81.638, "outdoor"),
    "Arrowhead Stadium": (39.049, -94.484, "outdoor"),
    "SoFi Stadium": (33.953, -118.340, "covered"),
    "Allegiant Stadium": (36.091, -115.183, "indoor"),
    "Hard Rock Stadium": (25.958, -80.239, "outdoor"),
    "U.S. Bank Stadium": (44.974, -93.258, "indoor"),
    "Gillette Stadium": (42.091, -71.264, "outdoor"),
    "Caesars Superdome": (29.951, -90.081, "indoor"),
    "MetLife Stadium": (40.814, -74.074, "outdoor"),
    "Lincoln Financial Field": (39.901, -75.168, "outdoor"),
    "Acrisure Stadium": (40.447, -80.016, "outdoor"),
    "Lumen Field": (47.595, -122.332, "outdoor"),
    "Levi's Stadium": (37.403, -121.970, "outdoor"),
    "Raymond James Stadium": (27.976, -82.503, "outdoor"),
    "Nissan Stadium": (36.166, -86.771, "outdoor"),
    "Northwest Stadium": (38.908, -76.865, "outdoor"),
    "Tottenham Hotspur Stadium": (51.604, -0.067, "outdoor"),
    "Wembley Stadium": (51.556, -0.280, "outdoor"),
    "FC Bayern Munich Stadium": (48.219, 11.625, "outdoor"),
    "Stade de France": (48.924, 2.360, "outdoor"),
    "Estadio Banorte": (19.303, -99.151, "outdoor"),
    "Santiago Bernabéu": (40.453, -3.688, "retractable"),
    "Melbourne Cricket Ground": (-37.820, 144.983, "outdoor"),
    "Maracanã Stadium": (-22.912, -43.230, "outdoor"),
    "Olympic Stadium Berlin": (52.515, 13.239, "outdoor"),
    "Corinthians Arena": (-23.546, -46.474, "outdoor"),
    "Croke Park": (53.361, -6.252, "outdoor"),
}


def _name(value):
    return re.sub("[^a-z0-9]", "", normalize("NFKD", value).lower())


_BY_NAME = {_name(k): v for k, v in VENUES.items()}
for alias, venue in {
    "GEHA Field at Arrowhead Stadium": "Arrowhead Stadium", "Reliant Stadium": "NRG Stadium",
    "Highmark BlueCross BlueShield Stadium": "Highmark Stadium", "New Highmark Stadium": "Highmark Stadium",
    "Estadio Santiago Bernabéu": "Santiago Bernabéu", "Bernabéu": "Santiago Bernabéu",
    "Olympiastadion Berlin": "Olympic Stadium Berlin", "Allianz Arena": "FC Bayern Munich Stadium",
    "Neo Química Arena": "Corinthians Arena", "Estadio Azteca": "Estadio Banorte",
    "FedExField": "Northwest Stadium", "FirstEnergy Stadium": "Huntington Bank Field",
    "Paul Brown Stadium": "Paycor Stadium", "Heinz Field": "Acrisure Stadium",
}.items():
    _BY_NAME[_name(alias)] = VENUES[venue]


def location(name, season):
    key = _name(name or "")
    if key == "highmarkstadium" and season < 2026:
        return 42.774, -78.787, "outdoor"
    return _BY_NAME.get(key)


def number(value, low, high):
    if type(value) in (int, float) and math.isfinite(value) and low <= value <= high:
        return round(value)
    return None


def kickoff_hour(game):
    return datetime.fromisoformat(game["kickoff"]).astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def _read_hour(block, game, coords, archived):
    # Check coordinates as well as order so a partial response can't shift weather between venues.
    if (abs(block["latitude"] - coords[0]) > .5 or abs(block["longitude"] - coords[1]) > .5
            or block.get("utc_offset_seconds") != 0):
        return None
    data = block["hourly"]
    idx = data["time"].index(int(kickoff_hour(game).timestamp()))

    def read(field, low, high):
        values = data.get(field) or []
        return number(values[idx], low, high) if idx < len(values) else None

    temp = read("temperature_2m", -110, 150)
    if temp is None:
        return None
    return {"source": "open-meteo", "temperature_f": temp, "code": read("weather_code", 0, 99),
            "wind_mph": read("wind_speed_10m", 0, 250), "daylight": read("is_day", 0, 1),
            "precipitation_pct": None if archived else read("precipitation_probability", 0, 100)}


async def weather_for(games, now, fetch):
    """One multi-location hourly query per slate. Preserve individual ESPN fallbacks."""
    rows, targets = [], []
    for game in games:
        row = {k: game[k] for k in ("season", "week", "away_team", "home_team", "kickoff", "venue", "roof")}
        row["weather"] = game.get("weather")
        rows.append(row)
        coords = location(game["venue"], game["season"])
        if not game["kickoff"] or game["state"] in {"postponed", "canceled"}:
            row.update(availability="tbd", weather=None)
        elif kickoff_hour(game).date() > now.date() + timedelta(days=15):
            row.update(availability="later", weather=None)
        elif coords:
            targets.append((row, coords))
    if not targets:
        return rows
    days = [kickoff_hour(r).date() for r, _ in targets]
    # Refuse an unexpected provider span instead of fetching an entire season.
    if (max(days) - min(days)).days > 14:
        return rows
    archived = max(days) < now.date() - timedelta(days=10)
    fields = "temperature_2m,wind_speed_10m,weather_code,is_day"
    params = {"latitude": ",".join(str(c[0]) for _, c in targets),
              "longitude": ",".join(str(c[1]) for _, c in targets),
              "hourly": fields if archived else fields + ",precipitation_probability",
              "timeformat": "unixtime", "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
              "start_date": min(days).isoformat(), "end_date": max(days).isoformat()}
    data = await fetch(ARCHIVE if archived else FORECAST, params)
    blocks = data if isinstance(data, list) else [data]
    if len(blocks) != len(targets):
        raise ValueError("Missing weather locations")
    valid = 0
    for (row, coords), block in zip(targets, blocks):
        try:
            weather = _read_hour(block, row, coords, archived)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            continue
        if weather:
            row["weather"] = weather
            valid += 1
    if not valid:
        raise ValueError("No weather readings for the requested venues")
    return rows
