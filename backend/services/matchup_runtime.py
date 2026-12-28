"""Keep one read-only pregame snapshot per worker. Fall back to the base bundle on failure."""
from __future__ import annotations

import asyncio
import logging
import os
from threading import Lock
from time import monotonic

import httpx
import pandas as pd

from backend.services import combined_matchup, contextual_matchup, forward_matchup, profile_scores, verified_matchup
from backend.services.matchup_scores import (
    KEY, LEAD, PREVIOUS, THROUGH, VERSION, base_share, parameters, project, replay,
)

_lock = Lock()
_rows = {}
_refresh_at = 0.
_expires_at = 0.


def enabled():
    return os.getenv("NFL_MATCHUP_SCORES", "1").lower() not in {"0", "off", "false"}


def build_rows(games, now, through):
    """Only exact scheduled matchups following training are eligible."""
    data = games.loc[games.season >= 2006]
    history = data.loc[data.season.eq(through) & data.home_score.notna() & data.away_score.notna()]
    if len(history) < 250 or data.duplicated(KEY).any():
        raise ValueError("Missing team history or ambiguous schedule")
    frame = replay(data, now, through + 1, include_noise=True)
    if frame.empty:
        raise ValueError("No post-training matchups")
    rows = frame.loc[frame.complete_history].set_index(KEY, verify_integrity=True).to_dict("index")
    return forward_matchup.attach_context(rows, data, now)


def scorer_status():
    mode = os.getenv("NFL_MATCHUP_SCORES", "1").lower()
    if not enabled():
        return {"configured": "base", "forward_enabled": False}
    if mode in {"v1", "v2"}:
        return {"configured": PREVIOUS if mode == "v1" else VERSION, "forward_enabled": False}
    if mode not in {"v3", "v4", "v5"}:
        try:
            bundle = combined_matchup.parameters()
            core, correction = bundle["core"], bundle["correction"]
            return dict(configured=bundle["version"], forward_enabled=True, sha256=combined_matchup.EXPECTED,
                        training_season=core["season"], through_week=core["through_week"],
                        season_finals=core["season_finals"], fit_games=core["fit_games"],
                        retrieval_games=core["context"]["games"], calibration_games=core["context"]["calibrated"],
                        last_training_kickoff=core["last_training_kickoff"], training_cutoff=bundle["forecast_cutoff"],
                        latest_game=bundle["latest_game"], w1_games=correction["fit_games"],
                        w2_games=correction["report_games"])
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            logging.warning("[Matchup] Combined bundle unavailable", exc_info=True)
    if mode not in {"v3", "v4"}:
        try:
            model = verified_matchup.parameters()
            return dict(configured=model["version"], forward_enabled=True, sha256=verified_matchup.EXPECTED,
                        training_season=model["season"], through_week=model["through_week"],
                        season_finals=model["season_finals"], fit_games=model["fit_games"],
                        retrieval_games=model["context"]["games"], calibration_games=model["context"]["calibrated"],
                        last_training_kickoff=model["last_training_kickoff"], training_cutoff=model["forecast_cutoff"])
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
            logging.warning("[Matchup] Verified bundle unavailable", exc_info=True)
    try:
        model = forward_matchup.parameters()
        status = {"configured": model["version"], "forward_enabled": True,
                "training_season": model["season"], "through_week": model["through_week"],
                "fit_games": model["fit_games"], "sha256": forward_matchup.EXPECTED}
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        return {"configured": VERSION, "forward_enabled": False, "forward_error": "artifact unavailable"}

    if mode == "v3":
        return status
    try:
        correction = contextual_matchup.parameters()
        return dict(status, configured=correction["version"], sha256=contextual_matchup.EXPECTED,
                    parent_sha256=forward_matchup.EXPECTED, retrieval_games=correction["games"],
                    calibration_games=correction["calibrated"])
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
        return dict(status, contextual_error="artifact unavailable")


def current_rows():
    global _rows, _refresh_at, _expires_at
    with _lock:
        if monotonic() >= _refresh_at:
            try:
                games = profile_scores._games_snapshot()
                updated = build_rows(games, pd.Timestamp.now(tz="UTC"), THROUGH)
            except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, ArithmeticError):
                # A feed outage must not trigger a download for each game on the slate.
                _refresh_at = monotonic() + 60
                logging.warning("[Matchup] Snapshot unavailable, retry in 60 seconds", exc_info=True)
            else:
                _rows = updated
                _refresh_at = monotonic() + 900
                _expires_at = monotonic() + 6 * 3600
        return _rows if monotonic() < _expires_at else {}


def timely_inputs(row, now):
    """Recheck cached inputs on every request without mutating the shared snapshot."""
    kickoff = row.get("kickoff_utc")
    if kickoff is None or now <= kickoff - LEAD:
        return row
    late = dict(row, total_line=None, margin_line=None)
    if kickoff <= now:
        late.pop("forward", None)
    elif "forward" in late:
        late["forward"] = dict(qb_total=0., qb_margin=0., qb_pair_known=False, timely=False)
    return late


def cache_valid(cached):
    info = ((cached.get("explanation_fields") or {}).get("matchup") or {})
    expiry = info.get("valid_until")
    return not expiry or pd.Timestamp.now(tz="UTC") < pd.Timestamp(expiry)


async def adjust(season, week, home, away, base_home, base_away):
    if season <= THROUGH or not enabled():
        return None
    try:
        # Keep the event loop free during cold starts. The worker may finish after timeout.
        # Leave headroom for model execution and transit under the 12s web client deadline.
        deadline = monotonic() + 10.
        rows = await asyncio.wait_for(asyncio.to_thread(current_rows), timeout=6.)
        row = rows.get((season, week, home, away))
        if row is None:
            return None
        mode = os.getenv("NFL_MATCHUP_SCORES", "1").lower()
        now = pd.Timestamp.now(tz="UTC")
        row = timely_inputs(row, now)
        if (mode not in {"v1", "v2"} and row["prior_available"] and "forward" in row
                and (season, week) > forward_matchup.THROUGH):
            if mode not in {"v3", "v4"} and "kickoff_utc" in row:
                if mode != "v5":
                    try:
                        bundle = combined_matchup.parameters()
                        if verified_matchup.eligible(row, bundle):
                            reports, expires = await combined_matchup.context(
                                season, row["kickoff_utc"], now, budget=deadline-monotonic())
                            now = pd.Timestamp.now(tz="UTC")
                            row = timely_inputs(row, now)
                            game = dict(row, season=season, week=week, home_team=home, away_team=away)
                            return combined_matchup.project(game, base_home, base_away, bundle, reports, expires, now)
                    except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
                        logging.warning("[Matchup] Combined estimate unavailable. Trying v5.", exc_info=True)
                try:
                    model = verified_matchup.parameters()
                    if verified_matchup.eligible(row, model):
                        return verified_matchup.project(row, base_home, base_away, model=model)
                except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
                    logging.warning("[Matchup] Verified estimate unavailable. Trying v4.", exc_info=True)
            if mode != "v3" and (season, week) >= contextual_matchup.FIRST_GAME:
                try:
                    return contextual_matchup.project(row, base_home, base_away)
                except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
                    logging.warning("[Matchup] Contextual estimate unavailable. Using v3.", exc_info=True)
            try:
                return forward_matchup.project(row, base_home, base_away)
            except (OSError, ValueError, TypeError, KeyError, ArithmeticError):
                logging.warning("[Matchup] Forward estimate unavailable. Using v2.", exc_info=True)
        rollback = mode == "v1"
        version = PREVIOUS if rollback or not row["prior_available"] else VERSION
        bundle = parameters(version)
        h, a, probability, used = project(
            row, base_home, base_away, bundle, allow_lines=(
                "kickoff_utc" in row and now <= row["kickoff_utc"] - LEAD))
        details = {
            "version": version, "trained_through": bundle["through"], "team_form_cutoff": row["cutoff"].isoformat(),
            "home_prior_games": row["home_games"], "away_prior_games": row["away_games"],
            "base_share": round(base_share(row, bundle), 8), "reference": "nflverse",
            "prior_depth": row["prior_depth"],
            "total_line_share": round(used["total"], 6),
            "spread_line_share": round(used["margin"], 6),
        }
        if "kickoff_utc" in row:
            details["valid_until"] = (row["kickoff_utc"] - LEAD).isoformat()
        return h, a, probability, details
    except (TimeoutError, ValueError, KeyError, TypeError, ArithmeticError, OSError):
        logging.warning("[Matchup] Using original model for %s @ %s", away, home, exc_info=True)
        return None
