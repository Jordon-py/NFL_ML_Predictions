"""Verified email sign-in and authenticated, idempotent forecast snapshots."""
from datetime import datetime, timezone
from statistics import mean
import os
import time

import httpx
import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from backend.account_store import AccountStore
from backend.scripts.score_sync import build_score_game_id


class Address(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    email: str = Field(max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


class Verification(Address):
    code: str = Field(pattern=r"^[0-9]{6,10}$")


class DisplayName(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    name: str = Field(min_length=1, max_length=48)


class Game(BaseModel):
    model_config = ConfigDict(extra="forbid", str_to_upper=True)
    home_team: str = Field(pattern=r"^[a-zA-Z]{2,4}$")
    away_team: str = Field(pattern=r"^[a-zA-Z]{2,4}$")
    season: int = Field(ge=1990, le=2100)
    week: int = Field(ge=1, le=22)


class Receipt(BaseModel):
    ticket: str = Field(max_length=8000)


class EmailCodes:
    """Use Supabase Auth's code flow for both enrollment and returning users."""
    def exchange(self, email, code=None):
        url = os.getenv("SUPABASE_URL", "").rstrip("/")
        key = os.getenv("SUPABASE_PUBLISHABLE_KEY")
        if not url.startswith("https://") or not key:
            raise HTTPException(503, "Email sign-in is not configured.")
        body = {"email": email}
        body.update({"type": "email", "token": code} if code else {"create_user": True})
        try:
            path = "verify" if code else "otp"
            result = httpx.post(f"{url}/auth/v1/{path}", json=body,
                                headers={"apikey": key}, timeout=10)
            if result.status_code == 429:
                raise HTTPException(429, "Please wait before requesting another code.")
            if result.is_client_error:
                raise HTTPException(400, "Check the email and code or request a new code.")
            result.raise_for_status()
            if code:
                user = result.json()["user"]
                if not user.get("email_confirmed_at") or user["email"].lower() != email.lower():
                    raise HTTPException(401, "Verify your email to continue.")
                return user["id"], user["email"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise HTTPException(503, "Email verification unavailable. Try again later.") from None


def game_key(row):
    return build_score_game_id(row["season"], row["week"], row["home_team"], row["away_team"])


def summary(rows):
    finals = [r for r in rows if r.get("final_home_score") is not None
              and r.get("final_away_score") is not None]
    graded = [r for r in finals if r["kind"] == "pregame"]
    decisions = [r for r in graded if r["final_home_score"] != r["final_away_score"]]
    correct = sum((r["home_win_probability"] >= .5) ==
                  (r["final_home_score"] > r["final_away_score"]) for r in decisions)
    return {
        "total_predictions": len(rows), "pending": len(rows) - len(finals),
        "resolved_games": len(finals), "ties": len(graded) - len(decisions),
        "graded": len(decisions), "win_rate": correct / len(decisions) if decisions else None,
        "avg_abs_spread_error": mean(abs(r["home_score"] - r["away_score"] -
                                          r["final_home_score"] + r["final_away_score"])
                                     for r in graded) if graded else None,
        "avg_confidence": mean(max(r["home_win_probability"], r["away_win_probability"])
                               for r in rows) if rows else None,
        "latest_prediction_at": rows[0]["ts"] if rows else None,
    }


class Runtime:
    def scores(self):
        from backend.services import api_runtime as svc
        from backend.sqlite_store import get_game_scores
        svc.state.refresh_dataset_if_changed()
        svc.state.sync_game_scores()
        return {game_key(r): r for r in get_game_scores() if str(r.get("status")).lower() in {"final", "completed", "status_final"}}

    async def forecast(self, game, request):
        from backend.services import api_runtime as svc
        result = await svc._predict_without_persist(svc.PredictRequest(**game.model_dump()), request)
        slate = svc.get_schedule_slice(game.season, game.week)
        kickoff = next((g["kickoff"] for g in slate if game_key(g) == game_key(result)), None)
        return result, kickoff, svc.state.models_metadata.get("bundle_version") or "unknown"


def private(response: Response):
    response.headers["Cache-Control"] = "private, no-store"


def account_router(store=None, codes=None, runtime=None, secret=None):
    store = store or AccountStore()
    codes = codes or EmailCodes()
    runtime = runtime or Runtime()
    router = APIRouter(dependencies=[Depends(private)])
    bearer = HTTPBearer(auto_error=False)

    def signing_key():
        key = secret or os.getenv("FORECAST_SIGNING_KEY", "")
        if len(key) < 32:
            raise HTTPException(503, "Forecast saving is not configured.")
        return key

    def identity(auth: HTTPAuthorizationCredentials = Depends(bearer)):
        if not auth:
            raise HTTPException(401, "Sign in to continue.")
        return store.session(auth.credentials)

    @router.post("/auth/code")
    def request_code(data: Address):
        codes.exchange(data.email)
        return {"sent": True}

    @router.post("/auth/verify")
    def verify(data: Verification):
        return store.login(*codes.exchange(data.email, data.code))

    @router.get("/me")
    def me(user=Depends(identity)):
        return user

    @router.patch("/me")
    def rename(data: DisplayName, user=Depends(identity)):
        store.rename(user["id"], data.name)
        return {**user, "name": data.name}

    @router.post("/auth/logout")
    def logout(auth: HTTPAuthorizationCredentials = Depends(bearer)):
        if auth:
            store.logout(auth.credentials)
        return {"signed_out": True}

    @router.post("/me/forecast")
    async def forecast(game: Game, request: Request, user=Depends(identity)):
        key = signing_key()
        result, kickoff, version = await runtime.forecast(game, request)
        now = datetime.now(timezone.utc)
        try:
            ahead = datetime.fromisoformat(kickoff) > now
        except (TypeError, ValueError):
            ahead = False  # No verified kickoff, no credit.
        fields = ("home_team", "away_team", "home_score", "away_score", "home_win_probability",
                  "away_win_probability", "season", "week", "point_diff", "prediction_source",
                  "win_classifier_used")
        row = {k: result[k] for k in fields}
        row.update(game_id=game_key(result), ts=now.isoformat(), model_version=version,
                   kind="pregame" if ahead and game_key(result) not in runtime.scores() else "replay")
        # Only the small, server-issued snapshot can be retried. Never trust client scores.
        ticket = jwt.encode({"sub": user["id"], "exp": int(time.time()) + 1800,
                             "revision": user["revision"], "row": row}, key, algorithm="HS256")
        return {**result, **row, "ticket": ticket}

    @router.post("/me/save")
    def save(data: Receipt, user=Depends(identity)):
        try:
            claims = jwt.decode(data.ticket, signing_key(), algorithms=["HS256"],
                                options={"require": ["exp", "sub"]})
        except jwt.InvalidTokenError:
            raise HTTPException(400, "Save expired. Generate a new forecast.") from None
        if claims["sub"] != user["id"]:
            raise HTTPException(403, "Invalid save receipt.")
        return store.save(user["id"], claims["revision"], claims["row"])

    def history(user=Depends(identity)):
        rows = store.rows(user["id"])
        scores = runtime.scores() if rows else {}
        for row in rows:
            score = scores.get(row["game_id"])
            if score:
                row.update(final_home_score=score["home_score"], final_away_score=score["away_score"])
        return rows

    router.add_api_route("/history", history, methods=["GET"])

    @router.get("/history/summary")
    def metrics(rows=Depends(history)):
        return summary(rows)

    @router.get("/me/history")
    def page(offset: int = 0, limit: int = 100, rows=Depends(history)):
        if offset < 0 or not 1 <= limit <= 250:
            raise HTTPException(400, "Invalid history page.")
        return {"entries": rows[offset:offset + limit], "summary": summary(rows)}

    @router.delete("/history")
    def clear(user=Depends(identity)):
        store.clear(user["id"])
        return {"status": "cleared"}

    return router
