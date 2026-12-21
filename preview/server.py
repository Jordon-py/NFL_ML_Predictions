"""Loopback-only demo with sample fixtures. Production never imports this module."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import secrets

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from backend.account_store import AccountStore
from backend.accounts import account_router, game_key


class DemoInbox:
    def __init__(self):
        self.pending = set()

    def exchange(self, email, code=None):
        if email not in {"a@example.test", "b@example.test"}:
            raise HTTPException(400, "Use a@example.test or b@example.test for this preview.")
        if code is None:
            self.pending.add(email)
            return
        if code != "123456" or email not in self.pending:
            raise HTTPException(400, "Use preview code 123456.")
        self.pending.remove(email)
        return "fixture-" + email[0], email


class SampleGames:
    def __init__(self):
        self.finals = {}

    def scores(self):
        return self.finals

    def slate(self, season: int = 2026, week: int = 16):
        games = []
        for index, (away, home) in enumerate([("DEN","LV"), ("KC","BUF"), ("DAL","PHI"), ("SF","SEA")]):
            start = datetime.now(timezone.utc) + timedelta(days=1 if week >= 16 else -7, hours=index)
            row = dict(season=season, week=week, away_team=away, home_team=home, kickoff=start.isoformat())
            row["game_id"] = game_key(row)
            if week < 16:
                self.finals[row["game_id"]] = {"home_score": 20, "away_score": 20}
            games.append(row)
        return games

    async def forecast(self, game, request):
        games = self.slate(game.season, game.week)
        for index, row in enumerate(games):
            if row["game_id"] == game_key(game.model_dump()):
                home, away = [(24,21),(20,27),(31,24),(17,20)][index]
                prob = .62 if home > away else .39
                return {**row, "home_score":home, "away_score":away, "point_diff":home-away,
                        "home_win_probability":prob, "away_win_probability":1-prob,
                        "prediction_source":"sample", "win_classifier_used":False}, row["kickoff"], "sample"
        raise HTTPException(422, "Choose a preview matchup.")


def create_app(db_path, dist):
    store = AccountStore(fixture_path=db_path)
    store.migrate()
    runtime = SampleGames()
    app = FastAPI()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    app.include_router(account_router(store, DemoInbox(), runtime, secrets.token_urlsafe(40)))
    app.get("/schedule")(runtime.slate)
    app.get("/schedule/next-week")(runtime.slate)
    app.get("/health")(lambda: {"status": "healthy"})
    app.get("/teams/logos")(lambda: {"teams": {}})
    app.get("/offseason/status")(lambda: {"offseason_mode": False})
    app.get("/status/models")(lambda: {"provenance":{"bundle_version":"sample"}})
    app.post("/premium/chat")(lambda: {"reply":"AI Coach is offline in this local preview."})
    app.mount("/assets", StaticFiles(directory=dist/"assets"))
    banner = """<div style="background:#023544;color:#b8f8fc;text-align:center;padding:9px;font:600 13px/1.5 system-ui">
    LOCAL PREVIEW · Sample games only &nbsp; | &nbsp; a@example.test or b@example.test · Code 123456</div>"""
    html = (dist/"index.html").read_text(encoding="utf-8").replace("<body>", "<body>" + banner)

    @app.get("/nfl_pic.webp")
    def photo():
        from fastapi.responses import FileResponse
        return FileResponse(dist/"nfl_pic.webp")

    # Direct browser navigation and the JSON API share /history on loopback.
    @app.middleware("http")
    async def history_navigation(request, call_next):
        if (request.method == "GET" and request.url.path == "/history"
                and "text/html" in request.headers.get("accept", "")):
            request.scope["path"] = "/"
        return await call_next(request)

    @app.get("/{route:path}", response_class=HTMLResponse)
    def shell(route: str):
        return html

    return app


if __name__ == "__main__":
    import uvicorn
    root = Path(__file__).resolve().parents[1]
    uvicorn.run(create_app(root/"preview.sqlite", root/"frontend"/"dist"), host="127.0.0.1", port=8000)
