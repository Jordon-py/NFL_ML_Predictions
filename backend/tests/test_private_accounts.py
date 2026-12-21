import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.accounts import account_router, EmailCodes
from backend.account_store import AccountStore
from preview.server import DemoInbox, SampleGames


class AccountTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = AccountStore(fixture_path=Path(temp.name)/"test.sqlite")
        self.store.migrate()
        self.games = SampleGames()
        self.restart()
        self.a = self.login("a")
        self.b = self.login("b")

    def restart(self):
        app = FastAPI()
        app.include_router(account_router(self.store, DemoInbox(), self.games, "x"*48))
        self.client = TestClient(app)

    def login(self, account):
        data = {"email":account + "@example.test"}
        assert self.client.post("/auth/code", json=data).is_success
        response = self.client.post("/auth/verify", json={**data, "code":"123456"})
        assert response.is_success, response.text
        return {"Authorization":"Bearer " + response.json()["token"]}

    def forecast(self, account, week=16):
        response = self.client.post("/me/forecast", headers=account, json={
            "home_team":"LV","away_team":"DEN","week":week,"season":2026})
        self.assertEqual(response.status_code, 200, response.text)
        return {"ticket":response.json()["ticket"]}

    def test_isolation_restart_retries_and_clear(self):
        ticket = self.forecast(self.a)
        for _ in range(2):
            assert self.client.post("/me/save", json=ticket, headers=self.a).is_success
        assert self.client.post("/me/save", json=ticket, headers=self.b).status_code == 403
        assert self.client.get("/history", headers={"X-User-Id":"fixture-a"}).status_code == 401
        self.restart()
        other = {**self.b, "X-User-Id":"fixture-a"}
        self.assertEqual(self.client.get("/history",headers=other).json(), [])
        self.assertEqual(self.client.get("/history/summary",headers=other).json()["total_predictions"],0)
        assert self.client.patch("/me",headers=other,json={"name":"B"}).is_success
        assert self.client.delete("/history", headers=other).is_success
        second = self.login("a")
        self.assertEqual(self.client.get("/me",headers=second).json()["name"],"a")
        self.assertEqual(len(self.client.get("/history",headers=second).json()),1)
        assert self.client.delete("/history", headers=second).is_success
        assert self.client.post("/me/save", json=ticket, headers=self.a).status_code == 409

    def test_expired_and_revoked_sessions(self):
        assert self.client.post("/auth/logout",headers=self.a).is_success
        assert self.client.get("/me",headers=self.a).status_code == 401
        with patch("backend.account_store.time.time", return_value=5000000000):
            assert self.client.get("/me",headers=self.b).status_code == 401

    def test_pregame_ties_and_replay(self):
        for _ in range(2):
            ticket = self.forecast(self.a)
            assert self.client.post("/me/save",json=ticket,headers=self.a).is_success
            self.games.finals["2026_16_LV_DEN"] = {"home_score":21, "away_score":21}
        metrics = self.client.get("/history/summary", headers=self.a).json()
        self.assertEqual((metrics["total_predictions"],metrics["graded"],metrics["ties"],metrics["win_rate"]),
                         (2,0,1,None))
        self.games.finals["2026_16_LV_DEN"]["home_score"] = 24
        metrics = self.client.get("/history/summary", headers=self.a).json()
        self.assertEqual((metrics["graded"],metrics["win_rate"]),(1,1.0))

    def test_migration_roundtrip(self):
        self.store.migrate("down")
        self.store.migrate()
        self.assertEqual(self.store.rows("fixture-a"), [])

    def test_provider_rejects_unconfirmed_email(self):
        from fastapi import HTTPException
        import httpx
        with patch.dict("os.environ", SUPABASE_URL="https://example.test", SUPABASE_PUBLISHABLE_KEY="test"), \
             patch("backend.accounts.httpx.post",return_value=httpx.Response(200,
                request=httpx.Request("POST","https://example.test"),
                json={"user":{"email":"a@example.test","id":"1"}})):
            with self.assertRaises(HTTPException):
                EmailCodes().exchange("a@example.test", "123456")
