"""Serving parity, report safety, model integrity and release checks for v6."""

import asyncio

import pandas as pd
import pytest

from backend.services import availability
from backend.services import combined_matchup as cm
from backend.services import matchup_runtime as rt
from backend.services import verified_matchup as vm
from backend.tests.test_forward_matchup import BASE, frozen
from scripts.verify_production_release import check_verified

KEY = (2026, 16, "DET", "NYG")
NOW = pd.Timestamp("2026-12-28T23:10Z")


def game(now=NOW):
    return dict(
        frozen(),
        cutoff=now - pd.Timedelta(minutes=5),
        kickoff_utc=now + pd.Timedelta(hours=2),
        total_noise=11.0,
        season=2026,
        week=16,
        home_team="DET",
        away_team="NYG",
        pre_home_qb_id="00-1234567",
    )


def reports(now=NOW):
    return availability.index_reports(
        pd.DataFrame(
            [
                {
                    "season": 2026,
                    "week": 16,
                    "team": "DET",
                    "gsis_id": "00-1234567",
                    "position": "QB",
                    "report_status": "Out",
                },
                {
                    "season": 2026,
                    "week": 16,
                    "team": "NYG",
                    "gsis_id": "00-1234568",
                    "position": "WR",
                    "report_status": "Questionable",
                },
            ]
        ),
        received=now,
    )


def test_reference_parity_and_adjusted_interval():
    row, model = game(), cm.parameters()
    baseline = vm.project(row, *BASE)
    assert vm.project(row, *BASE, model=model["core"])[:3] == pytest.approx(
        baseline[:3], abs=1e-9
    )
    expires = NOW + pd.Timedelta(minutes=5)
    h, a, p, info = cm.project(row, *BASE, model, reports(), expires, NOW)
    assert info["version"] == cm.VERSION and info["artifact_sha256"] == cm.EXPECTED
    assert info["w2_applied"] and info["w2_away_adjustment"] == 0
    assert info["w2_home_adjustment"] == pytest.approx(
        -model["correction"]["quarterback"]
    )
    assert info["w1_total_adjustment"] == pytest.approx(
        model["correction"]["rest"] * row["rest_sum"] / 4 + model["correction"]["late"]
    )
    assert p < baseline[2] and h - a < baseline[0] - baseline[1]
    assert info["total_interval_80"] == pytest.approx(
        [x + h + a - sum(baseline[:2]) for x in baseline[3]["total_interval_80"]]
    )
    assert pd.Timestamp(info["valid_until"]) == expires
    assert pd.Timestamp(info["report_received"]) == NOW
    assert row["cutoff"] < NOW


@pytest.mark.parametrize("case", ["late", "expired", "future", "absent"])
def test_unusable_injuries_keep_w1(case):
    row = game()
    stamp = NOW + pd.Timedelta(seconds=1) if case == "future" else NOW
    data = {} if case == "absent" else reports(stamp)
    if case == "late":
        row["kickoff_utc"] = NOW + pd.Timedelta(minutes=50)
    expires = NOW if case == "expired" else NOW + pd.Timedelta(minutes=5)
    h, a, p, info = cm.project(row, *BASE, cm.parameters(), data, expires, NOW)
    baseline = vm.project(row, *BASE)
    assert not info["w2_applied"] and info["w1_total_adjustment"] != 0
    assert p == pytest.approx(baseline[2])
    assert h - a == pytest.approx(baseline[0] - baseline[1])


def test_feed_failure_cached_and_rollback(monkeypatch):
    monkeypatch.delenv("NFL_MATCHUP_SCORES", raising=False)
    now = pd.Timestamp.now(tz="UTC")
    row = game(now)
    # Remain deterministic on build machines whose clock predates the release.
    row["kickoff_utc"] = max(row["kickoff_utc"], NOW + pd.Timedelta(hours=2))
    calls = []

    def offline(year):
        calls.append(year)
        raise TimeoutError()

    monkeypatch.setattr(cm, "download", offline)
    monkeypatch.setattr(cm, "_cache", {})
    monkeypatch.setattr(rt, "current_rows", lambda: {KEY: row})
    for _ in range(2):
        info = asyncio.run(rt.adjust(*KEY, *BASE))[3]
        assert info["version"] == cm.VERSION and not info["w2_applied"]
    assert len(calls) <= 1
    assert cm.snapshot(2026)[0] == {} and calls == [2026]
    monkeypatch.setenv("NFL_MATCHUP_SCORES", "v5")
    assert asyncio.run(rt.adjust(*KEY, *BASE))[3]["version"] == vm.VERSION
    assert rt.scorer_status()["configured"] == vm.VERSION


def test_release_rejects_fallback_and_corrupt_bundle(monkeypatch, tmp_path):
    monkeypatch.delenv("NFL_MATCHUP_SCORES", raising=False)
    slate = [
        {"game_id": str(i), "prediction_source": "v1+matchup-v6"} for i in range(16)
    ]

    def read(path):
        return {"matchup_scorer": rt.scorer_status(), "favorites": slate}

    assert check_verified(read, version="v6")["v6_games"] == 16
    slate[-1]["prediction_source"] = "v1+matchup-v5"
    with pytest.raises(ValueError, match="mixed"):
        check_verified(read, version="v6")
    bad = tmp_path / "corrupt.json"
    bad.write_bytes(cm.FILE.read_bytes() + b" ")
    monkeypatch.setattr(cm, "FILE", bad)
    cm.parameters.cache_clear()
    assert rt.scorer_status()["configured"] == vm.VERSION
    with pytest.raises(ValueError, match="incorrect"):
        check_verified(read, version="v6")


def test_spent_web_budget_skips_optional_download(monkeypatch):
    def unexpected(year):
        pytest.fail("No time left for a report")

    monkeypatch.setattr(cm, "snapshot", unexpected)
    data, retry = asyncio.run(cm.context(2026, game()["kickoff_utc"], NOW, budget=0))
    assert not data and retry == NOW + pd.Timedelta(minutes=1)


def test_schedule_recovers_from_transient_cdn_failure(monkeypatch):
    from io import BytesIO

    import httpx

    feed = rt.profile_scores
    calls = []

    def download(url):
        calls.append(url)
        if len(calls) == 1:
            response = httpx.Response(503, request=httpx.Request("GET", url))
            response.raise_for_status()
        return BytesIO(
            b"game_id,season,week,game_type,gameday,gametime,location,home_team,away_team,home_score,away_score,home_qb_id\n"
            b"2026_16_NYG_DET,2026,16,REG,2026-12-28,20:15,Home,DET,NYG,,,00-1234567\n"
        )

    monkeypatch.setattr(feed, "_schedule_bytes", download)
    monkeypatch.setattr(feed, "_refresh_after", 0)
    monkeypatch.setattr(feed, "_games", None)
    frame = feed._games_snapshot()
    assert frame.iloc[0].home_qb_id == "00-1234567"
    assert frame.iloc[0].kickoff_utc == pd.Timestamp("2026-12-29T01:15:00Z")
    assert frame is feed._games_snapshot()
    assert calls == [feed.SCHEDULE_URL, feed.SCHEDULE_URL.replace("/master/", "/HEAD/")]
