"""Evidence, time isolation and score invariants for the four-way comparison."""

from copy import deepcopy

import pandas as pd
import pytest

from backend.research.availability import collect as job
from backend.research.availability import model
from backend.scripts import train_weekly_v5 as weekly
from backend.services import verified_matchup as vm

NOW = pd.Timestamp("2026-12-28T22:40Z")
KICK = pd.Timestamp("2026-12-29T01:15Z")
BASE = (24.0, 20.0, 0.65, {"total_interval_80": [29.0, 60.0]})
PARAMS = {"rest": -0.5, "late": 0.4, "offense": 0.2, "defense": 0.3, "quarterback": 1.2}
GAME = {
    "game_id": "2026_16_NYG_DET",
    "season": 2026,
    "week": 16,
    "home_team": "DET",
    "away_team": "NYG",
    "pre_home_qb_id": "00-0000001",
    "pre_away_qb_id": "00-0000002",
    "cutoff": NOW,
    "kickoff_utc": KICK,
    "rest_sum": 2.0,
    "late": 1,
}


def feed(status="Out"):
    return pd.DataFrame(
        [
            {
                "team": team,
                "season": 2026,
                "week": 16,
                "gsis_id": f"00-{i:07d}",
                "position": pos,
                "report_status": st,
            }
            for i, team, pos, st in [
                (1, "DET", "QB", status),
                (2, "NYG", "QB", "Questionable"),
                (3, "NYG", "CB", "Out"),
                (4, "DET", "C", "Out"),
            ]
        ]
    )


def run_compare(s):
    return model.compare(GAME, BASE, s, PARAMS, 0.15)


def test_untimed_reports_only_work_as_a_fresh_snapshot():
    raw = feed()
    assert not model.index_reports(raw)
    reports = model.index_reports(raw, received=NOW)
    status = model.availability(GAME, reports)
    assert status["home_qb"] == "Out" and status["away_qb"] == "Questionable"
    assert status["home_off"] == 1 and status["away_def"] == 1
    assert model.availability(dict(GAME, week=17), reports) is None
    assert model.availability(GAME, model.index_reports(raw[raw.team == "DET"], received=NOW)) is None
    assert (
        model.availability(GAME, model.index_reports(raw, received=NOW + pd.Timedelta(seconds=1)))
        is None
    )
    assert (
        model.availability(GAME, model.index_reports(raw, received=NOW - pd.Timedelta(days=8))) is None
    )


def test_only_pre_cutoff_reports_count_and_ambiguous_duplicates_abstain():
    raw = feed().assign(date_modified=NOW.isoformat())
    late = raw.iloc[[0]].assign(report_status="Questionable", date_modified=KICK.isoformat())
    status = model.availability(GAME, model.index_reports(pd.concat([raw, late])))
    assert status["home_qb"] == "Out"
    conflict = late.assign(date_modified=NOW.isoformat())
    assert model.availability(GAME, model.index_reports(pd.concat([raw, conflict]))) is None
    duplicate = pd.concat([raw, raw])
    assert model.availability(GAME, model.index_reports(duplicate)) == status


def test_replacement_qb_and_questionable_status_are_not_counted_as_absent():
    reports = model.index_reports(feed(), received=NOW)
    old = run_compare(model.availability(GAME, reports))
    new = run_compare(model.availability(dict(GAME, pre_home_qb_id="00-0000003"), reports))
    uncertain = run_compare(
        model.availability(GAME, model.index_reports(feed("Questionable"), received=NOW))
    )
    assert old["w2"]["h"] == pytest.approx(new["w2"]["h"] - 1.2)
    assert new == uncertain and old["w2"]["p"] < new["w2"]["p"]
    assert old["w2"]["a"] == BASE[1]


def test_summary_conserves_margin_probability_and_translates_interval():
    scores = run_compare(None)
    assert scores["w2"] == scores["v5"] and scores["combined"] == scores["w1"]
    before, after = scores["v5"], scores["w1"]
    assert after["p"] == before["p"] and after["h"] - after["a"] == pytest.approx(4)
    shift = after["h"] + after["a"] - 44
    assert shift == pytest.approx(0.15)
    for key in ("lo", "hi"):
        assert after[key] - before[key] == pytest.approx(shift)
    assert BASE[3]["total_interval_80"] == [29.0, 60.0]


def test_fit_does_not_learn_from_held_labels():
    train, bank, _ = weekly.seed()
    reports = pd.read_csv(model.HISTORY)
    history = model.training_rows(train, bank, reports)
    cutoff = pd.Timestamp("2024-09-01T00:00Z")
    prior = model.fit(history, cutoff)
    bank.loc[bank.season >= 2024, ["total", "margin"]] = 999
    assert model.fit(model.training_rows(train, bank, reports), cutoff) == prior
    assert prior["fit_games"] == 1123 and prior["report_games"] == 1110
    assert weekly.sha(model.HISTORY) == model.DIGEST
    assert weekly.sha(vm.FILE) == vm.EXPECTED


def record():
    row = {key: GAME[key] for key in weekly.IDENTITY}
    status = model.availability(GAME, model.index_reports(feed(), received=NOW))
    return dict(
        row,
        observed=NOW.isoformat(),
        kickoff_utc=KICK.isoformat(),
        study=job.STUDY,
        close=True,
        report=status,
        source={"received": NOW.isoformat()},
        results=run_compare(status),
        reference=vm.EXPECTED,
        challenger=job.fingerprint(PARAMS),
    )


def test_corrupted_late_or_duplicate_captures_rejected():
    row = record()
    job.check_archive([row], NOW, PARAMS)
    with pytest.raises(ValueError, match="Duplicate"):
        job.check_archive([row, row], NOW, PARAMS)
    with pytest.raises(ValueError, match="time"):
        job.check_archive([dict(row, observed=KICK.isoformat())], KICK, PARAMS)
    changed = deepcopy(row)
    changed["results"]["combined"]["h"] = float("inf")
    with pytest.raises(ValueError, match="Invalid score"):
        job.check_archive([changed], NOW, PARAMS)


def test_grading_waits_for_exact_mature_final_and_preserves_capture():
    row = record()
    original = deepcopy(row)
    finals = pd.DataFrame(
        [{**{k: GAME[k] for k in weekly.IDENTITY}, "home_score": 17, "away_score": 17}]
    )
    assert job.grade([row], finals, KICK + weekly.LAG)["graded"] == 0
    stamp = KICK + weekly.LAG + pd.Timedelta(seconds=1)
    report = job.grade([row], finals, stamp)
    assert report["graded"] == 1 and report["pooled"]["v5"]["decisive"] == 0
    assert report["pooled"]["v5"]["brier"] is None and not report["review_sample_met"]
    assert row == original
    with pytest.raises(ValueError, match="Missing"):
        job.grade([row], finals.assign(week=17), stamp)


def test_unavailable_source_and_output_isolation():
    def offline(url):
        raise TimeoutError()

    assert job.injury_snapshot(2026, offline)[0] == {}
    assert job.injury_snapshot(2026, lambda _: b"bad")[0] == {}
    with pytest.raises(ValueError, match="isolated"):
        job.run(None, NOW, {}, weekly.ROOT / "models" / "not-allowed")


def test_first_observation_survives_retries_and_tampering_fails(monkeypatch, tmp_path):
    fake = pd.DataFrame(columns=[*weekly.IDENTITY, *weekly.SCORES])
    monkeypatch.setattr(weekly, "seed", lambda: (fake, fake, fake))
    monkeypatch.setattr(weekly, "verify_new", lambda *args: fake)
    monkeypatch.setattr(job, "schedule_frame", lambda _: fake)
    monkeypatch.setattr(job, "frozen_model", lambda *_: PARAMS)
    monkeypatch.setattr(job, "capture", lambda *_: [record()])
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert job.run(None, NOW, {}, first, clock=lambda: NOW)["added"] == 1
    later = NOW + pd.Timedelta(minutes=1)
    result = job.run(None, later, {}, second, first, clock=lambda: later)
    assert result["added"] == 0 and result["locked"] == 1 and not result["promotion"]
    assert (first / "archive.jsonl").read_bytes() == (second / "archive.jsonl").read_bytes()
    (second / "archive.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="Changed archive"):
        job.run(None, later, {}, tmp_path / "last", second, clock=lambda: later)
