import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

from backend.scripts.build_fresh_winner_feed import verify_source
from backend.scripts.capture_winner_shadow import VERSION, load_feed
from backend.scripts.grade_winner_shadow import grade
from backend.scripts.winner_calibration import logodds, uncertainty

NOW=pd.Timestamp("2026-12-21T03:00Z")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_source_receipts_fail_closed(tmp_path):
    p=tmp_path/"test.csv"
    p.write_text("a,b\n1,2")
    os.utime(p,ns=(NOW.value,NOW.value))
    receipt=dict(url="https://example.com/data.csv",sha256=sha(p),cached_at_utc=NOW.isoformat())
    assert verify_source(receipt,receipt["url"],p,NOW,NOW,True)==NOW.isoformat()
    with pytest.raises(ValueError,match="Stale"):
        verify_source(receipt,receipt["url"],p,NOW,NOW+pd.Timedelta(hours=3),True)
    p.write_text("bad")
    with pytest.raises(ValueError,match="digest"):
        verify_source(receipt,receipt["url"],p,NOW,NOW,True)


def test_feed_timestamp_integrity_and_duplicate_ids(tmp_path):
    p=tmp_path/"feed.json"
    update=dict(schema="fresh-winner-feed-v1",snapshot_sha256="x",as_of_utc=NOW.isoformat(),built_utc=NOW.isoformat(),rows=[dict(game_id="a")])
    p.write_text(json.dumps(update))
    assert load_feed(p,{"dataset_sha256":"x"},NOW)["rows"]
    with pytest.raises(ValueError,match="current"):
        load_feed(p,{"dataset_sha256":"x"},NOW+pd.Timedelta(hours=3))
    with pytest.raises(ValueError,match="snapshot"):
        load_feed(p,{"dataset_sha256":"y"},NOW)
    update["rows"]*=2
    p.write_text(json.dumps(update))
    with pytest.raises(ValueError,match="Duplicate"):
        load_feed(p,{"dataset_sha256":"x"},NOW)


def test_uncertainty_is_advisory_and_probability_validation():
    assert uncertainty(.5,.5)==["near_even"]
    assert uncertainty(.7,.55)==["elo_disagreement"]
    assert uncertainty(.7,.65)==[]
    assert np.isfinite(logodds([0,1])).all()
    with pytest.raises(ValueError,match="invalid"):
        uncertainty(np.nan,.5)


def test_publish_gate_requires_exact_fixtures_mature_results_and_no_promotion(tmp_path):
    kickoff=NOW+pd.Timedelta(hours=2)
    p=tmp_path/"lock.json"
    d=dict(version=VERSION,captured_utc=NOW.isoformat(),last_training_kickoff=(NOW-pd.Timedelta(days=2)).isoformat(),
           rows=[dict(game_id="g",season=2026,week=16,home_team="BUF",away_team="KC",
                      feature_cutoff_utc=NOW.isoformat(),kickoff_utc=kickoff.isoformat(),
                      raw_logistic=.6, calibrated_logistic=.59,elo_reference=.55)])
    p.write_text(json.dumps(d))
    q=tmp_path/"results.csv"
    q.write_text("game_id,season,week,game_type,gameday,gametime,home_team,away_team,home_score,away_score,location\n"
                 "g,2026,16,REG,2026-12-21,00:00,BUF,KC,20,17,Home\n")
    assert grade(p,sha(p),q,kickoff+pd.Timedelta(hours=24))["ungraded"]==1
    r=grade(p,sha(p),q,kickoff+pd.Timedelta(hours=25))
    assert r["decisive"]==1 and not r["minimum_sample_met"] and not r["serving_changed"]
    assert r["status"]=="research_only_no_matched_production_comparator"
    with pytest.raises(ValueError,match="digest"):
        grade(p,"incorrect",q,kickoff+pd.Timedelta(days=2))
    q.write_text(q.read_text().replace(",BUF,KC,",",BUF,NYJ,"))
    assert grade(p,sha(p),q,kickoff+pd.Timedelta(days=2))["unknown_identity"]==1
