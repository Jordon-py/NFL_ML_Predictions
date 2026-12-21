"""Reproduce frozen legacy inputs offline. Requires the repo's trusted v1 artifacts."""
import asyncio
import logging
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd
from fastapi import Request
from backend.services import api_runtime as svc
from backend.services.matchup_scores import KEY, schedule_frame


async def run(folder):
    logging.getLogger().setLevel(logging.ERROR)
    data = schedule_frame(pd.read_csv(folder / "games.csv", low_memory=False))
    request = Request({"type": "http", "headers": [], "method": "GET", "path": "/schedule/forecasts"})
    svc.state._load_dataset()
    svc.state._load_models()
    if svc._prediction_readiness_payload()["blockers"]:
        raise RuntimeError("Base pipeline is not ready")
    if svc.state.dataset.query("season == 2026")[["home_points_for", "away_points_for"]].notna().any().any():
        raise ValueError("Preseason feature archive contains 2026 outcomes")
    records = []
    with patch.object(svc, "PREDICT_CACHE_TTL_SEC", 0), patch.object(svc.matchup_runtime, "enabled", return_value=False):
        for g in data.loc[data.season.eq(2026), KEY].itertuples(index=False):
            payload = svc.PredictRequest(**g._asdict())
            result = await svc._run_prediction(payload, request, summary_only=True)
            records.append({**g._asdict(), "legacy_home": result["home_score"], "legacy_away": result["away_score"]})
    pd.DataFrame(records).to_csv(folder / "legacy.csv", index=False)
    print("Offline base projections", len(records))

if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
