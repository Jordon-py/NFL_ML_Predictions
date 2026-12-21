"""Stateless forecasts and public results for browser-local profiles."""
from typing import Any

from fastapi import APIRouter, Query, Request

from backend.score_sync import extract_score_entries_from_dataframe
from backend.services import api_runtime as svc

router = APIRouter()


@router.post("/predict/preview", response_model=svc.PredictionResponse)
async def forecast_preview(payload: svc.PredictRequest, request: Request) -> dict[str, Any]:
    """Use the production scorer without writing to user or shared history."""
    return await svc._predict_without_persist(payload, request)


@router.get("/schedule/results")
def season_results(season: int = Query(..., ge=1990, le=2100)) -> list[dict[str, Any]]:
    """Return public completed scores only. Match these to forecasts in the browser."""
    schedule = svc._load_schedule_dataframe(requested_season=season)
    scores = extract_score_entries_from_dataframe(schedule)
    return [
        row for row in scores
        if row["season"] == season and str(row["status"]).strip().lower() in
        {"final", "completed", "final/ot", "closed", "post"}
    ]
