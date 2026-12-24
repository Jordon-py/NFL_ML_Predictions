"""Stateless forecasts and public results for browser-local profiles."""
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Query, Request

from backend.score_sync import extract_score_entries_from_dataframe
from backend.services.profile_scores import completed_scores
from backend.services import api_runtime as svc
from backend.routes.gameday import router as gameday_router
from backend.routes.highlights import router as highlights_router

router = APIRouter()
router.include_router(gameday_router)
router.include_router(highlights_router)


@router.post("/predict/preview", response_model=svc.PredictionResponse)
async def forecast_preview(payload: svc.PredictRequest, request: Request) -> dict[str, Any]:
    """Use the production scorer without writing to user or shared history."""
    return await svc._predict_without_persist(payload, request)


@router.get("/schedule/results")
def season_results(season: int = Query(..., ge=1990, le=2100)) -> list[dict[str, Any]]:
    """Return public completed scores only. Match these to forecasts in the browser."""
    try:
        return completed_scores(season)
    except (httpx.HTTPError, ValueError, KeyError, UnicodeError):
        # Older seasons can still be graded from the verified, packaged outcomes.
        backup = [
            row for row in extract_score_entries_from_dataframe(svc.state.dataset)
            if row["season"] == season and str(row["status"]).lower() in
            {"final", "completed", "final/ot", "closed", "post", "status_final"}
        ]
        if not backup:
            raise HTTPException(503, "Final scores are temporarily unavailable.") from None
        return backup
