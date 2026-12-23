# Dataflow Mapping

## Overview

This application is a full-stack NFL forecasting tool that uses a shared-state pattern for data distribution.

## Data Shape Standard

Files that move data across a boundary should document the shape at the top of the file or on the main function. Keep it concise: name the input rows or JSON objects, the key columns/fields, and the output rows, JSON, or side effect.

### Frontend

- **State Initialization**: `App.jsx` orchestrates global routing and initializes `usePredictionState.js`.
- **Data Fetching**: `usePredictionState.js` fetches hydration data (initial predictions, matchups, and summary stats) from the backend.
- **Dashboard Component**: `Dashboard.jsx` takes the prediction state and passes `matchup` and `prediction` data down to the `TeamGrid.jsx` / `Card.jsx` grid. `TeamGrid.jsx` now owns local slate filters for team/stadium search and prediction status.
- **Matchup cards** show ML scores and win probabilities. `ForecastNotes.jsx` loads optional commentary and checks the returned matchup and numbers against the saved forecast.
- **Week Coach** sends the question and current week through `premiumChat()`. A follow-up can include the last team code. The conversation and personal picks stay out of the prompt.
- **History Chart**: `HistoryChart.jsx` visualizes the array of history events, providing functional UI filters (Resolved/Pending/Search) and sorting by Date, Confidence, or Margin Delta.
- **Stats Overview**: `StatsPage.jsx` fetches schedule, history, `/status/overview`, and `/history/summary` independently, rendering readiness summaries and forecast history quality.

### Backend

- **API (FastAPI)**: Serves endpoints for fetching schedules, making predictions, reading prediction history, and Premium AI explain/chat.
- **Ollama** uses `backend/ollama/coach.py` to select public matchup facts, `llm_ollama.py` to validate generated text and `client.py` for time limits, authentication and retries. The API uses the game forecast and up to five completed prior games per team from the pregame snapshot. CSV memory is only used by local callers that opt in.
- **Forecast integrity** comes from matching teams to the schedule and calling the read-only ML scorer. Coach cannot replace scores, probabilities or history. Weekly summaries use one chat request for the slate.
- **Antigravity Interactive CLI**: `scripts/interactive_loop.py` uses the `google-antigravity` SDK to run terminal-based interactive agent sessions (`run_interactive_loop`) and stateful conversational stream flows (`Conversation.create`).

## Key Data Transformations

- `POST /premium/explain` accepts the season, week and both teams. It returns a forecast and optional commentary. A mismatched home team produces a 422.
- `POST /premium/chat` accepts a question, optional season, week and follow-up team. The response distinguishes AI answers, schedule guidance and forecast fallbacks. A general question returns 503 when the provider is unavailable.
- `Card.jsx`: `(matchup, prediction) -> derivePredictionMeta(matchup, prediction)` computes probability arrays and win/loss states.
- `TeamGrid.jsx`: `(games, predictions, loading, errors, local filters) -> filteredGames` controls visible cards and the target list passed into bulk prediction.
- `HistoryChart.jsx`: `(historyArray) -> normalizeHistoryRow()` formats timestamps and calculates spread deltas before filtering and sorting.
- `StatsPage.jsx`: `(schedule, history, status overview, history summary) -> overview metrics` shows backend readiness, dataset rows, upcoming slate count, and forecast history quality.
- `interactive_loop.py`: `(CLI mode / input) -> conversation.chat() / run_interactive_loop() -> ToolRunner / LocalConnectionStrategy` drives agent steps, executes tool calls, and outputs text results.
