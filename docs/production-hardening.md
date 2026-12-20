# NFL Predict production hardening

This release candidate was built on the source branch for the current Vercel frontend. The forecasting bundle, dependencies, dataset and both prospective trial locks are unchanged.

| Finding | Change |
|---|---|
| Generated AI values could overwrite the estimator's score, winner and probabilities. | The model owns every forecast number. Ollama supplies three short commentary sentences only; legacy nested score fields mirror the model for compatibility. Historical predictions are not rewritten. |
| Slow or failing optional enrichment could delay or fail an otherwise valid prediction. | Context and commentary share a six-second default budget, configurable via `EXPERT_PREDICTION_BUDGET_S` (capped at eight seconds). Disabled commentary does not fetch external context. Timeout or failure returns the ML forecast. |
| The network timeout stopped once response headers arrived, and retry logic could replay writes. | The deadline covers JSON parsing and automatic retries run only on GET/HEAD, not prediction or history writes. |
| The schedule fallback could pass another week or season off as the requested slate. | Server and fallback rows must match the selected season/week. If there are no matches, the UI gets an empty slate. |

## Verification

- Run `python -m pytest -q backend/tests`. The `/predict` HTTP regression loads the existing v1 artifacts, verifies the win classifier is used, and compares the same matchup with and without fake commentary; no production requests or history writes.
- In `frontend/`, run `npm test -- --run` and `npm run build`. The client tests cover stalled response bodies, non-replayed writes, and mismatched slates.
- Before deployment, exercise an actual staging Ollama response. The live release has not been changed by this branch.
