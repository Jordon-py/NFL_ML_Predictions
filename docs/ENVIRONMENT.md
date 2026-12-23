# Environment Configuration

This repo has two configuration entrypoints:

- Backend settings live in `backend/app/core/settings.py`.
- Frontend API resolution lives in `frontend/src/api/client.js`.

The goal of this document is to explain the active configuration behavior, not every legacy variable ever used in the repo.

## Backend Variables

| Name | Purpose | Default behavior | Example |
| --- | --- | --- | --- |
| `APP_ENV` | Runtime environment label | `development` locally, `production` on Heroku | `production` |
| `LOG_LEVEL` | Backend log level | `INFO` | `DEBUG` |
| `ALLOWED_ORIGINS` | Exact browser origins for CORS | Localhost + production defaults | `https://new-nfl-predict.vercel.app,http://localhost:3000` |
| `CORS_ORIGINS_REGEX` | Optional regex for preview domains | `(?i)^https://(?:[a-z0-9-]+\\.)+vercel\\.app$` when preview support is enabled | `(?i)^https://(?:[a-z0-9-]+\\.)+vercel\\.app$` |
| `RESTRICT_CORS` | Enforce allow-list CORS | `true` in code and in the canonical deploy setup | `true` |
| `ALLOW_VERCEL_PREVIEWS` | Enable preview-domain regex fallback | `true` | `true` |
| `DATASET_PATH` | Explicit dataset CSV override | Auto-discovers the promoted dataset from `backend/data/datasets/` | `backend/data/datasets/game_features_20260325_clean.csv` |
| `SCHEDULE_PATH` | Preferred schedule CSV override | Also scans sibling packaged schedule CSVs so upcoming seasons can supersede stale defaults once populated | `data/Nfl_schedule_2025.csv` |
| `MODELS_DIR` | Explicit model bundle directory | Otherwise uses runtime auto-discovery | `data/models` |
| `TEAM_LOGOS_PATH` | Optional logos/name/color catalog | Auto-detects `backend/data/team_logos.csv` when present | `backend/data/team_logos.csv` |
| `PREDICT_CACHE_TTL_SEC` | Prediction cache TTL seconds | `900` | `900` |
| `PREDICT_CACHE_MAX_ITEMS` | Prediction cache max entries | `1000` | `1000` |
| `ENABLE_ADMIN` | Expose `/admin/*` routes | `false` | `true` |
| `ADMIN_TOKEN` | Token for admin routes | empty | `<secret>` |
| `OLLAMA_MODEL` | Hosted model ID, optional comma-separated alternatives | `gemma4:31b` on Cloud | `gemma4:31b` |
| `OLLAMA_API_KEY` | Secret for direct hosted inference | Required on Cloud | Set in backend secrets |
| `OLLAMA_BASE_URL` | SDK origin | Heroku uses Cloud, local development supports loopback | `https://ollama.com` |
| `OLLAMA_TIMEOUT_S` | Total chat budget across model attempts | 15 seconds, capped at 18 | `15` |

## Runtime Path Resolution

### Model bundle resolution

If `MODELS_DIR` is not set, the backend resolves bundles in this order:

1. `backend/data/models/current`
2. `backend/data/models`
3. Other packaged complete bundles such as `backend/data/prod-models/models`
4. Dated bundles like `backend/YYYYMMDD/models`
5. `backend/models` as the final visible fallback

Why this matters:

- `backend/train_models.py` writes to `backend/models/` by default.
- Deployments usually point `MODELS_DIR` at `data/models` or ship a promoted bundle into `backend/data/models`.
- The runtime chooses the best complete serving bundle without assuming the newest training artifact is automatically deployed.

### Schedule resolution

For schedule endpoints, the backend tries:

1. Live schedule loading via `nflreadpy`
2. An explicit `SCHEDULE_PATH` override
3. Packaged schedule CSVs under `backend/data/`
4. Frontend public schedule CSVs as a last local-development fallback

The backend loads all discovered non-empty packaged schedule CSVs in priority order. That matters during offseason: keep `SCHEDULE_PATH` on the latest non-empty bundled schedule, and let discovery pick up a newer season only after that schedule file has real rows.

`/schedule/next-week` selection policy:

- If future playoff games still exist, show that next postseason slate.
- If no future games remain and a current/future season is available, show that upcoming season's earliest week.
- If no current/future season is available, fall back to the latest archived slate so the app remains populated.

## Model Compatibility Notes

The active serving bundle can be older than the local Python environment.

- The backend records warnings when bundle metadata or scikit-learn versions drift.
- Startup no longer crashes on bundle incompatibility.
- `/predict` is the endpoint that becomes unavailable when required model artifacts are not ready.

Operational rule:

- If you upgrade scikit-learn or change training features, retrain and republish the serving bundle before treating the deployment as production-ready.

### Ollama Cloud

Set `OLLAMA_API_KEY` in the Heroku application's config vars or a local backend environment.
Keep credentials out of Vite variables, notebooks, source files, logs and chat.
Use `OLLAMA_BASE_URL=https://ollama.com` and `OLLAMA_MODEL=gemma4:31b`.
The [hosted API](https://docs.ollama.com/cloud/api) accepts bearer authentication.
The SDK appends `/api/chat`. The client removes a legacy CLI suffix such as
`-cloud` when using the hosted service. Check [available models](https://ollama.com/api/tags)
before configuring an alternative. On a development machine, set the host to
`http://localhost:11434`, choose an installed local model and unset the cloud key.

- Check `GET /status/ai` after a deploy. This returns configuration and the last transport
  result on the current worker and never triggers inference. A restarted worker starts
  as `untested`. Each worker can show a different last result.
- For a real generation check, POST `{"message":"What is a touchdown?"}` as JSON to
  `/premium/chat`. This uses provider quota. Verify `used_llm=true`, `provider=ollama_cloud`,
  the served model and a relevant answer. A successful HTTP response alone can be a forecast fallback.
- A `missing_key` or `unauthorized` response calls for checking the backend secret.
  Check permissions for `forbidden`, the model ID for `model_unavailable` and usage for
  `usage_required` or `rate_limited`. See [Ollama errors](https://docs.ollama.com/api/errors).
  A 402 pauses inference for 60 seconds per worker. Check [Ollama settings](https://ollama.com/settings)
  for model access and credit availability. After the pause the next question tries again automatically.
  Provider messages and keys stay out of the status response.
- Each worker allows four concurrent requests and 60 cloud requests per minute. A 429
  starts a cooldown. Only model availability errors and selected server errors trigger
  another configured model on the same host. Automatic commentary has a separate
  shorter deadline. A failed generation leaves the original ML forecast intact.

## Frontend Variables

| Name | Purpose | Default behavior | Example |
| --- | --- | --- | --- |
| `VITE_API_BASE_URL` | Backend origin used by deployed production frontend builds | empty locally unless you intentionally test a remote API | `https://nfl-predict-ecf5a5bd34fe.herokuapp.com` |
| `VITE_API_BASE` | Older alias still honored by `client.js` | empty | `https://example.com` |
| `VITE_API_URL` | Older alias still honored by `client.js` | empty | `https://example.com` |
| `VITE_API_DEV` | Preferred local backend origin for dev and localhost preview | empty | `http://127.0.0.1:8000` |
| `VITE_DEV_ENV` | Legacy alias for local builds | empty | `http://127.0.0.1:8000` |
| `VITE_FORCE_PROD_API` | Force a localhost preview build to call the deployed backend | `false` | `true` |
| `VITE_PREMIUM_API_TIMEOUT_MS` | Longer timeout for Premium AI explain/chat requests | `25000` | `25000` |

Important frontend note:

- The active app shell uses `frontend/src/api/client.js` as its supported transport layer.

## Local Setup

### Backend

```bash
cp backend/.env.example backend/.env
```

Recommended local values:

```env
APP_ENV=development
MODELS_DIR=data/models
SCHEDULE_PATH=data/Nfl_schedule_2025.csv
```

### Frontend

```bash
cp frontend/.env frontend/.env.local
```

Recommended local value:

```env
VITE_API_DEV=http://127.0.0.1:8000
VITE_API_BASE_URL=https://nfl-predict-ecf5a5bd34fe.herokuapp.com
VITE_PREMIUM_API_TIMEOUT_MS=25000
VITE_FORCE_PROD_API=false
```

`npm run preview` serves the production bundle from `http://localhost:4173`, but
the frontend still treats localhost as a local browser host. With `VITE_API_DEV`
set, preview calls `http://127.0.0.1:8000` instead of Heroku. Set
`VITE_FORCE_PROD_API=true` only when you intentionally want preview to exercise
the deployed backend.

## Production Setup

### Heroku backend

```bash
heroku config:set APP_ENV=production -a nfl-predict
heroku config:set RESTRICT_CORS=true -a nfl-predict
heroku config:set ALLOWED_ORIGINS=https://new-nfl-predict.vercel.app -a nfl-predict
heroku config:set ALLOW_VERCEL_PREVIEWS=true -a nfl-predict
heroku config:set MODELS_DIR=data/models -a nfl-predict
heroku config:set SCHEDULE_PATH=data/Nfl_schedule_2025.csv -a nfl-predict
heroku config:set TEAM_LOGOS_PATH=backend/data/team_logos.csv -a nfl-predict
heroku config:set CORS_ORIGINS_REGEX='(?i)^https://(?:[a-z0-9-]+\\.)+vercel\\.app$' -a nfl-predict
```

Important CORS note:

- The browser sends only the origin, for example `https://nflmlforcast.vercel.app`.
- Route paths like `/app` are not part of the `Origin` header, so they should not be included in `ALLOWED_ORIGINS` or the regex.

### Vercel frontend

```bash
vercel env add VITE_API_BASE_URL production
vercel env add VITE_API_BASE_URL preview
vercel env add VITE_API_BASE_URL development
```

Canonical Vercel layout:

- Project: `nfl-ml-predictions`
- Root Directory: `frontend/`
- Canonical production alias: `https://new-nfl-predict.vercel.app`
- Canonical backend origin: `https://nfl-predict-ecf5a5bd34fe.herokuapp.com`
- Frontend-only env vars in Vercel; do not store backend dataset/model paths there

## Operator Checks

Use these after config or deployment changes:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/status/models
curl http://127.0.0.1:8000/schedule/next-week
```

If prediction traffic matters, also verify:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"home_team\":\"KC\",\"away_team\":\"BUF\",\"season\":2025,\"week\":15}"
```

You can also run the repo-level check:

```bash
python scripts/verify_api_cors.py --backend-url https://nfl-predict-ecf5a5bd34fe.herokuapp.com
```
