# Official matchup highlights

Completed cards expose an expandable, keyboard-accessible official NFL recap. Nothing is fetched from YouTube in the browser until a visitor opens the panel; playback is opt-in and links remain available when embedding is unavailable. The search fallback is scoped to the NFL's official channel and includes both teams, year and week. No media is downloaded, modified or re-hosted.

The API `GET /schedule/highlights?season=2026&week=15&away_team=NE&home_team=KC` serves only official-channel, public recap metadata with a strict title-match and a verified video ID. A shared, single-flight rolling upload catalog checks at most six playlist pages and up to six metadata batches every 30 minutes per worker. Error backoff keeps the feed non-blocking; older or missing highlights have an official-channel search link. No scores, forecast models, accounts or histories change.

Set the YouTube Data API v3 credential as a **server-side Heroku config var** `YOUTUBE_API_KEY`, restricted to the YouTube Data API v3. Never put it in Vite, Git, a client URL or build logs. The backend uses an API-key header. Week 15 metadata seeded from verified official uploads expires seven days after capture; this allows a safe fallback while the secret configuration is pending. The feed reports `ready` when an authenticated refresh succeeded. Do not claim live automatic refresh if it reports `cached` or `link_only`.

Tests: `python -m pytest backend/tests/test_highlights.py -q`; `cd frontend && npm test -- --run && npm run build`. Production smoke: request a finished Week 15 matchup; verify exact teams/week, official video link and a matching live release marker. Upcoming games must not render a highlight panel.
