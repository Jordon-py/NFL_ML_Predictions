# Release identity and production smoke check

`GET /status/release` returns the immutable marker built into the app, with the running Heroku slug Git SHA and release version when available. It does not use a branch pointer or mutable configuration to guess a revision. Responses are not cached.

Bump the unique marker in `backend/release_manifest.py` for each source release before merging. The Heroku workflow verifies the checkout's marker and bundled model metadata after deployment. With [Heroku dyno metadata](https://devcenter.heroku.com/articles/dyno-metadata) enabled, optionally pin the slug commit and platform release as additional strict checks. They are not required for marker verification.

```sh
python scripts/verify_production_release.py \
  --backend-url https://your-app.herokuapp.com \
  --expected-id nfl-2026-12-20-r2 \
  --expected-bundle <bundle-version>
```

Add `--expected-sha <full-40-character-git-sha>` and `--expected-release v123` when known. The command retries rollout transitions, uses GETs only, rejects redirects, and checks release identity before and after inspecting model readiness. This is a release/readiness smoke check, not a forecast-quality test.
