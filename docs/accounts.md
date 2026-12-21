# Verified accounts and weekly forecasts

## Vercel sample mode

Only preview builds on feature/verified-forecast-accounts load the isolated sample adapter. The Alex and Jordan profiles and fictional results stay in the tab. There is no email, database or live model connection in this mode. To exercise the real flow on staging, configure the backend first, then set NFL_USE_STAGING=true and VITE_API_BASE_URL for that preview and rebuild. Production builds exclude the adapter.

## Run an isolated preview

Use Python 3.12. From the project root, install preview/requirements.txt in a virtual environment. With Node 22, run `npm ci` and `npm run build` inside frontend. Then run `python -m preview.server` from the root and open http://127.0.0.1:8000. The packaged preview already contains the build.

Use a@example.test or b@example.test with the fixture code 123456. Only these two synthetic identities are supported. No email is sent. The server binds to loopback, uses sample games and stores profiles in preview.sqlite. Week 16 contains upcoming fixtures. Choose Week 15 to see ungraded replays. The model, score feed and AI Coach are simulated or offline. Do not host this fixture server.

For a browser check, stop the local server, install Playwright and Chromium using `python -m pip install playwright` and `python -m playwright install chromium`, then run `python -m preview.check_browser`. This starts a separate temporary database. For API tests, run `python -m unittest discover -s backend/tests -p test_private_accounts.py`.

## Configure a staging deployment

1. Use a separate Supabase Auth project with email OTP enabled. Configure the Magic Link email template to include the numeric code using `{{ .Token }}`. Enable sign-ups for first-time users and set provider rate limits. A fresh email code also recovers access. See [Supabase email OTP](https://supabase.com/docs/guides/auth/auth-email-passwordless).
2. Configure the FastAPI environment with SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY, DATABASE_URL for a TLS-protected PostgreSQL database and FORECAST_SIGNING_KEY with at least 32 random bytes. Keep these server-side. Use an account with access to the isolated nfl_private schema. Install the requirements at the repository root. The CI dependency set is backend/requirements.txt.
3. Back up the staging database and run `python -m backend.account_store up`. The migration creates three private tables. It never imports the unverified email-keyed history. Preserve previous ledgers separately, with no automatic email matching.
4. Run the existing FastAPI entry point backend.main:app with the trained bundle. Set the frontend VITE_API_BASE_URL to that staging API before building. Check the allowed origin. Avoid using a production API for staging. No service-role key is needed.
5. Verify real email delivery, session expiry, logout, account switching, two devices, pregame and replay separation, model parity, and persistence after restart on staging. Run `python -m pytest backend/tests -q` and the frontend tests and build. Keep production unchanged until separately approved.

## Behavior

- The email provider confirms the owner. The API issues a random eight-hour bearer session kept in sessionStorage, with only its digest stored server-side. Closing the tab ends local access. Sign out revokes that session. Protect the frontend against script injection and serve it only over HTTPS outside loopback.
- The client requests a forecast and immediately saves the signed snapshot. Retry works for 30 minutes while the card remains open. Saving the same owner, game and category preserves the first snapshot. Clearing history invalidates all previously issued receipts for that account.
- Completed ties, pending games and replays do not enter win rate. A game with no reliable kickoff is ungraded. Scores come from the existing score sync. Refresh Overview for changes from another device.
- Public /predict and /api/predict retain their numerical contract and do not save anything. Only authenticated requests can read or clear history. Private storage outages should be visible as errors.

## Rollback

Restore the previous frontend and API together, blocking legacy email-keyed endpoints from public traffic. Leave the new tables intact. Only after a verified backup and explicit approval to erase new profiles, sessions and saved forecasts, run `python -m backend.account_store down` on the intended database. Restore the backup to recover deleted rows.
