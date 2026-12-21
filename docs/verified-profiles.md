# Verified NFL Predict profiles

The live app previously accepted a local passphrase without checking identity. This branch stages a managed, passwordless account flow using Supabase Auth and private PostgreSQL records. It does not migrate old unverified history or change the prediction engine.

## Preview setup and rollout gate

1. Create or select a **preview Supabase project**. Apply `supabase/migrations/202612210001_private_profiles.sql` to that project's database. The migration uses database row-level security based on `auth.uid()`, has no service-role key on the client, and provides no public read grants.
2. Enable email signup/sign-in. In Auth email templates, include the OTP `{{ .Token }}` for the passwordless sign-in template. Configure a sender for test users, allowed URLs, OTP expiry and abuse limits. Never share mailbox codes in team chat.
3. Set three **preview** Vite variables: `VITE_VERIFIED_PROFILES=true`, `VITE_SUPABASE_URL`, and `VITE_SUPABASE_PUBLISHABLE_KEY`. Only the browser publishable key goes in Vite; do not use the Supabase service-role or secret key.
4. Point that preview's `VITE_API_BASE_URL` to a staging API running this branch and allow the preview origin. `POST /forecast` uses the existing numerical engine but **does not write prediction history**. The frontend sends only matchup fields to this endpoint, not Supabase identity or email. Postgres stores only selected forecast fields. Each account keeps the first saved forecast per matchup, which protects earlier records from later replays.
5. Verify email delivery, expiration, login and sign-out on two devices, profile edits and restored predictions, and test failures. The frontend policy tests and embedded-PostgreSQL tests are not proof of real email delivery. In verified mode, final-score reconciliation is not yet connected to the new store. Do not enable a production migration until account setup and its effect on old history and score reconciliation have been reviewed.
6. Only during a coordinated release, consider API setting `VERIFIED_PROFILES_ONLY=true` to retire the old self-declared history routes. This setting does **not** delete legacy records. Never roll old unverified history into the new account automatically.

When the feature flag is disabled the UI stays in the transparently labeled local mode. If it is enabled without credentials the account entry point shows an unavailable state; it does not silently downgrade to local sign-in. Rollback: restore the previous Vercel deployment and API release/config. Retain the new PostgreSQL data.

## Test commands

- Frontend: `cd frontend && npm ci && npm test -- --run && npm run build`
- Backend: `python -m pytest -q backend/tests/test_verified_forecast_route.py`
- Database isolation: install `@electric-sql/pglite` in a throwaway node environment, set `PGLITE_ENTRY` to its `dist/index.js`, and run `node scripts/test_profile_policies.mjs`. Anonymous access, two owners, attempted cross-owner reads/writes and duplicate saves are checked. Use a real Supabase staging environment to validate the complete auth flow before activation.

References: [Supabase passwordless email](https://supabase.com/docs/guides/auth/auth-email-passwordless), [Supabase row-level security](https://supabase.com/docs/guides/database/postgres/row-level-security).
