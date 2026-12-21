# Verified NFL Predict profiles (Firebase preview)

This branch replaces the unactivated Supabase preview with Firebase Authentication (Google sign-in) and Cloud Firestore. No Supabase account, database migration, or custom email sender is needed. The app does not collect a Google password. Each verified account owns a display name, favorite team, and saved forecasts under its Firebase UID. Old local accounts and unverified history are not transferred. The numerical models are unchanged.

## Isolated hosted preview

1. In Firebase Console, create a new **NFL Predict Profiles Test** project and register a web app. Use the Spark plan for the preview; Analytics is not required. Enable Google under Authentication > Sign-in method and add the stable preview hostname under Authorized domains. Do not add the production hostname yet.
2. Create Cloud Firestore in Native mode, with locked-down initial rules. Publish the repository's `firestore.rules` only in the test project. The default is deny; profile and forecast access requires the matching UID, Google provider, and a verified email. No service-account credentials go in the frontend.
3. Set `VITE_VERIFIED_PROFILES=true`, `VITE_FIREBASE_API_KEY`, `VITE_FIREBASE_AUTH_DOMAIN`, `VITE_FIREBASE_PROJECT_ID`, and `VITE_FIREBASE_APP_ID` for the preview branch only. Use the Firebase **Web app config**, not private keys. Sign-in uses the standard Google popup; test in Safari and Chrome, and instruct users with disabled popups to allow them or use their ordinary browser.
4. Set the preview's `VITE_API_BASE_URL` to a staged instance running this branch with a CORS allowlist for the preview host. It must implement `POST /forecast`, which scores without writing legacy history. The prediction backend receives matchup fields, not Firebase credentials or email. Existing production model weights remain in use; no training changes.
5. On the preview, sign in using two real test accounts, verify distinct profiles and saved history after sign-out and across devices, and check browser popup handling and backend availability. Saved predictions are first-write-only until the owner clears history. They are a personal record, not a tamper-evident leaderboard. Verify final-score reconciliation separately; it is not yet connected to private history.
6. Leave both production deployments unchanged until authorized and tested. In a coordinated rollout, the existing API flag `VERIFIED_PROFILES_ONLY=true` can retire the old self-declared history routes without deleting records. Rollback means restoring the prior frontend deployment and API release/settings; retain Firebase data.

Without the feature flag the existing, clearly labeled device-only mode remains. With the flag but missing any Firebase configuration the app fails closed to a not-configured preview message.

## Tests

- Frontend: `cd frontend && npm ci && npm test -- --run && npm run build`
- Rules: with Java and the Firebase CLI available, run from the root: `firebase emulators:exec --project demo-nfl-profiles --only firestore "node frontend/testFirestoreProfiles.mjs"`
- Backend: `python -m pytest -q backend/tests/test_verified_forecast_route.py`

References: [Google sign-in](https://firebase.google.com/docs/auth/web/google-signin), [Firestore rules testing](https://firebase.google.com/docs/firestore/security/test-rules-emulator).
