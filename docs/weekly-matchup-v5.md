# Weekly matchup-v5 shadow retraining

Scheduled Sundays at 10 PM America/Los_Angeles. GitHub can delay scheduled jobs.
The weekly workflow uses the **same v5 fit and projection functions** as the December 28 release.
The compact immutable seed and existing historical training table reproduce its 4,602-game fit and 1,900 forward-error rows. All seed files are checksum-pinned.
Each new training result must match the nflverse and ESPN event ID, teams, kickoff, completed status and scores. Weekly fitting and team-state updates wait at least 24 hours after kickoff; consequently the first weekly candidate may temporarily contain fewer rows than the partial-week release, which allowed verified fresh finals.

The job saves an isolated portable JSON candidate, report, verified new final ledger and prospective forecasts in the Actions artifact. It captures only fixtures with at least one hour of lead time. Future inputs and a fixed v5 reference are identical for each comparison; archived 2026 preseason predictions are used where available, otherwise no legacy input is injected. Reference forecasts are same-input offline projections, not claims about previously issued live predictions. No historical target-game lines or actual starters are substituted. Historic correction data stays frozen; new correction/calibration rows require the earlier candidate's actual saved pregame projections. The first capture for each game is carried forward from successful master artifacts; old locks are never modified.

Validation reports winner accuracy, Brier, log loss, team/margin/total MAE, close total MAE and interval coverage/width on matured prospective captures. An empty validation cohort is explicitly reported. It is not evidence of improved accuracy. The existing v5 retrospective comparison remains in docs/matchup-v5-validation.json.

The workflow has contents/actions read only, no deployment credentials, never writes backend/models, never changes live forecasts or profiles, and never promotes a candidate. A candidate requires a separate reviewed release, appropriate untouched-game evidence and the normal production artifact validation to be promoted. The previous legacy research trainer remains available for reproducibility.

For a one-off isolated run, use the pinned forward-lab requirements and `python -m backend.scripts.train_weekly_v5 --output /tmp/new-candidate`. To carry forward genuine prior observations add `--previous /path/to/capture_archive.csv`. A failing feed/identity/score/checksum or archive check fails the job instead of publishing a partially verified candidate.
