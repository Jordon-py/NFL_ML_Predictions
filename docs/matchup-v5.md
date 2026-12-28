# NFL Predict · December 28 release

The production matchup layer was refit on 4,602 games from 2010 onward, including 239 in 2026. The cutoff was 16:01 UTC on December 28. All 16 Week 15 games and 15 Week 16 games were added. The most recent final was Jacksonville at Dallas. Giants at Lions was still scheduled. The team-strength update still waits 24 hours, even when both feeds confirm a training label earlier. Earlier forecast locks, the preseason joblib fallback and the weekly shadow job are unchanged.

## Changes

| Layer | Finding | Change |
| --- | --- | --- |
| Prediction | A cached pregame snapshot could cross the cutoff. Older fallback paths could use late lines. | Expire predictions at the boundary, strip late inputs on every path and disallow v5 for games whose prediction window predates the fit. |
| Prediction | The old interval endpoints ignored the final score adjustment and used a single width. | Estimate 10th and 90th percentiles after historical corrections. Shrink by sample size and interpolate on team volatility around the corrected total. |
| Dataset | The old release froze Week 14 and the schedule alone lacks a final flag. | Verify both scores, event ID, kickoff and team identities against ESPN, retaining a separate final ledger. |
| Dataset | The features captured average form but lacked recent scoring volatility. | Track each team's exponentially weighted absolute total surprise after accounting for the opponent. Bound extreme updates and shrink toward league scale each offseason. |
| Training | A few large misses can move the least-squares margin blend. | Fit a penalized Huber blend on dated pregame margin gaps. Keep least squares for totals, where the Huber trial increased pooled error. |
| Training | A single slope fitted on a different mixture was reused when the spread was absent. | Fit separate logistic slopes on forward projections with a spread and on the team component, then refit contextual temperature. Exclude ties only for winner calibration. |

The prior archive supplies dated pregame features and 1,869 forward projections. Replay the frozen Week 14 parent on the 31 new games for 1,900 error observations. All Week 15 pregame prices were missing, so those observations use team inputs. No closing-price substitution. The legacy forecast enters only for 2026, at its original decaying weight. The production blend still relies heavily on timely lines when available.

## Validation

See [fold metrics](matchup-v5-validation.json). These are retrospective comparisons using expanding historical seasons 2023–25, a Week 2 fit for 2026 Weeks 3–14 and a Week 14 fit for Weeks 15–16. The last split is reconstructed from archived inputs. No backtest forecasts were written to user history. The pooled comparisons informed model selection and are exploratory. The difference is one additional correct winner in 1,059 decisive games. Team and total errors are practically unchanged. Fresh prospective grading is still needed.

## Reproduce

Use Python 3.12 and the pinned packages in backend/research/forward_lab/requirements.txt. Extract the original NFL_Predict_v4_Evidence.zip so the lab directory contains data and output/out_of_fold.csv. From the repository root run

```bash
python -m backend.research.forward_lab.verified ../lab ../fresh-run
python -m pytest backend/tests -q
```

To recheck the ledger, add `--refresh ../feeds` with the original nflverse games.csv and ESPN scoreboard JSON named espn15.json and espn16.json. The scoreboard query uses dates=2026, seasontype=2, the respective week, and limit=100. This is a frozen release. A later snapshot with additional finals must be reviewed as a new release. The previous serving layer remains selectable with NFL_MATCHUP_SCORES=v4. The release verifier checks the bundle digest and all 16 Week 17 sources before that week begins.
