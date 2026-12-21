# Matchup scoring for 2026 onward

The original production bundle stays in place. The server runs the same scoring code for an individual pick, a local profile preview and a weekly ranking. Forecasts already saved in a browser keep their original values.

## What changed

1. Update team offense, points allowed and Elo from completed games. Two rates capture recent and longer-term form. Each update compares a team with the strength of its opponent before that game. The ratings shrink toward the league average in the offseason. A game's result cannot enter the ratings until 24 hours after kickoff. Team form stops at the earlier of the snapshot time and one hour before the target kickoff.
2. Estimate total points and home margin separately with standardized Ridge regression. The total uses the combined strengths, while the margin uses the differences. The two models fit 4,363 games from 2010 through 2025, with older seasons discounted. The training code exports the linear coefficients to JSON. The service does no training during a request.
3. Estimate the share of a model residual explained by the pregame total or spread. Fit this on 2,227 predictions from annual forward splits across 2018–2025. The new model keeps at least 30% of its estimate for each target. The deployed blend uses 15% original output and 85% of the new estimate, so a valid current line contributes at most 59.5% overall. With no usable line, that target uses 85% new team form and 15% original output. The existing bundle may itself use older market information. A logistic calibration translates the final margin into home win probability. The blended forecast has no forced one-point minimum and no fixed band for game totals.

## Historical checks

The 2026 replay covered 222 games over 15 weeks using a snapshot cutoff of December 20, 2026 at 9:30 p.m. Pacific. Two ties are excluded from winner metrics. The comparison uses the same game IDs and the original runtime. The original source matched its live scoring summaries to their displayed precision for 240 fixtures across Weeks 1–16. The archived feed provides the latest pregame lines, which may be closer to kickoff than a user's prediction. A past replay cannot establish the accuracy of a forecast placed days in advance.

| Metric | Original | Without updated lines | Full blend |
|---|---:|---:|---:|
| Team points MAE | 7.94 | 7.58 | 7.37 |
| Total points MAE | 11.36 | 11.11 | 10.64 |
| Margin MAE | 10.62 | 9.62 | 9.42 |
| Brier score | 0.271 | 0.214 | 0.210 |
| Correct winner | 51.4% | 63.6% | 68.2% |
| Team scores rounded to 22 or 23 | 40.5% | 26.1% | 23.2% |
| Totals within 40–50 inclusive | 93.2% | 95.5% | 85.6% |

Resampling whole weeks gives an estimated 95% interval of 0.28–0.84 points for the reduction in team MAE. This interval reflects sampling variability within this replay. It cannot resolve historical line timing or future season changes. In the 83 games with an absolute spread of at most three, total MAE was 12.49 for the original and 11.85 for the blend. The team-form variant alone reached 12.59 in that subset.

## Reproduce

Use the project requirements and a local nflverse nfldata games.csv snapshot. The exact schedule SHA-256 and full metrics are in [the validation record](matchup-validation.json). The public schedule is revised over time. The fit command below writes a comparison artifact outside the tracked model directory.

```bash
python -m backend.scripts.fit_matchup_scores games.csv --out /tmp/matchup_scores.json
python -m backend.scripts.evaluate_matchup_scores games.csv --season 2026 --as-of 2026-12-21T05:30:00Z
python -m pytest backend/tests -q
```

## Operations

A live pick using this blend has a prediction source ending in `+matchup-v1`. Check `explanation_fields.matchup` for the feature cutoff, current-season game counts and actual shares used. The existing dataset metadata and training dashboard refer to the original bundle. The model score remains independent of commentary.

The worker reuses the public score feed on a 15-minute refresh interval. On a feed error it retries after 60 seconds and retains the last good matchup table for at most six hours. Without a valid row it uses the original bundle. To roll back, set `NFL_MATCHUP_SCORES=0` and restart the server. No changes to the model pipelines, history database or weekly shadow training are required.
