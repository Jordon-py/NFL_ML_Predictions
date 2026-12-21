# Matchup scoring for 2026 onward

The preview, saved-pick and weekly routes share the same total and margin models. The new release is `matchup-v2`. The original scikit-learn pipelines remain available for preseason estimates and for fallback. Existing saved picks keep their original numbers.

## Pregame dataset

The [frozen table](../backend/data/datasets/matchup_v2_2010_2025.csv.gz) contains 4,363 completed games from 2010–2025, with ratings initialized from 2006 onward. The schedule replay is shared between training and serving. For each target, it stops at the earlier of the snapshot time and one hour before kickoff. A previous result and its associated pregame context enter history only after a 24-hour delay.

In addition to scoring form, Elo and rest, each team has a scoring environment rating and a relative strength rating. For a completed game, compare its historical pregame total with the league reference plus both teams' ratings. Each team receives 30% of the difference. Compare the historical spread with home advantage plus the home team's rating minus the visitor's. Move those two ratings in opposite directions by 30% of the difference. This accounts for the strength of the opponent in a prior game. Ratings keep 55% of their value over each offseason. Missing references skip the relevant update.

The new inputs are the sum of the two scoring ratings and the difference in strength. The current game's reference lines are kept separate from these features. They are optional at prediction time. Removing the current lines leaves earlier games' context in the ratings.

## Training and serving

For each target, fit two recency-weighted Ridge regressions. One predicts the result directly, the other predicts the error of the opponent-adjusted prior. The latter shrinks the model toward the prior, so regularization retains differences between teams. Both use a six-season half-life and standardized features. The penalty of 1,500 was selected in historical development comparisons.

Each season from 2018 to 2025 is predicted using earlier seasons. The prior weight for a fold is learned only from the completed preceding folds. A bounded least-squares fit on the 2,227 forward predictions sets the final weight separately for total and margin. The two regressions collapse into one coefficient vector per target. A separate logistic fit converts projected margin to home win probability and excludes ties. The training process fits no coefficients on 2026 outcomes.

The preseason pipelines start with a 15% weight. With each additional fully observed game for both teams, 70% of that weight remains, matching the update rate of the team ratings. The learned team model receives the difference. The direct current line contribution stays capped at 59.5% per target. Missing lines give their weight to the team model. There is no forced score spread or target band.

## Evidence and limits

The [paired replay](matchup-validation.json) uses the same frozen original pipelines and schedule snapshot for all variants. The 2026 sample has 223 completed games over 15 weeks, with two ties excluded from winner metrics. The dataset-only comparison uses the new features with the previous training and blending rules.

| Metric | Previous release | Dataset only | Both changes |
|---|---:|---:|---:|
| Team points MAE | 7.349 | 7.342 | 7.333 |
| Total points MAE | 10.616 | 10.605 | 10.608 |
| Winning margin MAE | 9.402 | 9.388 | 9.338 |
| Brier score | 0.2101 | 0.2099 | 0.2090 |
| Correct winners out of 221 | 150 | 151 | 150 |
| Team scores rounded to 22 or 23 | 23.3% | 23.5% | 21.1% |
| Totals within 40–50 inclusive | 85.7% | 80.7% | 75.3% |

The combined model had the lowest team and margin errors and Brier score. The dataset-only variant had one more correct winner and slightly lower total error. With current-game reference lines withheld from the matchup models, team MAE changed from 7.563 to 7.519 and winners from 140 to 144. The original pipeline may still contain historical market information.

The 95% interval from resampling kickoff weeks for the team MAE difference spans −0.058 to +0.025 points. This is a small, uncertain gain. Candidate variants were reviewed on this same season, and archived lines can reflect later pregame information than a user saw. A separate 1,960-game development check for 2019–2025 omitted the original pipelines and current lines to avoid evaluating those pipelines on their training games. Team MAE fell from 7.496 to 7.438, with gains in five of seven seasons.

[Week 16 forecasts](matchup-week16.json) freeze both versions before kickoff on the same inputs. Score these 16 paired forecasts against final results without regenerating them. The frequency of 22 or 23 increased from 11 to 13 of the 32 Week 16 team projections. Accuracy takes priority over forcing variety.

## Reproduction and rollback

Run from the repository root with the pinned dependencies. The first command uses the frozen dataset. The others require the nflverse nfldata games.csv snapshot identified by the schedule digest in the validation record. The live source changes over time.

```bash
python -m backend.scripts.fit_matchup_scores backend/data/datasets/matchup_v2_2010_2025.csv.gz --from-table --out /tmp/refit.json
python -m backend.scripts.fit_matchup_scores games.csv --dataset-out /tmp/training.csv.gz --out /tmp/from-games.json
python -m backend.scripts.evaluate_matchup_scores games.csv --season 2026 --as-of 2026-12-21T19:51:00Z
python -m pytest backend/tests -q
```

Check the response's `prediction_source` suffix and `explanation_fields.matchup` for the actual model, rating depth, cutoff and weights. The original bundle's metadata still describes those original pipelines. A worker shares the validated schedule snapshot and retries after feed errors. Without prior reference history the service uses the preserved v1 matchup coefficients. Without a valid matchup row the service falls back to the original pipelines. To select the previous matchup model set `NFL_MATCHUP_SCORES=v1` and restart. Setting it to `0` bypasses both matchup releases.
