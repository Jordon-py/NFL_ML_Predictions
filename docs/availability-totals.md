# Game-day comparisons for NFL Predict

Production continues to use matchup-v5. The [comparison workflow](../.github/workflows/availability-totals.yml) has read-only repository permissions. It creates an Actions artifact and a run summary. It cannot publish a model. The Sunday weekly trainer, user history and earlier forecast archives stay separate.

## The four forecasts

Each comparison uses the same schedule snapshot, released team history, projected quarterbacks and available prices. The reference uses the pinned v5 model and the archived preseason component when available. These offline forecasts may differ from a live request made at another time.

- **v5** applies the current model without either adjustment.
- **W1** fits a regularized correction to earlier total errors after the historical retrieval adjustment. Inputs are combined rest and whether the week is 13 or later. The change is limited to two points, split equally between teams. The margin and winner probability stay fixed.
- **W2** fits a nonnegative Ridge model to earlier team scoring errors. Missing offensive players lower the team's estimate. Missing defenders raise the opposing estimate. A separate coefficient applies only if the projected quarterback's GSIS identifier matches a quarterback listed as Out. An already-projected replacement incurs no second deduction. Doubtful and Questionable are recorded for projected quarterbacks and carry no confirmed absence deduction. Each team's change is capped at 2.5 points. The revised margin uses v5's effective log-odds per point.
- **Combined** applies both corrections. Each variant moves the interval with the total. Interval widths remain those from v5.

The comparison freezes coefficients at 22:00 UTC on December 28, 2026. Applying the 24-hour result delay left 1,899 earlier errors for W1 and 1,394 matching games with reports for W2. The schedule keeps updating while the fitted adjustments stay constant.

## Validation and limits

The [five chronological folds](availability-totals-validation.json) cover 1,062 games. The reference reproduces the published v5 total MAE. The combined version reduced total MAE from 10.219 to 10.197 and close-game total MAE from 10.502 to 10.480. Winner accuracy stayed at 68.27%. The week-block bootstrap interval for the change in total MAE spans zero. The latest 31-game fold worsened from 9.008 to 9.031. These exploratory results helped select the model and do not establish an accuracy gain.

The [nflverse injury dictionary](https://nflreadr.nflverse.com/articles/dictionary_injuries.html) documents the missing modification timestamp from 2025 onward. The 2020–24 reconstruction uses only matching reports timestamped within seven days before kickoff and available by the one-hour cutoff. A modification timestamp approximates availability. It does not prove when the file first became public. W2 has paired coverage for 561 historical test games in 2023–24. In 2025–26 the historical W2 output falls back to v5. Prospective runs record actual feed receipt time, identify both teams by season and week, and save aggregate counts and projected QB designations without medical details. Missing or ambiguous data disables the adjustment.

## Reading a run

The first eligible capture per game is retained. Runs target 7:17 am and 2:17 pm Pacific Thursday through Monday, plus 2:13 am Sunday. The window is more than one hour and at most seven hours before kickoff. GitHub scheduling delays can cause missed captures. A monthly offseason run carries the archive forward. No historical game is backfilled.

The artifact contains the four predictions in archive.jsonl, the fitted coefficients in challenger.json and coverage and grading in report.json. Forecasts are graded after 24 hours using the existing independent ESPN and nflverse final checks. The job stops for revised fixtures, incompatible forecasts or changed archives. A failed or expired prior archive requires review. The first review milestone is 100 graded games, 35 close matchups and six distinct weeks. Check the report-covered subset, close games, total and team MAE, probability error and interval coverage before any separate release decision. The milestone never triggers deployment.

## Reproduce

Use Python 3.12 and backend/research/forward_lab/requirements.txt. To recreate historical results, extract NFL_Predict_v4_Evidence.zip into the parent directory and place nflverse injuries_2020.csv through injuries_2024.csv under ../injuries. Source digests are in the validation file. Choose new output directories.

```bash
python -m backend.research.availability.replay ../lab ../injuries ../historical
python -m backend.research.availability.collect --output ../first
python -m backend.research.availability.collect --previous ../first --output ../second
python -m pytest backend/tests/test_availability_totals.py -q
```
