# NFL Predict | Forward validation

This directory is isolated from the API, production bundles, deployment workflows and existing prediction locks. The paired input archive and fitted experiments are kept separately. The base code is commit `dc4ceb707bece0bc19be984ef5087cc24e72eeb3`. Use Python 3.12. The study used 3.12.16 on Linux.

## Reproduce the study

Extract the supplied validation archive to a folder named `lab` next to the repository. Run these commands from the repository root in Bash, including WSL. Each training run requires an empty destination. The reference results in `lab/output` stay intact.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/research/forward_lab/requirements.txt
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
module=backend.research.forward_lab
python -m "$module.train" ../lab/data ../new-run
python -m "$module.evaluate" ../new-run
python -m "$module.checks" ../lab/data ../new-run
NFL_LAB_ROOT="$(realpath ../lab)" python -m pytest -q backend/research/forward_lab/test_forward.py
```

Use only trusted joblib files. Inspect the hashes in the supplied manifest before opening saved objects. Fresh fits use the checked-in production source and the frozen input data. Retraining produces a new run timestamp and can vary at floating-point precision across platforms. Never substitute a refit for a recorded pregame forecast.

The paired offline base scores in `data/legacy.csv` are enough for the experiment. To independently rebuild that input, install the backend dependencies and use the project's trusted production bundle. Copy `data/games.csv` into a separate empty folder and run `python -m backend.research.forward_lab.replay_base /path/to/that/folder`. This uses the legacy summary route in process, with the matchup layer and prediction cache bypassed. It never requests a live pick.

## Data and time rules

* The 2010–25 table has 4,363 games. Both the repository table and a fresh schedule replay from 2006 reproduce the SHA-256 recorded by the deployed matchup-v2 bundle. The 2026 input is nflverse/nfldata commit `a5b916736fd5b8d3b7adfe7e09f8ee45bf1c8a33`. Schedule and official NFL score snapshots cover 223 finals. They are retrospective. The NFL source links are in the verification table.
* Each game uses the earlier of the extract timestamp or kickoff minus one hour. Ratings advance only when an earlier kickoff plus 24 hours is strictly earlier than that cutoff. The historical game release time is a conservative assumption. Source revisions cannot be ruled out. Legacy features are from the preseason dataset. Earlier years omit the legacy component to prevent training overlap.
* Target-game lines and projected quarterback IDs come from archived weekly commits available by one hour before the first kickoff. The packets retain commit IDs, header, original rows and timestamps. Source rows for rescheduled or canceled games are joined only if the canonical fixture exists. Inference never reads the current game's final line or actual starter. Historical references of released games can enter training. Missing current lines transfer their share to the team estimate. A separate post-hoc sensitivity changes only the two line inputs using later, still-pregame Sunday snapshots.
* All fold-specific learned transforms use earlier training data. The 2020–22 annual forecasts seed the correction and interval bank. The 2023–25 folds expand yearly, with the full season held out. Through 2026 Week 2, 4,395 games train the matchup refit, of which 2,259 have the 12-feature sports view. The gate and error models remain frozen throughout the 2026 test. Team state can advance with matured results. The Sunday sensitivity and Week 15 partial slate never select coefficients.
* Weeks 3–14 are the full-week replication. Ties count toward scores and intervals. Winner metrics exclude ties. Close matchups use the existing venue-adjusted Elo threshold. Realized score ranges, surprise winners and residual clusters are diagnostic labels only.

## Design

The production reference uses two recency-weighted Ridge regressions per head (six-season half-life, penalty 1,500), one centered on the historical opponent-adjusted prior. The project learns their mixture with forward errors and scales margin to probability with an intercept-free logistic model. The legacy fraction starts at 15% and decays by 30% per prior game. The maximum current line contribution is 59.5%. A reproduces that algorithm under the prescribed Week 2 cutoff. Deployed keeps the original 2025 coefficients. All interval evaluations add the same empirical procedure to each method using its own prior errors, with A's band offsets used for Deployed.

| Key | What is fitted |
| --- | --- |
| A | Current architecture refitted chronologically |
| B | Forward convex weights for current total and spread, using prior out-of-sample errors. Ridge penalty 1,500 toward the preceding fold's production share. The legacy share is reserved. |
| C | Quarterback continuity. Combine a change from last starter and exponentially weighted disagreement over five prior starters equally. Multiply by 8 / (8 + previous two-year starts). Use the sum and home-minus-away difference to fit separate ridge corrections to earlier team-only forecast errors. Shrink with penalty 40. Missing identifiers add zero correction. |
| D | Three-component diagonal Gaussian mixture on standardized rating environment, log absolute strength gap and log change in form. Each expert predicts a local mean of earlier total and margin errors with 125 zero-error pseudo-observations. Average by soft membership. Scale by one minus normalized membership entropy so an ambiguous matchup reverts to the baseline. |
| E | Apply the learned blend, scale the quarterback correction to the remaining team share, then add the local expert correction. |
| Pool, Reference | Single shrunk residual offset, or pregame spread and total directly with A as backup. |
| Ridge, HGB, Fixed, Adaptive | Existing market-free team models and logistic winner on the same game IDs. Fixed is equal weight. Adaptive uses the existing 12-playing-week half-life and 40-game shrinkage with the weight frozen at each fold cutoff. |
| Weekly, Logistic | Existing 60% Ridge and 40% HGB direct-total and margin shadow. Logistic tests the v2 features plus dated prices for winners and keeps A for points. |

Core features are defined by `backend/services/matchup_scores.py`. The gate's environment is twice the league points-per-team estimate plus the prior total rating. The gap is the absolute prior margin edge including 1.7 points at a non-neutral venue. Change is the absolute difference between the fast and slow offense-plus-defense edges. Cluster names are aligned to training centroids. PCA and Isolation Forest serve diagnostics. A separate Gaussian mixture groups earlier out-of-fold total residuals and absolute margin residuals for retrospective attribution only.

## Reading the evidence

The central 80% range uses the 10th and 90th percentiles of prior signed total errors. The interval score is width plus ten times the distance outside the range. Team MAE averages home and away absolute errors. RMSE pools both teams. ECE is weighted absolute calibration error in ten equal-width bins. Calibration slopes and intercepts are descriptive. They never adjust a prediction. The 10,000 paired bootstrap draws sample complete season-week blocks within each season, preserving game weight. Delta means candidate minus comparator. Positive improvement percent means better. Coverage and width have relative changes without an assigned direction. Confidence intervals condition on these fits and have no multiplicity adjustment.

The frozen Week 16 slate has 16 fixtures. Its release gate calls for 100 unseen games including 35 close and six playing weeks. After all games mature, grade the supplied lock against a verified nflverse schedule using a timezone-aware timestamp and a new output name. The grader rejects a changed lock, missing final, mismatched kickoff or previously used output path.

```bash
python -m backend.research.forward_lab.checks ../lab/data ../lab/output --grade /path/to/games.csv "$AS_OF_UTC" ../week16-grade.csv
```

The pooled expert comparison was motivated by [Jacobs et al.](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf) and [Yao et al.](https://arxiv.org/abs/2101.08954). This is a lower-dimensional empirical implementation. The interval rule follows [Gneiting and Raftery, equation 43](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). No promotion or deployment command is included.

## Week 14 release

The Week 2 experiment and its frozen slate are unchanged. The separately requested Week 14 refit of E is the source of `backend/models/matchup_scores_v3.json`. Use the original data and out-of-fold bank in the validation archive. Run from the repository root, in the environment above.

```bash
python -m backend.research.forward_lab.release ../lab ../new-week14
cmp ../new-week14/matchup_scores_v3.json backend/models/matchup_scores_v3.json
```

The refit requires 4,571 games (208 in 2026), 1,869 prior errors, and strict 24-hour outcome maturity before the first Week 15 cutoff. No Week 15 outcome enters the fit. The 15 available Week 15 results give only a retrospective sensitivity check. The prospective Week 16 lock for this refit has a separate hash. Live schedule updates may change live forecasts. Always score the original file for independent evaluation.

The release uses a checksum-verified portable scorer for new games after Week 14. Its scores, calibrated probability and 80% total interval are computed together. The interval is in `explanation_fields.matchup.total_interval_80` on a prediction. Missing timely prices activate team estimates. Missing QB identities contribute zero. Insufficient history, checksum failure or a feed outage can fall back to older models. The release leaves existing saved picks and base pipelines intact.

Verify `GET /status/release`, `GET /status/models` (matchup_scorer), and `GET /schedule/forecasts?season=2026&week=16` (prediction_source). The release marker is `nfl-2026-12-21-w14-v3`. Set `NFL_MATCHUP_SCORES=v2` to return to the prior scorer. Setting it to `0` disables the matchup layer. The rollout is operator-directed. Independent evidence of an accuracy gain is still pending.

## Matchup-v4 follow-up

The combined Week 14 scorer remains the parent. V4 is enabled for eligible matchups starting in 2026 Week 16. The new fit consumes only the 1,869 out-of-fold predictions that passed the earlier outcome lag through Week 14. The existing validation archive and the new release evidence folder must be extracted next to the repository. From the same Python environment as above, use a new destination.

```bash
python -m backend.research.forward_lab.contextual ../lab ../v4/source ../recheck-v4
cmp ../recheck-v4/matchup_scores_v4.json backend/models/matchup_scores_v4.json
```

1. Context-dependent temperature scaling uses the team-only total and the gap between the team-only and blended margin. A logistic loss with an L2 penalty of 60 learns two coefficients from 1,853 prior decisive games with a timely spread. Equal-weight logit pooling with the parent keeps the correction conservative. A missing timely spread preserves the parent probability. Positive scaling preserves the winner.
2. Score retrieval groups earlier total errors by the absolute projected margin in quarter-point cells. A Gaussian kernel with a five-point bandwidth combines the cell sums and counts. A prior of 300 zero-error games shrinks corrections where evidence is thin. Each team gets half the learned adjustment. Predicted margins and the independently evaluated v3 interval endpoints stay unchanged. There are no extra model downloads or inference services.

These are numerical adaptations of [adaptive temperature scaling](https://aclanthology.org/2024.emnlp-main.1007/) and [retrieval-augmented forecasting](https://proceedings.mlr.press/v300/tire26a.html). Neither requires an LLM to rewrite a numeric forecast. See also [Tan et al.](https://papers.neurips.cc/paper_files/paper/2024/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html).

The retrospective study compared each component, a global shift, a global temperature and an unpooled calibration fit. The 2026 Week 2 replication found small improvements in team MAE and Brier. Ten-bin calibration error increased and no picked winners changed. The smaller 2023–25 historical team error came with a slight increase in total MAE. These were exploratory comparisons, and their paired week intervals include no gain. Sunday input sensitivity reuses the same games. Week 15 was examined separately using the frozen Week 14 model before joining all 16 final outcomes. All earlier forecast locks are preserved.

The public model status exposes both digests and the number of supporting observations. A missing v4 artifact falls back to v3. To explicitly restore the prior version, set `NFL_MATCHUP_SCORES=v3`. The existing v2 and base rollback modes remain available. The release verification checks the parent, both contextual models and all 16 Week 16 forecast sources before the opener.
