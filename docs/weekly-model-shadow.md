# Weekly model retraining and shadow artifacts

The repository's Scheduled Retrain workflow runs Sunday at 10:00 p.m.
`America/Los_Angeles` (same local time through DST). GitHub may start it later
than the scheduled minute. It also runs when its inputs change on master and
can be dispatched manually in Actions. It doesn't need Heroku or Vercel secrets.

Each run fetches a fresh nflverse snapshot, requires an exact pregame feature
timestamp and a 24-hour outcome lag, and fits the Week 3 challengers: a
regularized winner logistic regression and separate total/margin estimates
(60% Ridge, 40% HGB). The last eight completed kickoff weeks are tested as
chronological refits; these results are retrospective, not prospective
verification. Same-day games inside the lag are not training labels yet;
the same applies to Monday games not yet played. The capture covers eligible
games in the next seven days as they appear in that source, with no attempt
to revise predictions after kickoff. It uses the time the job actually runs.

A successful job uploads a versioned, 90-day Actions artifact containing a
reloaded/smoke-tested model, the dataset manifest, rolling validation metrics,
and timestamped predictions for future games only. Download via **Actions →
Scheduled Retrain → run → Artifacts**. The validation report is not a
production model promotion gate by itself. The app keeps serving its current
verified bundle; checkout, training, and uploads cannot write to production
or to the two existing shadow locks. No historical user records are read.

## Release and rollback

Promote winner and score models independently only after a paired live-shadow
review with timestamp parity and after an explicit model release decision.
Particularly, don't interpret better all-game totals as better close-game
totals. Treat the winner model as the lead candidate. Validate live feature
transport and a last-known-good fallback before serving a challenger.

Disable **Scheduled Retrain** from its Actions menu if updates should pause, or
revert this workflow commit to restore the previous schedule. A failed weekly
run has no production model to roll back; check the source fetch and schema
errors, then rerun. The separate Vercel UI release can be rolled back by its
previous READY production deployment.
