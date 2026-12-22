-- Apply once after neon_accounts.sql. Keep the original forecast immutable.
ALTER TABLE public.nfl_picks
  ADD COLUMN pick_away smallint,
  ADD COLUMN pick_home smallint,
  ADD CONSTRAINT nfl_personal_pair CHECK (
    (pick_away IS NULL AND pick_home IS NULL) OR
    (kind = 'pregame' AND pick_away IS NOT NULL AND pick_home IS NOT NULL
     AND pick_away BETWEEN 0 AND 999 AND pick_home BETWEEN 0 AND 999)
  );
GRANT UPDATE (pick_away, pick_home) ON public.nfl_picks TO authenticated;
-- The existing private_picks owner policy still applies. Legacy rows have no kickoff.
CREATE POLICY nfl_pick_window ON public.nfl_picks AS RESTRICTIVE FOR UPDATE TO authenticated
  USING (kind = 'pregame' AND (NOT (snapshot ? 'kickoff')
         OR (snapshot->>'kickoff')::timestamptz > statement_timestamp()))
  WITH CHECK (kind = 'pregame');
NOTIFY pgrst, 'reload schema';
