-- Apply once after engagement.sql. No score or identity cache to invalidate.
BEGIN;
CREATE OR REPLACE FUNCTION public.nfl_admin_competition(final_scores jsonb) RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
  IF NOT public.nfl_is_admin() THEN
    RAISE EXCEPTION 'Admin access required' USING ERRCODE='42501';
  END IF;
  -- First request only the game keys needed for public score lookups.
  IF final_scores IS NULL THEN
    RETURN (SELECT coalesce(jsonb_object_agg(game, needs_time), '{}'::jsonb) FROM (
      SELECT game, bool_or(snapshot->>'kickoff' IS NULL) AS needs_time
      FROM public.nfl_picks WHERE kind='pregame' AND pick_home IS NOT NULL GROUP BY game
    ) games);
  END IF;
  -- Supplied results are transient. Never store a client-supplied outcome.
  RETURN (
    WITH source AS (
      SELECT owner, kind, pick_home, pick_away, saved_at, snapshot,
        final_scores->game AS result,
        coalesce(snapshot->>'kickoff', final_scores->game->>'kickoff') AS kickoff
      FROM public.nfl_picks
    ), graded AS (
      SELECT owner, kind, pick_home,
        CASE WHEN jsonb_typeof(snapshot->'home_score')='number' AND jsonb_typeof(snapshot->'away_score')='number'
          THEN pick_home = floor((snapshot->>'home_score')::numeric + 0.5)
            AND pick_away = floor((snapshot->>'away_score')::numeric + 0.5)
        END AS matched,
        CASE WHEN kind='pregame' AND pick_home IS NOT NULL
          AND jsonb_typeof(snapshot->'home_score')='number'
          AND jsonb_typeof(snapshot->'away_score')='number'
          AND result->>'home' ~ '^[0-9]{1,3}$' AND result->>'away' ~ '^[0-9]{1,3}$'
          AND pg_input_is_valid(kickoff,'timestamptz')
        THEN CASE WHEN saved_at < kickoff::timestamptz AND kickoff::timestamptz < statement_timestamp()
          -- Positive when the fan's combined absolute error is smaller.
          THEN abs(floor((snapshot->>'home_score')::numeric + 0.5) - (result->>'home')::int)
             + abs(floor((snapshot->>'away_score')::numeric + 0.5) - (result->>'away')::int)
             - abs(pick_home - (result->>'home')::int) - abs(pick_away - (result->>'away')::int)
          END END AS edge
      FROM source
    ), totals AS (
      SELECT owner, count(*) AS saves, count(pick_home) AS picks,
        count(*) FILTER (WHERE edge>0) AS wins, count(*) FILTER (WHERE edge<0) AS losses,
        count(*) FILTER (WHERE edge=0) AS draws,
        count(*) FILTER (WHERE edge=0 AND matched) AS identical
      FROM graded GROUP BY owner
    )
    SELECT coalesce(jsonb_agg(jsonb_build_object(
      'name', p.name, 'team', p.favorite_team, 'saves', coalesce(t.saves,0),
      'picks', coalesce(t.picks,0), 'wins', coalesce(t.wins,0),
      'losses', coalesce(t.losses,0), 'draws', coalesce(t.draws,0),
      'identical', coalesce(t.identical,0)
    ) ORDER BY t.picks DESC NULLS LAST, p.name, p.owner), '[]'::jsonb)
    FROM public.nfl_profiles p LEFT JOIN totals t USING (owner)
  );
END $$;
REVOKE ALL ON FUNCTION public.nfl_admin_competition(jsonb) FROM PUBLIC, anonymous, authenticated;
GRANT EXECUTE ON FUNCTION public.nfl_admin_competition(jsonb) TO authenticated;
NOTIFY pgrst, 'reload schema';
COMMIT;
