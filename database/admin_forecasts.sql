-- Apply after admin_activity.sql. Only expose model values, never individual picks.
BEGIN;
CREATE FUNCTION public.nfl_admin_forecasts() RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
  IF NOT public.nfl_is_admin() THEN
    RAISE EXCEPTION 'Admin access required' USING ERRCODE='42501';
  END IF;
  RETURN (
    WITH latest AS (
      SELECT DISTINCT ON (game) game, snapshot
      FROM public.nfl_picks
      WHERE kind = 'pregame'
        AND game = concat_ws('-', snapshot->>'season', snapshot->>'week',
          snapshot->>'home_team', snapshot->>'away_team')
        AND snapshot->>'final_home_score' IS NULL AND snapshot->>'final_away_score' IS NULL
        AND CASE WHEN pg_input_is_valid(snapshot->>'kickoff', 'timestamptz')
          THEN saved_at < (snapshot->>'kickoff')::timestamptz ELSE false END
        AND snapshot->'home_score' BETWEEN '0'::jsonb AND '999'::jsonb
        AND snapshot->'away_score' BETWEEN '0'::jsonb AND '999'::jsonb
        AND snapshot->'home_win_probability' BETWEEN '0'::jsonb AND '1'::jsonb
        AND snapshot->'away_win_probability' BETWEEN '0'::jsonb AND '1'::jsonb
      ORDER BY game, saved_at DESC, owner
    )
    SELECT coalesce(jsonb_agg(jsonb_build_object(
      'game', game,
      'home', snapshot->'home_score', 'away', snapshot->'away_score',
      'homeChance', snapshot->'home_win_probability', 'awayChance', snapshot->'away_win_probability'
    ) ORDER BY game), '[]'::jsonb) FROM latest
  );
END $$;
REVOKE ALL ON FUNCTION public.nfl_admin_forecasts() FROM PUBLIC, anonymous, authenticated;
GRANT EXECUTE ON FUNCTION public.nfl_admin_forecasts() TO authenticated;
NOTIFY pgrst, 'reload schema';
COMMIT;
