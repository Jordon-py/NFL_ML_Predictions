-- Apply once as the owner of nfl_profiles and nfl_picks, after personal_scores.sql.
-- No profile is an administrator until an operator grants access out of band.
BEGIN;
CREATE SCHEMA nfl_private;
REVOKE ALL ON SCHEMA nfl_private FROM PUBLIC, anonymous, authenticated;

CREATE TABLE nfl_private.admins (
  owner text PRIMARY KEY REFERENCES public.nfl_profiles(owner) ON DELETE CASCADE
);

-- Only the most recent UTC day per account and feature, never a browsing log.
CREATE TABLE nfl_private.reach (
  owner text NOT NULL REFERENCES public.nfl_profiles(owner) ON DELETE CASCADE,
  feature text NOT NULL CHECK (feature IN ('predictions','history','overview','account','highlights')),
  seen date NOT NULL,
  PRIMARY KEY (owner, feature)
);
CREATE INDEX nfl_reach_seen ON nfl_private.reach(seen);
CREATE TABLE nfl_private.collection_start (
  singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
  started date NOT NULL
);
REVOKE ALL ON ALL TABLES IN SCHEMA nfl_private FROM PUBLIC, anonymous, authenticated;

CREATE FUNCTION public.nfl_is_admin() RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  SELECT EXISTS (SELECT FROM nfl_private.admins WHERE owner = auth.user_id())
$$;

CREATE FUNCTION public.nfl_record_feature(feature_name text) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  caller text := auth.user_id();
  today date := (statement_timestamp() AT TIME ZONE 'UTC')::date;
BEGIN
  IF caller IS NULL OR NOT EXISTS (SELECT FROM public.nfl_profiles WHERE owner = caller) THEN
    RAISE EXCEPTION 'Cloud profile required' USING ERRCODE='42501';
  END IF;
  INSERT INTO nfl_private.reach AS r (owner, feature, seen) VALUES (caller, feature_name, today)
    ON CONFLICT (owner, feature) DO UPDATE SET seen = excluded.seen WHERE r.seen < excluded.seen;
  IF FOUND THEN
    INSERT INTO nfl_private.collection_start(started) VALUES (today) ON CONFLICT DO NOTHING;
    DELETE FROM nfl_private.reach WHERE seen < today - 29;
  END IF;
END $$;

CREATE FUNCTION public.nfl_admin_activity(window_days integer) RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  as_of timestamptz := statement_timestamp();
  today date := (as_of AT TIME ZONE 'UTC')::date;
  first_day date;
BEGIN
  IF NOT public.nfl_is_admin() THEN
    RAISE EXCEPTION 'Admin access required' USING ERRCODE='42501';
  END IF;
  IF window_days IS NULL OR window_days NOT IN (7, 30) THEN
    RAISE EXCEPTION 'Unsupported window' USING ERRCODE='22023';
  END IF;
  first_day := today - (window_days - 1);

  RETURN (
    WITH saves AS (
      SELECT owner, game, kind, (saved_at AT TIME ZONE 'UTC')::date AS day,
             pick_home IS NOT NULL AND pick_away IS NOT NULL AS picked
      FROM public.nfl_picks
      WHERE saved_at >= (first_day::timestamp AT TIME ZONE 'UTC') AND saved_at <= as_of
    ), fans AS (
      SELECT owner, count(DISTINCT day) AS active_days FROM saves GROUP BY owner
    ), daily AS (
      SELECT first_day + i AS day, count(DISTINCT owner) AS fans,
             count(*) FILTER (WHERE kind = 'pregame') AS pregame,
             count(*) FILTER (WHERE kind = 'replay') AS replays
      FROM generate_series(0, window_days - 1) AS d(i)
      LEFT JOIN saves ON saves.day = first_day + i GROUP BY i
    ), leaders AS (
      SELECT game, count(DISTINCT owner) AS fans, count(*) AS saves
      FROM saves GROUP BY game ORDER BY fans DESC, saves DESC, game LIMIT 5
    ), reach AS (
      SELECT feature, count(*) AS fans FROM nfl_private.reach
      WHERE seen BETWEEN first_day AND today GROUP BY feature
    )
    SELECT jsonb_build_object(
      'asOf', as_of,
      'profiles', (SELECT count(*) FROM public.nfl_profiles),
      'forecasters', (SELECT count(*) FROM fans),
      'repeat', (SELECT count(*) FROM fans WHERE active_days >= 2),
      'pregame', count(*) FILTER (WHERE kind = 'pregame'),
      'replays', count(*) FILTER (WHERE kind = 'replay'),
      'picks', count(*) FILTER (WHERE kind = 'pregame' AND picked),
      'daily', (SELECT jsonb_agg(daily ORDER BY day) FROM daily),
      'matchups', coalesce((SELECT jsonb_agg(leaders ORDER BY fans DESC, saves DESC, game) FROM leaders), '[]'::jsonb),
      'started', (SELECT started FROM nfl_private.collection_start),
      'reach', coalesce((SELECT jsonb_object_agg(feature, fans) FROM reach), '{}'::jsonb)
    ) FROM saves
  );
END $$;

REVOKE ALL ON FUNCTION public.nfl_is_admin(), public.nfl_record_feature(text),
  public.nfl_admin_activity(integer) FROM PUBLIC, anonymous, authenticated;
GRANT EXECUTE ON FUNCTION public.nfl_is_admin(), public.nfl_record_feature(text),
  public.nfl_admin_activity(integer) TO authenticated;
NOTIFY pgrst, 'reload schema';
COMMIT;
