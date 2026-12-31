-- Apply once after admin_activity.sql, as the same database owner.
BEGIN;

CREATE TABLE nfl_private.presence (
  browser uuid PRIMARY KEY,
  owner text REFERENCES public.nfl_profiles(owner) ON DELETE CASCADE,
  seen_at timestamptz NOT NULL
);
CREATE INDEX presence_recent ON nfl_private.presence (seen_at);

-- A guest cannot supply an account ID. The authenticated wrapper derives it
-- from the request. A sign-in replaces the guest row for that browser.
CREATE FUNCTION nfl_private.touch_browser(browser_key uuid, fan text) RETURNS void
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  stamp timestamptz := statement_timestamp();
BEGIN
  IF browser_key IS NULL THEN RAISE EXCEPTION 'Browser key required' USING ERRCODE='22023'; END IF;
  DELETE FROM nfl_private.presence WHERE seen_at <= stamp - interval '2 minutes';
  INSERT INTO nfl_private.presence AS p VALUES (browser_key, fan, stamp)
    ON CONFLICT (browser) DO UPDATE SET owner = excluded.owner, seen_at = excluded.seen_at
    WHERE p.seen_at < excluded.seen_at AND
      (p.owner IS DISTINCT FROM excluded.owner OR p.seen_at <= stamp - interval '15 seconds');
END $$;

CREATE FUNCTION public.nfl_guest_ping(browser_key uuid) RETURNS void
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
  SELECT nfl_private.touch_browser(browser_key, NULL)
$$;

CREATE FUNCTION public.nfl_member_ping(browser_key uuid) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  fan text := auth.user_id();
BEGIN
  IF fan IS NULL OR NOT EXISTS (SELECT FROM public.nfl_profiles WHERE owner = fan) THEN
    RAISE EXCEPTION 'Cloud profile required' USING ERRCODE='42501';
  END IF;
  PERFORM nfl_private.touch_browser(browser_key, fan);
END $$;

CREATE FUNCTION public.nfl_admin_live() RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
  IF NOT public.nfl_is_admin() THEN
    RAISE EXCEPTION 'Admin access required' USING ERRCODE='42501';
  END IF;
  RETURN (
    SELECT jsonb_build_object('asOf', statement_timestamp(),
      'accounts', count(DISTINCT owner), 'guests', count(*) FILTER (WHERE owner IS NULL))
    FROM nfl_private.presence WHERE seen_at > statement_timestamp() - interval '2 minutes'
  );
END $$;

-- Tuesday midnight Pacific includes Monday night games even across DST changes.
CREATE FUNCTION nfl_private.week_start(at_time timestamptz) RETURNS date
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
  SELECT date_trunc('week', (at_time AT TIME ZONE 'America/Los_Angeles') - interval '1 day')::date + 1
$$;

CREATE TABLE nfl_private.feature_weeks (
  week_of date NOT NULL,
  feature text NOT NULL,
  owner text NOT NULL REFERENCES public.nfl_profiles(owner) ON DELETE CASCADE,
  PRIMARY KEY (week_of, feature, owner)
);
CREATE TABLE nfl_private.weekly_start (started_at timestamptz NOT NULL);
INSERT INTO nfl_private.weekly_start VALUES (statement_timestamp());

-- The BEFORE INSERT also runs for a repeated daily upsert. Keep one observation
-- per account and feature for the current and two preceding reporting weeks.
CREATE FUNCTION nfl_private.note_feature_week() RETURNS trigger
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
DECLARE
  tuesday date := nfl_private.week_start(statement_timestamp());
BEGIN
  INSERT INTO nfl_private.feature_weeks VALUES (tuesday, NEW.feature, NEW.owner)
    ON CONFLICT DO NOTHING;
  IF FOUND THEN DELETE FROM nfl_private.feature_weeks WHERE week_of < tuesday - 14; END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER record_feature_week BEFORE INSERT ON nfl_private.reach
  FOR EACH ROW EXECUTE FUNCTION nfl_private.note_feature_week();

CREATE FUNCTION nfl_private.week_stats(first_day date) RETURNS jsonb
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
  WITH saves AS (
    SELECT owner, game, kind, (saved_at AT TIME ZONE 'America/Los_Angeles')::date AS day,
      pick_home IS NOT NULL AND pick_away IS NOT NULL AS picked
    FROM public.nfl_picks
    WHERE saved_at >= (first_day::timestamp AT TIME ZONE 'America/Los_Angeles')
      AND saved_at < ((first_day + 7)::timestamp AT TIME ZONE 'America/Los_Angeles')
  ), fans AS (
    SELECT owner, count(DISTINCT day) AS days FROM saves GROUP BY owner
  ), top_game AS (
    SELECT game, count(DISTINCT owner) AS fans, count(*) AS saves
    FROM saves GROUP BY game ORDER BY fans DESC, saves DESC, game LIMIT 1
  ), peak AS (
    SELECT day, count(*) AS saves FROM saves GROUP BY day ORDER BY saves DESC, day LIMIT 1
  ), features AS (
    SELECT feature, count(*) AS fans FROM nfl_private.feature_weeks
    WHERE week_of = first_day GROUP BY feature
  )
  SELECT jsonb_build_object(
    'start', first_day, 'end', first_day + 6,
    'forecasters', (SELECT count(*) FROM fans),
    'repeat', (SELECT count(*) FROM fans WHERE days >= 2),
    'saves', count(*), 'pregame', count(*) FILTER (WHERE kind='pregame'),
    'replays', count(*) FILTER (WHERE kind='replay'),
    'picks', count(*) FILTER (WHERE kind='pregame' AND picked),
    'topGame', (SELECT to_jsonb(top_game) FROM top_game),
    'peak', (SELECT to_jsonb(peak) FROM peak),
    'coverage', (SELECT CASE
      WHEN started_at >= ((first_day + 7)::timestamp AT TIME ZONE 'America/Los_Angeles') THEN 'none'
      WHEN started_at > (first_day::timestamp AT TIME ZONE 'America/Los_Angeles') THEN 'partial'
      ELSE 'complete' END FROM nfl_private.weekly_start),
    'reach', coalesce((SELECT jsonb_object_agg(feature, fans) FROM features), '{}'::jsonb)
  ) FROM saves
$$;

-- This owner-only function also supplies the private scheduled summary.
CREATE FUNCTION nfl_private.engagement_report() RETURNS jsonb
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
  SELECT jsonb_build_object(
    'latest', nfl_private.week_stats(tuesday - 7),
    'prior', nfl_private.week_stats(tuesday - 14))
  FROM (SELECT nfl_private.week_start(statement_timestamp()) AS tuesday) AS period
$$;

CREATE FUNCTION public.nfl_admin_weekly() RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
BEGIN
  IF NOT public.nfl_is_admin() THEN
    RAISE EXCEPTION 'Admin access required' USING ERRCODE='42501';
  END IF;
  RETURN nfl_private.engagement_report();
END $$;

REVOKE ALL ON nfl_private.presence, nfl_private.feature_weeks, nfl_private.weekly_start
  FROM PUBLIC, anonymous, authenticated;
REVOKE ALL ON FUNCTION nfl_private.touch_browser(uuid,text), nfl_private.week_start(timestamptz),
  nfl_private.note_feature_week(), nfl_private.week_stats(date), nfl_private.engagement_report(),
  public.nfl_guest_ping(uuid), public.nfl_member_ping(uuid), public.nfl_admin_live(), public.nfl_admin_weekly()
  FROM PUBLIC, anonymous, authenticated;
GRANT EXECUTE ON FUNCTION public.nfl_guest_ping(uuid) TO anonymous, authenticated;
GRANT EXECUTE ON FUNCTION public.nfl_member_ping(uuid), public.nfl_admin_live(), public.nfl_admin_weekly()
  TO authenticated;
NOTIFY pgrst, 'reload schema';
COMMIT;
