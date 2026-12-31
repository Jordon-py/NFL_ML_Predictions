-- Disposable Postgres only. test_local.sql provides the test identity.
BEGIN;
INSERT INTO public.nfl_profiles(owner) VALUES ('operator'), ('fan-one'), ('fan-two');
INSERT INTO nfl_private.admins VALUES ('operator');
INSERT INTO nfl_private.presence VALUES (gen_random_uuid(), NULL, now() - interval '3 minutes');
DO $$ DECLARE t date := nfl_private.week_start(statement_timestamp());
BEGIN
  ASSERT nfl_private.week_start('2026-11-03 07:59Z') = date '2026-10-27';
  ASSERT nfl_private.week_start('2026-11-03 08:00Z') = date '2026-11-03';
  ASSERT nfl_private.week_start('2026-03-10 07:00Z') = date '2026-03-10';
  INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot,pick_home,pick_away,saved_at)
    SELECT p.owner,p.generation,x.game,x.kind,'{}',x.home,x.away,
      ((t - x.days)::timestamp AT TIME ZONE 'America/Los_Angeles') + x.shift
    FROM (VALUES
      ('fan-one','2026-11-LV-DEN','pregame',0,7,7,interval '0'),
      ('fan-one','2026-11-LV-DEN','replay',NULL,NULL,0,interval '-1 second'),
      ('fan-two','2026-11-LV-DEN','pregame',NULL,NULL,0,interval '-2 seconds'),
      ('fan-two','2026-10-SEA-LAR','pregame',NULL,NULL,7,interval '-1 second'),
      ('fan-two','2026-12-LV-DEN','pregame',NULL,NULL,0,interval '0')
    ) AS x(fan,game,kind,home,away,days,shift) JOIN public.nfl_profiles p ON p.owner=x.fan;
  INSERT INTO nfl_private.feature_weeks VALUES (t-7,'history','fan-one'), (t-14,'overview','fan-two');
  UPDATE nfl_private.weekly_start SET started_at = (t-10)::timestamp AT TIME ZONE 'America/Los_Angeles';
  ASSERT NOT has_schema_privilege('authenticated','nfl_private','usage');
  ASSERT NOT has_schema_privilege('anonymous','nfl_private','usage');
  ASSERT NOT has_function_privilege('anonymous','public.nfl_admin_live()','execute');
  ASSERT NOT has_function_privilege('anonymous','public.nfl_member_ping(uuid)','execute');
  ASSERT NOT has_function_privilege('anonymous','public.nfl_admin_weekly()','execute');
END $$;
SET LOCAL ROLE anonymous;
SELECT public.nfl_guest_ping('11111111-1111-4111-8111-111111111111');
SELECT public.nfl_guest_ping('11111111-1111-4111-8111-111111111111');
SELECT public.nfl_guest_ping('22222222-2222-4222-8222-222222222222');
SET LOCAL ROLE authenticated;
SET LOCAL test.owner='fan-one';
DO $$ BEGIN
  BEGIN
    PERFORM public.nfl_admin_live();
    RAISE EXCEPTION 'Non-admin saw presence';
  EXCEPTION WHEN insufficient_privilege THEN NULL; END;
  BEGIN
    PERFORM public.nfl_admin_weekly();
    RAISE EXCEPTION 'Non-admin saw weekly report';
  EXCEPTION WHEN insufficient_privilege THEN NULL; END;
  PERFORM public.nfl_record_feature('history');
  PERFORM public.nfl_record_feature('history');
  PERFORM public.nfl_member_ping('11111111-1111-4111-8111-111111111111');
  PERFORM public.nfl_member_ping('33333333-3333-4333-8333-333333333333');
END $$;
SET LOCAL test.owner='operator';
DO $$ DECLARE r jsonb;
BEGIN
  ASSERT public.nfl_admin_live() @> '{"guests":1,"accounts":1}';
  r := public.nfl_admin_weekly();
  ASSERT r->'latest' @> '{"forecasters":2,"repeat":1,"saves":3,"pregame":2,"replays":1,"picks":1,
    "coverage":"complete","reach":{"history":1},"topGame":{"game":"2026-11-LV-DEN","fans":2,"saves":3},"peak":{"saves":2}}';
  ASSERT r->'prior' @> '{"forecasters":1,"saves":1,"coverage":"partial","reach":{"overview":1}}';
  ASSERT r::text !~ 'fan-one|fan-two|operator|email|snapshot|browser';
END $$;
RESET ROLE;
DO $$ BEGIN
  ASSERT (SELECT count(*) FROM nfl_private.feature_weeks)=3;
  ASSERT (SELECT count(*) FROM nfl_private.presence)=3;
  UPDATE nfl_private.presence SET seen_at = statement_timestamp() - interval '2 minutes';
END $$;
SET LOCAL ROLE authenticated;
DO $$ BEGIN ASSERT public.nfl_admin_live() @> '{"guests":0,"accounts":0}'; END $$;
ROLLBACK;
