-- Disposable database only, after test_local.sql creates simulated auth.
BEGIN;
INSERT INTO public.nfl_profiles(owner) VALUES ('operator'), ('fan-one'), ('fan-two');
INSERT INTO nfl_private.admins(owner) VALUES ('operator');
INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot,pick_home,pick_away,saved_at)
 SELECT p.owner,p.generation,x.game,x.kind,'{}',x.home,x.away,
        (date_trunc('day',now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC') - x.age * interval '24 hours'
 FROM (VALUES
   ('fan-one','2026-16-LV-DEN','pregame',0,7,0),
   ('fan-one','2026-16-LV-DEN','replay',NULL,NULL,0),
   ('fan-one','2026-15-NYG-DAL','pregame',NULL,NULL,6),
   ('fan-two','2026-16-LV-DEN','pregame',NULL,NULL,0),
   ('fan-two','2026-15-SEA-LAR','pregame',7,0,7),
   ('fan-two','2026-04-SEA-LAR','pregame',NULL,NULL,30)
 ) AS x(fan,game,kind,home,away,age) JOIN public.nfl_profiles p ON p.owner=x.fan;
SET LOCAL ROLE authenticated;
SET LOCAL test.owner='fan-one';
DO $$ BEGIN
  ASSERT NOT public.nfl_is_admin();
  ASSERT NOT has_schema_privilege('authenticated','nfl_private','USAGE');
  ASSERT NOT has_function_privilege('anonymous','public.nfl_admin_activity(integer)','EXECUTE');
  BEGIN
    PERFORM public.nfl_admin_activity(7);
    RAISE EXCEPTION 'Ordinary user read the report';
  EXCEPTION WHEN insufficient_privilege THEN NULL; END;
  BEGIN
    PERFORM public.nfl_record_feature('arbitrary-url');
    RAISE EXCEPTION 'Unknown feature accepted';
  EXCEPTION WHEN check_violation THEN NULL; END;
  PERFORM public.nfl_record_feature('predictions');
  PERFORM public.nfl_record_feature('predictions');
END $$;
SET LOCAL test.owner='operator';
DO $$ DECLARE r jsonb;
BEGIN
  ASSERT public.nfl_is_admin();
  ASSERT NOT EXISTS (SELECT FROM public.nfl_picks);
  BEGIN
    PERFORM public.nfl_admin_activity(365);
    RAISE EXCEPTION 'Unbounded query';
  EXCEPTION WHEN invalid_parameter_value THEN NULL; END;
  r := public.nfl_admin_activity(7);
  ASSERT r @> '{"profiles":3,"forecasters":2,"repeat":1,"pregame":3,"replays":1,"picks":1,"reach":{"predictions":1}}';
  ASSERT jsonb_array_length(r->'daily')=7;
  ASSERT r->'daily'->1 @> '{"pregame":0,"replays":0,"fans":0}';
  ASSERT r->'daily'->6 @> '{"pregame":2,"replays":1,"fans":2}';
  ASSERT r->'matchups'->0 = '{"game":"2026-16-LV-DEN","fans":2,"saves":3}'::jsonb;
  ASSERT r::text !~ 'fan-one|fan-two|operator|snapshot|email|real_name';
  r := public.nfl_admin_activity(30);
  ASSERT jsonb_array_length(r->'daily')=30;
  ASSERT r @> '{"repeat":2,"pregame":4,"picks":2}';
END $$;
ROLLBACK;
