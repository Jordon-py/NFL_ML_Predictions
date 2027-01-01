BEGIN;
INSERT INTO public.nfl_profiles(owner) VALUES ('operator'), ('fan-one'), ('fan-two'), ('late');
INSERT INTO nfl_private.admins VALUES ('operator');
INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot,saved_at)
 SELECT owner,generation,'2025-1-LV-DEN',kind,
   jsonb_build_object('season',2025,'week',1,'home_team','LV','away_team','DEN',
     'home_score',points,'away_score',14,'home_win_probability',0.75,'away_win_probability',0.25,
     'kickoff',kickoff,'extra','private'),saved::timestamptz
 FROM (VALUES
   ('fan-one','pregame',21,'2025-09-07T17:00Z','2025-09-07T15:00Z'),
   ('fan-two','pregame',24,'2025-09-07T17:00Z','2025-09-07T16:00Z'),
   ('late','pregame',30,'2025-09-07T17:00Z','2025-09-07T17:00Z'),
   ('fan-two','replay',35,'2025-09-07T17:00Z','2025-09-07T16:30Z'),
   ('operator','pregame',40,'invalid','2025-09-07T16:45Z')
 ) v(fan,kind,points,kickoff,saved) JOIN public.nfl_profiles p ON p.owner=v.fan;
DO $$ BEGIN
 ASSERT NOT has_function_privilege('anonymous','public.nfl_admin_forecasts()','execute');
END $$;
SET LOCAL ROLE authenticated;
SET LOCAL test.owner='fan-one';
DO $$ BEGIN
 PERFORM public.nfl_admin_forecasts();
 RAISE EXCEPTION 'Non-admin saw forecasts';
EXCEPTION WHEN insufficient_privilege THEN NULL; END $$;
SET LOCAL test.owner='operator';
DO $$ BEGIN
 ASSERT public.nfl_admin_forecasts() =
   '[{"game":"2025-1-LV-DEN","home":24,"away":14,"homeChance":0.75,"awayChance":0.25}]'::jsonb;
END $$;
ROLLBACK;
