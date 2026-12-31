BEGIN;
INSERT INTO public.nfl_profiles(owner,name,favorite_team) VALUES
 ('operator','Coach',NULL),('fan-one','Alex','LV'),('fan-two','Alex','GB');
INSERT INTO nfl_private.admins VALUES ('operator');
INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot,pick_home,pick_away,saved_at)
 SELECT owner,generation,'2024-' || w || '-LV-DEN',kind,
   '{"home_score":23.5,"away_score":10}'::jsonb ||
   CASE WHEN w=3 THEN '{}'::jsonb ELSE '{"kickoff":"2024-12-01T18:00:00Z"}'::jsonb END,
   home,away,CASE WHEN w=5 THEN '2024-12-02' ELSE '2024-11-30' END::timestamptz
 FROM public.nfl_profiles CROSS JOIN (VALUES
   (1,'pregame',21,10),(2,'pregame',17,7),(3,'pregame',18,10),
   (6,'pregame',24,10),(4,'pregame',20,10),(5,'pregame',21,10),(1,'replay',NULL,NULL)
 ) v(w,kind,home,away) WHERE owner='fan-one';
DO $$ BEGIN
 ASSERT NOT has_function_privilege('anonymous','public.nfl_admin_competition(jsonb)','execute');
END $$;
SET LOCAL ROLE authenticated;
SET LOCAL test.owner='fan-one';
DO $$ BEGIN
 PERFORM public.nfl_admin_competition(NULL);
 RAISE EXCEPTION 'Non-admin access';
EXCEPTION WHEN insufficient_privilege THEN NULL; END $$;
SET LOCAL test.owner='operator';
DO $$ DECLARE r jsonb;
BEGIN
 ASSERT public.nfl_admin_competition(NULL) @> '{"2024-3-LV-DEN":true,"2024-1-LV-DEN":false}';
 r := public.nfl_admin_competition('{"2024-1-LV-DEN":{"home":21,"away":10},
  "2024-6-LV-DEN":{"home":21,"away":10},"2024-2-LV-DEN":{"home":21,"away":10},"2024-3-LV-DEN":{"home":21,"away":10,"kickoff":"2024-12-01T18:00:00Z"},
  "2024-5-LV-DEN":{"home":21,"away":10}}');
 ASSERT jsonb_array_length(r)=3;
 ASSERT r @> '[{"name":"Alex","team":"LV","saves":7,"picks":6,"wins":1,"losses":1,"draws":2,"identical":1},{"name":"Alex","team":"GB","wins":0}]';
 ASSERT r::text !~ 'fan-one|operator|owner|real_name|snapshot|email|pick_home';
END $$;
ROLLBACK;
