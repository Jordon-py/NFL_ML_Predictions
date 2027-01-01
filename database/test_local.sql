-- Only for an empty disposable PostgreSQL cluster. Simulate the Data API session.
CREATE ROLE authenticated;
CREATE ROLE anonymous;
CREATE SCHEMA auth;
CREATE FUNCTION auth.user_id() RETURNS text LANGUAGE sql STABLE AS $$ SELECT current_setting('test.owner',true) $$;
GRANT USAGE ON SCHEMA auth TO authenticated;
\ir neon_accounts.sql
\ir personal_scores.sql
\ir fan_signup.sql
BEGIN;
SET LOCAL ROLE authenticated;
SET LOCAL test.owner='a';
INSERT INTO public.nfl_profiles(owner,name,real_name,favorite_team) VALUES ('a','O’Neil 702','Hidden One','LV');
UPDATE public.nfl_profiles SET favorite_team='GB';
DO $$ BEGIN
 ASSERT (SELECT favorite_team='GB' AND real_name='Hidden One' FROM public.nfl_profiles);
 ASSERT NOT has_column_privilege('anonymous','public.nfl_profiles','real_name','SELECT');
 BEGIN
  UPDATE public.nfl_profiles SET favorite_team='XYZ';
  RAISE EXCEPTION 'Invalid team accepted';
 EXCEPTION WHEN check_violation THEN NULL; END;
 BEGIN
  UPDATE public.nfl_profiles SET name='White.Power';
  RAISE EXCEPTION 'Filtered name accepted';
 EXCEPTION WHEN check_violation THEN NULL; END;
END $$;
UPDATE public.nfl_profiles SET name='Alex',color='Gold',season=2026,week=16 WHERE owner='a';
INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot)
 SELECT owner,generation,'2026-16-LV-DEN','pregame','{}' FROM public.nfl_profiles;
UPDATE public.nfl_picks SET pick_away=0,pick_home=27;
DO $$ BEGIN
 ASSERT (SELECT pick_away=0 AND pick_home=27 AND snapshot='{}'::jsonb FROM public.nfl_picks);
 ASSERT NOT has_column_privilege('authenticated','public.nfl_picks','snapshot','UPDATE');
 ASSERT NOT has_column_privilege('anonymous','public.nfl_picks','pick_home','UPDATE');
 BEGIN
  UPDATE public.nfl_picks SET pick_away=NULL;
  RAISE EXCEPTION 'Partial score';
 EXCEPTION WHEN check_violation THEN NULL; END;
END $$;
SELECT generation AS old FROM public.nfl_profiles \gset
DO $$ BEGIN
 ASSERT (SELECT count(*) FROM public.nfl_picks)=1;
 BEGIN
  INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot)
    SELECT owner,generation,'2026-16-LV-DEN','pregame','{}' FROM public.nfl_profiles;
  RAISE EXCEPTION 'Duplicate';
 EXCEPTION WHEN unique_violation THEN NULL; END;
END $$;
SET LOCAL test.owner='b';
INSERT INTO public.nfl_profiles(owner) VALUES ('b');
DO $$ BEGIN
 ASSERT (SELECT count(*) FROM public.nfl_profiles)=1;
 ASSERT (SELECT real_name IS NULL AND favorite_team IS NULL FROM public.nfl_profiles);
 ASSERT (SELECT count(*) FROM public.nfl_picks)=0;
 UPDATE public.nfl_profiles SET name='other' WHERE owner='a';
 ASSERT NOT FOUND;
 UPDATE public.nfl_picks SET pick_home=42,pick_away=24;
 ASSERT NOT FOUND;
 DELETE FROM public.nfl_picks;
 ASSERT NOT FOUND;
 BEGIN
  INSERT INTO public.nfl_profiles(owner) VALUES ('other');
  RAISE EXCEPTION 'Created another profile';
 EXCEPTION WHEN insufficient_privilege THEN NULL; END;
 ASSERT NOT has_table_privilege('anonymous','public.nfl_picks','SELECT');
 ASSERT NOT has_table_privilege('anonymous','public.nfl_profiles','SELECT');
END $$;
INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot)
 SELECT owner,generation,'2026-16-LV-DEN','pregame','{}' FROM public.nfl_profiles;
SET LOCAL test.owner='a';
SELECT set_config('test.old', :'old',true);
DO $$ BEGIN
 ASSERT (SELECT name FROM public.nfl_profiles)='Alex';
 ASSERT (SELECT count(*) FROM public.nfl_picks)=1;
 UPDATE public.nfl_profiles SET generation=gen_random_uuid() WHERE owner='a';
 ASSERT (SELECT count(*) FROM public.nfl_picks)=0;
 BEGIN
  INSERT INTO public.nfl_picks(owner,generation,game,kind,snapshot)
    VALUES ('a',current_setting('test.old')::uuid,'2026-16-LV-DEN','pregame','{}');
  RAISE EXCEPTION 'Late save';
 EXCEPTION WHEN serialization_failure THEN NULL; END;
END $$;
SET LOCAL test.owner='b';
DO $$ BEGIN ASSERT (SELECT count(*) FROM public.nfl_picks)=1; END $$;
ROLLBACK;

\ir admin_activity.sql
\ir test_admin_activity.sql

\ir engagement.sql
\ir test_engagement.sql

\ir admin_competition.sql
\ir test_admin_competition.sql

\ir admin_forecasts.sql
\ir test_admin_forecasts.sql
