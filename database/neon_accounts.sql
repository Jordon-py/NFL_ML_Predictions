BEGIN;
CREATE TABLE public.nfl_profiles (
  owner text PRIMARY KEY DEFAULT auth.user_id(),
  name text NOT NULL DEFAULT 'NFL Fan' CHECK (length(btrim(name)) BETWEEN 1 AND 28),
  color text NOT NULL DEFAULT 'Sky' CHECK (color IN ('Sky','Gold','Mint','Coral','Lilac')),
  season integer CHECK (season BETWEEN 1990 AND 2100),
  week integer CHECK (week BETWEEN 1 AND 22),
  generation uuid NOT NULL DEFAULT gen_random_uuid(),
  CHECK ((season IS NULL) = (week IS NULL))
);
CREATE TABLE public.nfl_picks (
  owner text NOT NULL DEFAULT auth.user_id() REFERENCES public.nfl_profiles(owner) ON DELETE CASCADE,
  generation uuid NOT NULL,
  game text NOT NULL CHECK (game ~ '^[0-9]{4}-[0-9]{1,2}-[A-Z0-9]{2,4}-[A-Z0-9]{2,4}$'),
  kind text NOT NULL CHECK (kind IN ('pregame','replay')),
  snapshot jsonb NOT NULL CHECK (jsonb_typeof(snapshot)='object' AND octet_length(snapshot::text) <= 8192),
  saved_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (owner,game,kind)
);
CREATE INDEX nfl_picks_recent ON public.nfl_picks(owner,saved_at DESC,game);
ALTER TABLE public.nfl_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.nfl_picks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.nfl_profiles,public.nfl_picks FROM PUBLIC,anonymous,authenticated;
GRANT USAGE ON SCHEMA public TO authenticated;
GRANT SELECT,INSERT(owner),UPDATE(name,color,season,week,generation) ON public.nfl_profiles TO authenticated;
GRANT SELECT,INSERT(owner,generation,game,kind,snapshot),DELETE ON public.nfl_picks TO authenticated;
CREATE POLICY private_profile ON public.nfl_profiles TO authenticated
  USING (owner = (SELECT auth.user_id())) WITH CHECK (owner = (SELECT auth.user_id()));
CREATE POLICY private_picks ON public.nfl_picks TO authenticated
  USING (owner = (SELECT auth.user_id())) WITH CHECK (owner = (SELECT auth.user_id()));

-- Serialize inserts with history clearing, so stale retries cannot restore old picks.
CREATE FUNCTION public.nfl_check_save() RETURNS trigger LANGUAGE plpgsql SECURITY INVOKER
SET search_path = pg_catalog AS $$
BEGIN
  PERFORM 1 FROM public.nfl_profiles WHERE owner=NEW.owner AND generation=NEW.generation FOR SHARE;
  IF NOT FOUND THEN RAISE EXCEPTION 'Refresh your account before saving' USING ERRCODE='40001'; END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER check_nfl_save BEFORE INSERT ON public.nfl_picks
FOR EACH ROW EXECUTE FUNCTION public.nfl_check_save();
CREATE FUNCTION public.nfl_clear_saved() RETURNS trigger LANGUAGE plpgsql SECURITY INVOKER
SET search_path = pg_catalog AS $$
BEGIN
  DELETE FROM public.nfl_picks WHERE owner=NEW.owner;
  RETURN NEW;
END $$;
CREATE TRIGGER clear_nfl_saved AFTER UPDATE OF generation ON public.nfl_profiles
FOR EACH ROW WHEN (OLD.generation IS DISTINCT FROM NEW.generation) EXECUTE FUNCTION public.nfl_clear_saved();
REVOKE ALL ON FUNCTION public.nfl_clear_saved(),public.nfl_check_save() FROM PUBLIC,anonymous,authenticated;
COMMIT;
