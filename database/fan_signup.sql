-- The existing private_profile RLS policy limits reads and writes to the verified owner.
-- Existing profiles need no backfill. The application never selects real_name.
CREATE FUNCTION public.nfl_display_allowed(candidate text) RETURNS boolean
LANGUAGE sql IMMUTABLE STRICT SET search_path = pg_catalog AS $$
  WITH plain AS (
    SELECT regexp_replace(lower(normalize(candidate, NFKD)), '[̀-ͯ]', '', 'g') AS raw
  ), folded AS (
    SELECT raw, regexp_replace(translate(raw, '0134578@$!|аеіорсхуѕ', 'oieastbasiiaeiopcxys'), '[^a-z]+', ' ', 'g') AS tokens
    FROM plain
  ), rules AS (
    SELECT '(^| )(kkk|nazi|nazis|coon|spic|gook|dyke|fag|fags|slut|whore|cunt|shit|shitty|pussy|ass|bastard|dick|cock|porn|hitler|rape|rapist|pedo|kys)( |$)' AS banned_words
  )
  SELECT length(btrim(candidate)) > 0
    AND candidate !~ '[[:cntrl:]]'
    AND candidate !~ U&'[\200B-\200F\202A-\202E\2060-\206F\FEFF]'
    AND replace(tokens, ' ', '') !~ 'n+i+g{2,}(a+|e+r+|uh+|ah+)|^nigerr+$|f+a+g+o+t+|^k+i+k+e+s?$|white(power|suprem)|heilhitler|siegheil|kukluxklan|nazipower|killall(blacks?|whites?|jews?|gays?|muslims?)|gas(the)?jews|go(backtoafrica|killyourself)|f+u+c+k+|b+i+t+c+h+|a+s+s+h+o+l+e+|motherfkr|bullshit|cocksucker|dickhead|s+h+i+t+(head|face|ty|lord|show)?$|retard(ed)?|tranny|wetback|beaner|raghead|sandnig|chink(s|$)'
    AND tokens !~ banned_words AND replace(tokens, ' ', '') !~ banned_words
    AND regexp_replace(raw, '[^a-z]+', ' ', 'g') !~ banned_words
  FROM folded CROSS JOIN rules
$$;
ALTER TABLE public.nfl_profiles
  ADD COLUMN real_name text CHECK (length(btrim(real_name)) BETWEEN 1 AND 100),
  ADD COLUMN favorite_team text CHECK (favorite_team IN ('ARI','ATL','BAL','BUF','CAR','CHI','CIN','CLE','DAL','DEN','DET','GB','HOU','IND','JAX','KC','LAC','LAR','LV','MIA','MIN','NE','NO','NYG','NYJ','PHI','PIT','SEA','SF','TB','TEN','WAS')),
  ADD CONSTRAINT nfl_display_safe CHECK (public.nfl_display_allowed(name));
GRANT INSERT (name, real_name, favorite_team), UPDATE (favorite_team) ON public.nfl_profiles TO authenticated;
NOTIFY pgrst, 'reload schema';
