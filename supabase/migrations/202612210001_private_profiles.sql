-- Personal data lives in Postgres, not the prediction server's ephemeral disk.
create table public.nfl_profiles (
  user_id uuid primary key references auth.users(id) on delete cascade,
  display_name text not null check (char_length(btrim(display_name)) between 1 and 50),
  favorite_team text check (favorite_team is null or favorite_team in
    ('ARI','ATL','BAL','BUF','CAR','CHI','CIN','CLE','DAL','DEN','DET','GB','HOU','IND','JAX','KC',
     'LAC','LAR','LV','MIA','MIN','NE','NO','NYG','NYJ','PHI','PIT','SEA','SF','TB','TEN','WAS'))
);
create table public.nfl_saved_forecasts (
  user_id uuid not null references auth.users(id) on delete cascade,
  game_id text not null check (char_length(game_id) between 2 and 64),
  prediction jsonb not null check (jsonb_typeof(prediction)='object' and octet_length(prediction::text)<=4096),
  saved_at timestamptz not null default now(),
  primary key (user_id, game_id)
);
create index nfl_saved_forecasts_owner_recent on public.nfl_saved_forecasts (user_id, saved_at desc);
alter table public.nfl_profiles enable row level security;
alter table public.nfl_saved_forecasts enable row level security;
revoke all on public.nfl_profiles, public.nfl_saved_forecasts from public, anon, authenticated;
grant select,insert,update on public.nfl_profiles to authenticated;
grant select,insert,delete on public.nfl_saved_forecasts to authenticated;
create policy nfl_profile_read on public.nfl_profiles for select to authenticated
  using ((select auth.uid()) = user_id);
create policy nfl_profile_create on public.nfl_profiles for insert to authenticated
  with check ((select auth.uid()) = user_id);
create policy nfl_profile_update on public.nfl_profiles for update to authenticated
  using ((select auth.uid()) = user_id) with check ((select auth.uid()) = user_id);
create policy nfl_forecast_read on public.nfl_saved_forecasts for select to authenticated
  using ((select auth.uid()) = user_id);
create policy nfl_forecast_create on public.nfl_saved_forecasts for insert to authenticated
  with check ((select auth.uid()) = user_id);
create policy nfl_forecast_remove on public.nfl_saved_forecasts for delete to authenticated
  using ((select auth.uid()) = user_id);
