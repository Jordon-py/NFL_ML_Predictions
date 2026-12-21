// Executable isolation check against real PostgreSQL semantics using an embedded test engine.
// Set PGLITE_ENTRY to the package's resolved index.js if installed outside this repository.
import { readFile } from 'node:fs/promises';
import { strict as assert } from 'node:assert';
const { PGlite } = await import(process.env.PGLITE_ENTRY || '@electric-sql/pglite');
const db = await PGlite.create();
try {
  await db.exec(`
    create role anon; create role authenticated; create schema auth;
    create table auth.users(id uuid primary key);
    create function auth.uid() returns uuid language sql stable as
      $$ select nullif(current_setting('request.jwt.claim.sub', true),'')::uuid $$;
    grant usage on schema auth to authenticated;
    insert into auth.users values ('aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa'), ('bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb');
  `);
  await db.exec(await readFile(new URL('../supabase/migrations/202612210001_private_profiles.sql',import.meta.url),'utf8'));
  const a='aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa', b='bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb';
  const as=async (id)=>{
    await db.exec('reset role; set role authenticated');
    await db.query("select set_config('request.jwt.claim.sub',$1,false)",[id]);
  };
  await db.exec('set role anon');
  await assert.rejects(db.query('select * from public.nfl_profiles'), /permission denied/);
  await as(a);
  await db.query("insert into public.nfl_profiles values ($1,'Alpha','BUF')",[a]);
  await db.query("insert into public.nfl_saved_forecasts(user_id,game_id,prediction) values ($1,'wk1','{\"home_score\":22}')",[a]);
  await db.query("insert into public.nfl_saved_forecasts(user_id,game_id,prediction) values ($1,'wk1','{\"home_score\":99}') on conflict (user_id,game_id) do nothing",[a]);
  assert.equal((await db.query("select prediction from public.nfl_saved_forecasts")).rows[0].prediction.home_score,22);
  await as(b);
  assert.equal((await db.query('select * from public.nfl_profiles')).rows.length,0);
  assert.equal((await db.query('select * from public.nfl_saved_forecasts')).rows.length,0);
  assert.equal((await db.query("update public.nfl_profiles set display_name='wrong' where user_id=$1",[a])).affectedRows,0);
  assert.equal((await db.query('delete from public.nfl_saved_forecasts where user_id=$1',[a])).affectedRows,0);
  await assert.rejects(db.query("insert into public.nfl_saved_forecasts(user_id,game_id,prediction) values ($1,'wk2','{}')",[a]),/row-level security/i);
  await db.query("insert into public.nfl_profiles values ($1,'Bravo',null)",[b]);
  await db.query("insert into public.nfl_saved_forecasts(user_id,game_id,prediction) values ($1,'wk1','{\"home_score\":25}')",[b]);
  assert.equal((await db.query("select display_name from public.nfl_profiles")).rows[0].display_name,'Bravo');
  await as(a);
  assert.equal((await db.query("select display_name from public.nfl_profiles")).rows[0].display_name,'Alpha');
  assert.equal((await db.query("select prediction from public.nfl_saved_forecasts")).rows[0].prediction.home_score,22);
  console.log('PASS: anonymous blocked; two verified owners isolated; reads, deletes, updates and duplicate handling verified.');
} finally { await db.close(); }
