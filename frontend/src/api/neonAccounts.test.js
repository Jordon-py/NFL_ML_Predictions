import { expect, it, vi } from 'vitest';
import { loadAccount, savePick } from './neonAccounts';

const client = vi.hoisted(() => ({ from: vi.fn(), auth: { getSession: vi.fn() } }));
vi.mock('@neon/neon-js', () => ({ createClient: () => client }));

const scope = { id: 'fan', generation: 'generation' };
const event = { kind: 'pregame', week: 16, season: 2026, away_team: 'HOU', home_team: 'PHI',
  away_score: 22, home_score: 16, ts: '2026-12-21T00:00:00Z', kickoff: '2099-12-24T00:00:00Z' };
const pair = { pick_away: 21, pick_home: 0 };
function query() {
  return { eq: vi.fn().mockReturnThis(), select: vi.fn().mockReturnThis(), update: vi.fn().mockReturnThis(),
    order: vi.fn().mockReturnThis(), single: vi.fn(), range: vi.fn(), maybeSingle: vi.fn() };
}

it('only patches the two personal columns of the precise saved pregame row', async () => {
  const table = query();
  client.from.mockReturnValueOnce(table);
  table.single.mockResolvedValue({ data: pair });
  expect(await savePick(scope, event, { ...pair, away_score: 42 })).toEqual(pair);
  expect(table.update).toHaveBeenCalledWith(pair);
  expect(table.eq.mock.calls).toEqual([['owner','fan'], ['generation','generation'],
    ['game','2026-16-PHI-HOU'], ['kind','pregame'], ['saved_at',event.ts]]);
  await expect(savePick(scope, { ...event, kind: 'replay' }, pair)).rejects.toThrow();
  await expect(savePick(scope, event, { pick_home: 0 })).rejects.toThrow();
  expect(table.update).toHaveBeenCalledOnce();
});

it('restores both a shutout and an older saved forecast without a pick', async () => {
  const profile = query();
  const history = query();
  client.auth.getSession.mockResolvedValue({ data: { user: { id: 'fan', emailVerified: true } } });
  client.from.mockReturnValueOnce(profile).mockReturnValueOnce(history);
  profile.maybeSingle.mockResolvedValue({ data: scope });
  const row = { snapshot: event, saved_at: event.ts, kind: event.kind };
  history.range.mockResolvedValue({ data: [{ ...row, ...pair }, { ...row, snapshot: { ...event, week: 15 } }] });
  const saved = await loadAccount('fan');
  expect(history.select).toHaveBeenCalledWith('snapshot,kind,saved_at,pick_away,pick_home');
  expect(saved.history[0]).toMatchObject({ ...event, kickoff: new Date(event.kickoff).toISOString(), ...pair });
  expect(saved.history[1].pick_home).toBeUndefined();
});

it('waits for an explicit signup and keeps the private name out of profile reads', async () => {
  const profile = query();
  const history = query();
  const insert = vi.fn().mockResolvedValue({ error: null });
  client.auth.getSession.mockResolvedValue({ data: { user: { id: 'fan', emailVerified: true } } });
  client.from.mockReturnValueOnce(profile).mockReturnValueOnce({ insert }).mockReturnValueOnce(profile).mockReturnValueOnce(history);
  profile.maybeSingle.mockResolvedValueOnce({ data: null }).mockResolvedValueOnce({
    data: { ...scope, name: 'Vegas', favorite_team: 'LV', real_name: 'Private Person' },
  });
  history.range.mockResolvedValue({ data: [] });
  expect(await loadAccount('fan')).toBeNull();
  expect(insert).not.toHaveBeenCalled();
  const fields = { name: ' Vegas ', team: 'LV', realName: 'Private  Person' };
  await expect(loadAccount('other', fields)).rejects.toThrow();
  await expect(loadAccount('fan', { ...fields, team: 'XX' })).rejects.toThrow();
  const saved = await loadAccount('fan', fields);
  expect(insert).toHaveBeenCalledOnce();
  expect(insert).toHaveBeenCalledWith({ owner: 'fan', name: 'Vegas', favorite_team: 'LV', real_name: 'Private Person' });
  expect(profile.select.mock.calls.flat().join(',')).not.toContain('real_name');
  expect(saved).toMatchObject({ team: 'LV', name: 'Vegas' });
  expect(JSON.stringify(saved)).not.toContain('Private Person');
});

it('keeps an existing profile on concurrent registrations', async () => {
  const profile = query();
  const history = query();
  const insert = vi.fn().mockResolvedValue({ error: { code: '23505' } });
  client.auth.getSession.mockResolvedValue({ data: { user: { id: 'fan', emailVerified: true } } });
  client.from.mockReturnValueOnce({ insert }).mockReturnValueOnce(profile).mockReturnValueOnce(history);
  profile.maybeSingle.mockResolvedValue({ data: { ...scope, name: 'Old Fan' } });
  history.range.mockResolvedValue({ data: [] });
  const original = await loadAccount('fan', { name: 'New Fan', team: 'LV', realName: 'Test Person' });
  expect(original).toMatchObject({ name: 'Old Fan', team: null });
  expect(profile.update).not.toHaveBeenCalled();
});
