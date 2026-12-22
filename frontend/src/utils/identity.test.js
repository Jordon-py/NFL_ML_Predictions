import { expect, it } from 'vitest';
import { displayError, signupFields } from './identity';
import { teamInfo, teams } from './teams';

it('supports ordinary fan names while checking disguised attacks', () => {
  for (const name of ['Vegas 702', 'Nigerian Fan', 'Class Act', 'Sánchez', '李', 'J.K.', '🏈']) {
    expect(displayError(name)).toBe('');
  }
  for (const name of ['   ', 'a'.repeat(29), 'white.power', 'wH1te   P0wer', 'Heil-Hitler', 'K.K.K.', 'bad\u200bname']) {
    expect(displayError(name)).toBeTruthy();
  }
  expect(() => signupFields({ realName: ' ', name: 'Vegas', team: 'LV' })).toThrow();
});

it('offers exactly one logo for each current club', () => {
  const all = teams.map(teamInfo);
  expect(teams).toHaveLength(32);
  expect(new Set(all.map(t => t.name)).size).toBe(32);
  expect(new Set(all.map(t => t.logo)).size).toBe(32);
  expect(teamInfo('WAS').logo).toMatch(/wsh\.png$/);
  expect(teamInfo('constructor')).toBeNull();
});
