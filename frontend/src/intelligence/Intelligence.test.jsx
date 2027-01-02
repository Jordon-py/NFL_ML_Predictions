import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { getPremiumExplanation, getWeekForecasts, getWeeklyTake, predictGame } from '../api/client.js';
import { savedForecast } from '../utils/localProfiles.js';
import { getDashboardDestination } from '../utils/slateLinks.js';
import { analyze, compareForecasts, evidence, gamePreview, weeklyBrief } from './insights.js';
import { MatchupInsights } from './MatchupInsights.jsx';
import WeekBrief from './WeekBrief.jsx';
import IntelligencePreview from './IntelligencePreview.jsx';

vi.mock('../api/client.js', () => ({
  getWeekForecasts: vi.fn(), getWeeklyTake: vi.fn(), predictGame: vi.fn(), getPremiumExplanation: vi.fn(),
}));

const slate = { season: 2026, week: 17 };
const matchup = { ...slate, game_id: '2026_17_ARI_LV', home_team: 'ARI', away_team: 'LV',
  kickoff: '2099-01-01T00:00:00Z' };
const adjustments = { total_interval_80: [30, 61], w1_total_adjustment: 1.5,
  w2_applied: true, w2_away_adjustment: -2, w2_home_adjustment: .5, artifact_sha256: 'private' };
const row = { game_id: matchup.game_id, projected_score: 'LV 24.0 - 20.0 ARI',
  predicted_winner: 'LV', favorite_win_probability: .65, adjustments };
const prediction = { ...matchup, home_score: 20, away_score: 24, home_win_probability: .35,
  explanation_fields: { matchup: adjustments, dataset_path: 'private' },
  expert_context: { recent_form: {
    LV: { games: 4, through_week: 16, points_scored_per_game: 23, points_allowed_per_game: 21 },
    ARI: { games: 5, through_week: 17, points_scored_per_game: 25, points_allowed_per_game: 17 },
  } } };
const game = gamePreview(matchup, [row]);
const click = name => fireEvent.click(screen.getByRole('button', { name }));

afterEach(() => { cleanup(); vi.resetAllMocks(); vi.unstubAllGlobals(); });

it('joins the correct fixture and its team aliases without trusting the row order', () => {
  expect(gamePreview(matchup, [{ ...row, game_id: 'wrong' }])).toBeNull();
  expect(gamePreview(matchup, [{ ...row, projected_score: 'ARI 24 - 20 LV' }])).toBeNull();
  expect(gamePreview(matchup, [{ ...row, favorite_win_probability: null }])).toBeNull();
  expect(gamePreview({ ...matchup, week: 18 }, [row])).toBeNull();
  expect(gamePreview({ ...matchup, game_id: '2026-17-ARI-LV' }, [row]).home).toBe('ARI');
  expect(gamePreview(matchup, [{ ...row, adjustments: { total_interval_80: [6, 9] } }]).total_interval_80).toBeNull();
  const rams = { ...matchup, game_id: '2026_17_LAR_LV', home_team: 'LAR' };
  const result = gamePreview(rams, [row, { ...row, game_id: '2026_17_LA_LV',
    projected_score: 'LV 24 - 20 LA', home_score: 20.034 }]);
  expect(result.home_score).toBe(20.034);
  expect(result.home).toBe('LAR');
});

it('ranks upcoming forecasts only and computes percentage points across a favorite flip', () => {
  const past = { ...game, kickoff: '2001-02-01', away_score: 99, win_probability: .95 };
  const other = { ...game, game_id: 'other', win_probability: .51, availability_points: 0 };
  const list = weeklyBrief([other, game, past], [{ ...game, favorite: 'ARI', win_probability: .52 }]);
  expect(list[0].game_id).toBe('other');
  expect(list[1].game_id).toBe(game.game_id);
  expect(list.find(h => h.kind === 'total').value).toBe(44);
  expect(list.find(h => h.kind === 'availability')).toMatchObject({ value: 2.5, compared: 2 });
  expect(list.find(h => h.kind === 'change').display).toBe('LV +17.0 pp');
  expect(weeklyBrief([game]).some(h => h.kind === 'change')).toBe(false);
  expect(weeklyBrief([past])).toEqual([]);
});

it('persists only safe, prior evidence and never invents missing adjustments or intervals', () => {
  const saved = savedForecast(prediction);
  expect(JSON.stringify(saved)).not.toContain('private');
  expect(Object.keys(saved.insight.recent_form)).toEqual(['LV']);
  expect(savedForecast(saved).insight).toEqual(saved.insight);
  const input = { ...game, ...saved.insight, home_win_probability: .55 };
  expect(analyze(input).before_adjustments).toBe(44);
  expect(analyze(input).caution).toMatch(/favors LV/);
  expect(analyze({ ...input, home_w2_change: null }).before_adjustments).toBeNull();
  expect(analyze({ ...input, availability_used: false }).steps).toHaveLength(1);
  expect(evidence({ insight: { total_interval_80: [55, 30] } }).total_interval_80).toBeNull();
});

it('provides keyboard-accessible explanations, a labeled range and prior team form', () => {
  render(<MatchupInsights game={{ ...game, ...prediction, ...evidence(prediction) }} />);
  click(/Rest & timing/);
  expect(screen.getByText(/margin stays the same/)).toBeTruthy();
  click('Range');
  expect(screen.getByRole('img', { name: /80% interval 30.0 to 61.0/ })).toBeTruthy();
  click('Form');
  expect(screen.getByText(/4 games · Through Week 16/)).toBeTruthy();
  expect(screen.queryByText('ARI')).toBeNull();
});

it('hides the brief during blind picks and rejects AI commentary for changed scores', async () => {
  const props = { ...slate, schedule: [matchup], onPreview: vi.fn() };
  getWeekForecasts.mockResolvedValue({ slate, favorites: [row] });
  getWeeklyTake.mockResolvedValue({ slate, favorites: [{ ...row, home_score: 30 }],
    used_llm: true, reply: 'Stale commentary' });
  const { rerender } = render(<WeekBrief {...props} concealed />);
  expect(screen.queryByText('Weekly brief')).toBeNull();
  rerender(<WeekBrief {...props} />);
  await screen.findByText('Weekly brief');
  expect(getWeeklyTake).not.toHaveBeenCalled();
  click(/Closest odds/);
  expect(props.onPreview).toHaveBeenCalledWith(expect.objectContaining(matchup), expect.objectContaining(game));
  click('AI take');
  await screen.findByText(/No AI take/);
  expect(screen.queryByText('Stale commentary')).toBeNull();
});

it('recovers after a mismatched slate and shows only requested, matching AI commentary', async () => {
  getWeekForecasts.mockResolvedValueOnce({ slate: { ...slate, week: 18 }, favorites: [row] })
    .mockResolvedValueOnce({ slate, favorites: [row] });
  getWeeklyTake.mockResolvedValue({ slate, favorites: [row], used_llm: true, reply: 'The Raiders lead.' });
  render(<WeekBrief {...slate} schedule={[matchup]} />);
  await screen.findByText('Retry brief');
  click('Retry brief');
  await screen.findByText('Weekly brief');
  click('AI take');
  await screen.findByText(/The Raiders lead/);
  expect(getWeeklyTake).toHaveBeenCalledWith(2026, 17);
});

it('previews with no user identity or save, rejects mismatches and links both apps to the fixture', async () => {
  predictGame.mockResolvedValueOnce({ ...prediction, week: 16 }).mockResolvedValueOnce(prediction);
  const close = vi.fn();
  render(<IntelligencePreview matchup={matchup} onClose={close} />);
  await screen.findByText('Try again');
  click('Try again');
  await screen.findByText('Why this score?');
  expect(predictGame).toHaveBeenCalledWith({ ...slate, home_team: 'ARI', away_team: 'LV' }, null, { local: true });
  const params = '?season=2026&week=17&team=LV';
  expect(screen.getByRole('link').href).toBe('https://nfl-predict.fm-vegas.chatgpt.site/' + params);
  expect(getDashboardDestination('/app' + params)).toBe('/app' + params);
  click('Close preview');
  expect(close).toHaveBeenCalledOnce();
});

it('does not request any forecast after kickoff', () => {
  render(<IntelligencePreview matchup={{ ...matchup, kickoff: '2001-01-01' }} onClose={vi.fn()} />);
  expect(screen.getByText(/Kickoff has passed/)).toBeTruthy();
  expect(predictGame).not.toHaveBeenCalled();
});

it('compares only forecasts for the same game and respects the older display precision', () => {
  expect(compareForecasts(game, { ...game, week: 14 })).toBeNull();
  expect(compareForecasts({ ...game, kind: 'replay' }, game)).toBeNull();
  expect(compareForecasts({ ...game, saveError: 'retry' }, game)).toBeNull();
  expect(compareForecasts(game, { ...game, home_score: 20.04 }).changed).toBe(false);
  expect(compareForecasts({ ...game, display_only: false }, { ...game, home_score: 20.04 }).changed).toBe(true);
  expect(compareForecasts(game, { ...game, total_interval_80: [29, 59] }).changes).toEqual(['range']);
});

it('shows a revised weekly preview with both probabilities and preserves the original numbers', async () => {
  const before = JSON.stringify(game);
  predictGame.mockResolvedValueOnce({ ...prediction, home_win_probability: .52, home_score: 25 });
  render(<IntelligencePreview matchup={matchup} weekly={game} onClose={vi.fn()} />);
  const change = await screen.findByText('Changed since the weekly brief');
  expect(screen.getByRole('img', { name: /LV 48.0%, ARI 52.0%/ })).toBeTruthy();
  expect(screen.getByText('ARI +17.0 pp')).toBeTruthy();
  fireEvent.click(change);
  const table = screen.getByRole('table', { name: 'Forecast comparison' });
  expect(table.textContent).toContain('20.00');
  expect(table.textContent).toContain('25.00');
  expect(JSON.stringify(game)).toBe(before);
  expect(predictGame).toHaveBeenCalledOnce();
});

it('recognizes a saved comparison without requiring new evidence', async () => {
  predictGame.mockResolvedValueOnce(prediction);
  render(<IntelligencePreview matchup={matchup} earlier={savedForecast(prediction)} onClose={vi.fn()} />);
  await screen.findByText(/match your earlier forecast/);
  expect(screen.queryByText(/Changed since/)).toBeNull();
});

it('offers a private, user-initiated prompt when the provider has no usage left', async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal('navigator', { clipboard: { writeText } });
  getPremiumExplanation.mockResolvedValueOnce({ used_llm: false, error_code: 'usage_required' });
  predictGame.mockResolvedValueOnce(prediction);
  render(<IntelligencePreview matchup={{ ...matchup, userId:'private', pick_home:99 }} onClose={vi.fn()} />);
  await screen.findByText('Load commentary');
  click('Load commentary');
  await screen.findByText('Copy ChatGPT prompt');
  expect(writeText).not.toHaveBeenCalled();
  expect(screen.queryByText('Retry commentary')).toBeNull();
  click('Copy ChatGPT prompt');
  await screen.findByText(/Copied\. Paste/);
  const [prompt] = writeText.mock.calls[0];
  expect(prompt).toMatch(/NFL Predict Intelligence.*2026 Week 17.*LV at ARI/);
  expect(prompt).not.toMatch(/private|99|userId|pick_home/);
});

it('allows manual copy for an unavailable weekly coach when clipboard access is blocked', async () => {
  vi.stubGlobal('navigator', { clipboard: { writeText: vi.fn().mockRejectedValue(Error('denied')) } });
  getWeekForecasts.mockResolvedValue({ slate, favorites: [row] });
  getWeeklyTake.mockResolvedValue({ used_llm: false, error_code:'usage_required' });
  render(<WeekBrief {...slate} schedule={[matchup]} />);
  await screen.findByText('Weekly brief');
  click('AI take');
  await screen.findByText('Copy ChatGPT prompt');
  click('Copy ChatGPT prompt');
  const field = await screen.findByLabelText('Prompt for ChatGPT');
  expect(field.value).toMatch(/2026 Week 17.*upcoming games/);
  expect(field.readOnly).toBe(true);
});
