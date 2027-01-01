import { cleanup, render, screen } from '@testing-library/react';
import { MemoryRouter, Routes, Route } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { isAdmin } from '../api/neonAccounts';
import LandingPage from './LandingPage';

vi.mock('../api/neonAccounts', () => ({ isAdmin: vi.fn() }));
afterEach(() => { cleanup(); vi.resetAllMocks(); });

function visit(from) {
  const authSession = { cloud: true, userId: 'test', user: { slate: { season: 2026, week: 16 } } };
  render(<MemoryRouter initialEntries={[{ pathname: '/', state: { from } }]}>
    <Routes>
      <Route path="/" element={<LandingPage authSession={authSession} />} />
      <Route path="/admin" element={<p>Admin dashboard</p>} />
      <Route path="/app" element={<p>Predictions</p>} />
      <Route path="/history" element={<p>History</p>} />
    </Routes>
  </MemoryRouter>);
}

it('routes a verified administrator to admin from ordinary sign-in', async () => {
  isAdmin.mockResolvedValue(true);
  visit();
  await screen.findByText('Admin dashboard');
});
it('keeps ordinary members on predictions', async () => {
  isAdmin.mockResolvedValue(false);
  visit();
  await screen.findByText('Predictions');
});
it('never grants admin navigation on a failed role lookup', async () => {
  isAdmin.mockRejectedValue(Error('offline'));
  visit();
  await screen.findByText('Predictions');
});
it.each([['/admin/?source=mail','Admin dashboard'],['/history','History'],['/app?season=2026&week=15','Predictions']])(
  'preserves a protected destination %s', async (from, expected) => {
    visit(from);
    await screen.findByText(expected);
    expect(isAdmin).not.toHaveBeenCalled();
  });
it('offers only email-code access on the dedicated admin screen', () => {
  render(<MemoryRouter><LandingPage adminEntry authSession={{ cloudAccess: {} }} /></MemoryRouter>);
  expect(screen.getByText('Admin sign in')).toBeTruthy();
  expect(screen.queryByText('Sign up')).toBeNull();
  expect(screen.queryByText(/browser-only/i)).toBeNull();
});
