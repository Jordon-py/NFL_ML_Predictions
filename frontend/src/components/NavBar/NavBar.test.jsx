import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import NavBar from './NavBar';

afterEach(cleanup);

it('provides four direct destinations and resumes the profile’s week', () => {
  const onSignOut = vi.fn();
  const user = { name: 'Jordan', color: 'Mint', slate: { season: 2026, week: 16 } };
  render(
    <MemoryRouter initialEntries={['/history']}>
      <NavBar authSession={{ isAuthenticated: true, user }} onSignOut={onSignOut} />
    </MemoryRouter>
  );
  const primary = within(screen.getByRole('navigation', { name: 'Primary' }));
  expect(primary.getAllByRole('link').map((link) => link.getAttribute('href')))
    .toEqual(['/app?season=2026&week=16', '/history', '/stats', '/settings']);
  expect(primary.getByRole('link', { current: 'page' }).textContent).toBe('History');
  for (const name of ['Overview', 'Account', 'Predictions']) {
    fireEvent.click(primary.getByRole('link', { name }));
    expect(primary.getByRole('link', { current: 'page' }).textContent).toBe(name);
  }
  fireEvent.click(screen.getByRole('button', { name: 'Sign out' }));
  expect(onSignOut).toHaveBeenCalledTimes(1);
});
