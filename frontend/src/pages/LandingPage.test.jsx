import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import LandingPage from './LandingPage';

afterEach(cleanup);

function Destination() {
  const { pathname, search } = useLocation();
  return <p>{pathname}{search}</p>;
}

function visit(from, signIn, user = null) {
  render(
    <MemoryRouter initialEntries={[{ pathname: '/', state: { from } }]}>
      <Routes>
        <Route path="/" element={<LandingPage authSession={{ user, isAuthenticated: !!user }} onSignIn={signIn} />} />
        <Route path="/app" element={<Destination />} />
      </Routes>
    </MemoryRouter>
  );
}

it('identifies a shared week and opens its normalized address after sign-in', () => {
  const signIn = vi.fn(() => ({ ok: true }));
  visit('/app?week=17&season=2026&unexpected=123', signIn);
  expect(screen.getByText('2026 season · Week 17')).toBeTruthy();
  expect(screen.getAllByRole('button')).toHaveLength(1);
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'test@example.com' } });
  fireEvent.change(screen.getByLabelText('Local passphrase'), { target: { value: 'example' } });
  fireEvent.click(screen.getByRole('button', { name: 'Continue to Week 17' }));
  expect(signIn).toHaveBeenCalledWith('test@example.com', 'example');
  expect(screen.getByText('/app?season=2026&week=17')).toBeTruthy();
});

it('shows feedback, clears it on edit and rejects an invalid return target', () => {
  const signIn = vi.fn(() => ({ ok: true })).mockReturnValueOnce({ ok: false, message: 'Try again' });
  visit('//external.example', signIn);
  fireEvent.change(screen.getByLabelText('Email'), { target: { value: 'test@example.com' } });
  const field = screen.getByLabelText('Local passphrase');
  fireEvent.change(field, { target: { value: 'short' } });
  const button = screen.getByRole('button', { name: 'Sign in' });
  fireEvent.click(button);
  expect(screen.getByRole('alert').textContent).toBe('Try again');
  fireEvent.change(field, { target: { value: 'longer' } });
  expect(screen.queryByRole('alert')).toBeNull();
  fireEvent.click(button);
  expect(screen.getByText('/app')).toBeTruthy();
});

it('lets returning users skip the form', () => {
  visit('/app', vi.fn(), { name: 'Fan', email: 'fan@example.com' });
  fireEvent.click(screen.getByRole('button', { name: 'Open dashboard' }));
  expect(screen.getByText('/app')).toBeTruthy();
});
