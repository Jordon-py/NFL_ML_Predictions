import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { expect, it, vi } from 'vitest';
import LandingPage from './LandingPage.jsx';

it('does not present the legacy local form when verified mode is unconfigured', () => {
  render(<MemoryRouter><LandingPage authSession={{verified:true,configured:false}} /></MemoryRouter>);
  expect(screen.getByText(/not configured for this preview/)).toBeTruthy();
  expect(screen.queryByText('Local passphrase')).toBeNull();
});

it('reports Google sign-in errors without showing the legacy form', async () => {
  const signIn = vi.fn().mockResolvedValue({ ok: false, message: 'Allow pop-ups and try again.' });
  render(<MemoryRouter><LandingPage authSession={{ verified: true, configured: true, signIn }} /></MemoryRouter>);
  fireEvent.click(screen.getByRole('button', { name: 'Continue with Google' }));
  await waitFor(() => expect(screen.getByRole('alert').textContent).toBe('Allow pop-ups and try again.'));
  expect(signIn).toHaveBeenCalledOnce();
  expect(screen.queryByText('Local passphrase')).toBeNull();
});
