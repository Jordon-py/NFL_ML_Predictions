import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { expect, it, vi } from 'vitest';
import LandingPage from './LandingPage.jsx';

it('does not present the legacy local form when verified mode is unconfigured', () => {
  render(<MemoryRouter><LandingPage authSession={{verified:true,configured:false}} /></MemoryRouter>);
  expect(screen.getByText(/not configured for this preview/)).toBeTruthy();
  expect(screen.queryByText('Local passphrase')).toBeNull();
});

it('binds code verification to the submitted email and rejects a failed code', async () => {
  const requestCode=vi.fn().mockResolvedValue({ok:true});
  const verifyCode=vi.fn().mockResolvedValue({ok:false,message:'Code expired'});
  render(<MemoryRouter><LandingPage authSession={{verified:true,configured:true,requestCode,verifyCode}} /></MemoryRouter>);
  fireEvent.change(screen.getByLabelText('Email'),{target:{value:'first@example.com'}});
  fireEvent.click(screen.getByRole('button',{name:'Email a sign-in code'}));
  await screen.findByText(/sent to first@example.com/);
  fireEvent.change(screen.getByLabelText('Verification code'),{target:{value:'123456'}});
  fireEvent.click(screen.getByRole('button',{name:'Verify and continue'}));
  await waitFor(()=>expect(screen.getByRole('alert').textContent).toBe('Code expired'));
  expect(verifyCode).toHaveBeenCalledWith('first@example.com','123456');
});
