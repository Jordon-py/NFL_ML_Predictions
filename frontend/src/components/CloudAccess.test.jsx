import { useState } from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import CloudAccess from './CloudAccess';

afterEach(cleanup);
it('sends one code, stays on the form after an error, and opens the intended page after verification', async () => {
  const requestCode = vi.fn();
  function SignIn() {
    const [user, setUser] = useState(null);
    const enter = async (email, code) => {
      if (code !== '246810') throw Error('expired');
      setUser({ email });
    };
    return <CloudAccess session={{ cloud: !!user, user, cloudAccess: { requestCode, enter } }} destination="/history" />;
  }
  render(<MemoryRouter><Routes>
    <Route path="/" element={<SignIn />} />
    <Route path="/history" element={<h1>Personal history</h1>} />
  </Routes></MemoryRouter>);
  fireEvent.change(screen.getByLabelText('Email address'), { target: { value: 'fan@example.test' } });
  fireEvent.click(screen.getByText('Email me a code'));
  const code = await screen.findByLabelText('Verification code');
  expect(requestCode).toHaveBeenCalledTimes(1);
  fireEvent.change(code, { target: { value: '000000' } });
  fireEvent.click(screen.getByText('Verify and continue'));
  await screen.findByRole('alert');
  fireEvent.change(code, { target: { value: '246810' } });
  fireEvent.click(screen.getByText('Verify and continue'));
  expect(await screen.findByText('Personal history')).toBeTruthy();
  expect(requestCode).toHaveBeenCalledTimes(1);
});

function newFan() {
  const cloudAccess = {
    requestCode: vi.fn(), enter: vi.fn().mockResolvedValue({ needsProfile: true }),
    register: vi.fn(), cancelSignup: vi.fn(),
  };
  render(<MemoryRouter><CloudAccess session={{ cloudAccess }} /></MemoryRouter>);
  return cloudAccess;
}

const fill = (label, value) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const click = label => fireEvent.click(screen.getByText(label));
async function verify() {
  click('Email me a code');
  await screen.findByLabelText('Verification code');
  fill('Verification code', '246810');
  click('Verify and continue');
}

it('verifies once and previews a team badge before creating the account', async () => {
  const service = newFan();
  click('Sign up');
  fill('Email address', 'fan@example.test');
  fill('Real name', 'Test Person');
  fill('Display name', 'wh1te.p0wer');
  click('Email me a code');
  expect(screen.getByRole('alert').textContent).toMatch(/offensive/);
  expect(service.requestCode).not.toHaveBeenCalled();
  fill('Display name', 'Red Zone');
  await verify();
  await screen.findByText('Pick your team');
  expect(service.enter).toHaveBeenCalledWith('fan@example.test', '246810');
  expect(screen.getAllByRole('radio')).toHaveLength(32);
  expect(screen.getByText('Create account').disabled).toBe(true);
  expect(screen.getByText('RZ')).toBeTruthy();
  fireEvent.click(screen.getByLabelText('Las Vegas Raiders (LV)'));
  expect(screen.queryByText('RZ')).toBeNull();
  expect(screen.getByText('Las Vegas Raiders')).toBeTruthy();
  click('Edit');
  expect(screen.getByLabelText('Real name').value).toBe('Test Person');
  click('Continue to teams');
  expect(screen.getByLabelText('Las Vegas Raiders (LV)').checked).toBe(true);
  service.register.mockRejectedValueOnce({ code: '23514' });
  click('Create account');
  expect((await screen.findByRole('alert')).textContent).toMatch(/offensive/);
  fill('Display name', 'Vegas');
  click('Continue to teams');
  click('Create account');
  await screen.findByText('Create account');
  expect(service.register).toHaveBeenLastCalledWith({ name: 'Vegas', team: 'LV', realName: 'Test Person' });
  expect(service.requestCode).toHaveBeenCalledTimes(1);
});

it('offers first-time sign-ins the same profile steps and lets them cancel without a write', async () => {
  const service = newFan();
  fill('Email address', 'fan@example.test');
  await verify();
  await screen.findByText('Finish your profile');
  fill('Display name', 'Vegas');
  fill('Real name', 'Test Person');
  click('Continue to teams');
  click('Cancel signup');
  await screen.findByText('Welcome back');
  expect(service.cancelSignup).toHaveBeenCalledOnce();
  expect(service.register).not.toHaveBeenCalled();
  click('Sign up');
  expect(screen.getByLabelText('Real name').value).toBe('');
});
