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
