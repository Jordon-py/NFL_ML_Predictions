import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, expect, it } from 'vitest';
import { useAuthSession } from '../hooks/useAuthSession';
import LandingPage from './LandingPage';

afterEach(() => { cleanup(); localStorage.clear(); sessionStorage.clear(); });

function Session() { return <LandingPage authSession={useAuthSession()} />; }
function Destination() {
  const { pathname, search } = useLocation();
  return <p>{pathname}{search}</p>;
}

function visit(from) {
  return render(
    <MemoryRouter initialEntries={[{ pathname: '/', state: { from } }]}>
      <Routes>
        <Route path="/" element={<Session />} />
        <Route path="*" element={<Destination />} />
      </Routes>
    </MemoryRouter>
  );
}

const button = (name) => screen.getByRole('button', { name });
const nameField = () => screen.getByLabelText('Display name');

it('opens the shared week after creation, stripping unrelated parameters', () => {
  visit('/app?week=17&season=2026&unexpected=123');
  expect(screen.getByText('2026 season · Week 17')).toBeTruthy();
  expect(screen.queryByLabelText(/passphrase/i)).toBeNull();
  fireEvent.change(nameField(), { target: { value: 'Chris' } });
  fireEvent.click(screen.getByRole('radio', { name: 'Mint' }));
  fireEvent.click(button('Create profile & open Week 17'));
  expect(screen.getByText('/app?season=2026&week=17')).toBeTruthy();
});

it('shows validation feedback, clears it on edit and rejects an external return target', () => {
  visit('//external.example');
  fireEvent.change(nameField(), { target: { value: '  ' } });
  fireEvent.click(button('Create profile'));
  expect(screen.getByRole('alert').textContent).toMatch(/Enter a name/);
  fireEvent.change(nameField(), { target: { value: 'Fan' } });
  expect(screen.queryByRole('alert')).toBeNull();
  fireEvent.click(button('Create profile'));
  expect(screen.getByText('/app')).toBeTruthy();
});

it('opens a saved profile with one click and restores a protected History link', () => {
  const first = visit();
  fireEvent.change(nameField(), { target: { value: 'Fan' } });
  fireEvent.click(button('Create profile'));
  first.unmount();
  sessionStorage.clear();
  visit('/history');
  expect(screen.queryByLabelText('Display name')).toBeNull();
  fireEvent.click(button('Open Fan'));
  expect(screen.getByText('/history')).toBeTruthy();
});
