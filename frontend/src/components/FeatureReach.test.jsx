import { cleanup, render, waitFor, act, fireEvent, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, it, expect, vi } from 'vitest';
import FeatureReach, { useFeatureReach } from './FeatureReach';
import { recordFeature } from '../api/neonAccounts';

vi.mock('../api/neonAccounts', () => ({ recordFeature: vi.fn() }));

function Highlight() {
  const report = useFeatureReach();
  return <button onClick={() => report('highlights')}>Watch</button>;
}
function show(path, cloud) {
  render(<MemoryRouter initialEntries={[path]}><FeatureReach cloud={cloud}><Highlight /></FeatureReach></MemoryRouter>);
}
afterEach(() => { cleanup(); vi.clearAllMocks(); });

it('only sends fixed feature names once per day without a URL, query or profile', async () => {
  show('/app?week=16&extra=private', true);
  await waitFor(() => expect(recordFeature).toHaveBeenCalledWith('predictions'));
  fireEvent.click(screen.getByText('Watch'));
  fireEvent.click(screen.getByText('Watch'));
  await waitFor(() => expect(recordFeature.mock.calls).toEqual([['predictions'], ['highlights']]));
});

it('skips browser-only profiles and admin pages', async () => {
  show('/app', false);
  fireEvent.click(screen.getByText('Watch'));
  cleanup();
  show('/admin', true);
  await act(async () => {});
  expect(recordFeature).not.toHaveBeenCalled();
});
