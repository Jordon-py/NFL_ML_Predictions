import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { expect, it, vi } from 'vitest';
import HistoryPage from './HistoryPage.jsx';

it('requires explicit confirmation before removing saved history', async () => {
  const clear = vi.fn().mockResolvedValue(undefined);
  render(<MemoryRouter><HistoryPage historyCount={1}
    history={[{ home_team: 'BUF', away_team: 'KC' }]} onClearHistory={clear} /></MemoryRouter>);
  fireEvent.click(screen.getByRole('button', { name: 'Clear saved history' }));
  expect(clear).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(clear).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Clear saved history' }));
  fireEvent.click(screen.getByRole('button', { name: 'Yes, clear history' }));
  await waitFor(() => expect(clear).toHaveBeenCalledOnce());
  expect(await screen.findByText(/history was cleared/)).toBeTruthy();
});

it("shows a retry instead of falsely showing empty history after a failed request", () => {
  const retry = vi.fn().mockResolvedValue([]);
  const { unmount } = render(<MemoryRouter><HistoryPage historyStatus="error" onRefreshHistory={retry} /></MemoryRouter>);
  expect(screen.getByText(/Couldn’t load saved predictions/)).toBeTruthy();
  expect(screen.queryByText(/No saved predictions yet/)).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Retry history" }));
  expect(retry).toHaveBeenCalledOnce();
  unmount();
});
