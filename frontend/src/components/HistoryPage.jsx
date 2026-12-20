import React, { useState } from 'react';
import HistoryChart from './HistoryChart.jsx';
import NavBar from './NavBar/NavBar.jsx';

export default function HistoryPage({
  authSession,
  onSignOut,
  history = [],
  historySummary = null,
  historyStatus = "ready",
  onRefreshHistory,
  health,
  onClearHistory,
  historyCount = 0,
}) {
  const safeHistory = Array.isArray(history) ? history : [];
  const safeCount = Number.isFinite(Number(historyCount))
    ? Number(historyCount)
    : safeHistory.length;
  const [clearState, setClearState] = useState({ status: 'idle', message: '' });

  const [confirmClear, setConfirmClear] = useState(false);

  const handleClearHistory = async () => {
    if (safeCount === 0 || clearState.status === 'loading') return;

    setClearState({ status: 'loading', message: 'Clearing saved prediction history...' });
    try {
      await onClearHistory();
      setConfirmClear(false);
      setClearState({
        status: 'success',
        message: 'Prediction history was cleared for this signed-in profile.',
      });
    } catch (error) {
      setClearState({
        status: 'error',
        message: error?.message || 'Could not clear saved history. Try again after the backend is available.',
      });
    }
  };

  return (
    <>
      <NavBar
        authSession={authSession}
        onSignOut={onSignOut}
        state={{
          health,
          title: 'Prediction History',
          heroSubtitle: 'Review saved forecasts, filter resolved results, and compare your calls to final scores.',
          subtitle: `${safeCount} saved prediction${safeCount === 1 ? '' : 's'}`,
          healthLabel:
            health?.status === 'healthy'
              ? 'Service: Live'
              : `Service: ${health?.status ?? 'unknown'}`,
        }}
      />

      <main aria-label="Prediction history">
        {historyStatus === "error" && (
          <section className="history-controls" aria-label="History unavailable">
            <div role="status">
              <strong>Couldn’t load saved predictions.</strong>
              {safeHistory.length > 0 && <p>Showing the predictions already on this device.</p>}
            </div>
            <button type="button" className="clear-history-button" onClick={() => onRefreshHistory?.().catch(() => {})}>Retry history</button>
          </section>
        )}
        {historyStatus === "loading" && <p className="history-controls" role="status">Loading saved predictions…</p>}
        {(safeHistory.length > 0 || historyStatus === "ready") && (
          <HistoryChart history={safeHistory} summary={historySummary} />
        )}
        {safeCount > 0 && historyStatus === "ready" && typeof onClearHistory === 'function' && (
          <section className="history-controls" aria-label="Manage prediction history">
            {confirmClear ? (
              <>
                <div className="history-controls__copy">
                  <strong>Clear saved predictions?</strong>
                  <span>This removes server-backed history for this profile and can’t be undone.</span>
                </div>
                <div className="history-controls__actions">
                  <button type="button" onClick={() => setConfirmClear(false)} disabled={clearState.status === 'loading'}>
                    Cancel
                  </button>
                  <button type="button" className="clear-history-button" onClick={handleClearHistory} disabled={clearState.status === 'loading'}>
                    {clearState.status === 'loading' ? 'Clearing…' : 'Yes, clear history'}
                  </button>
                </div>
              </>
            ) : (
              <button type="button" className="clear-history-button" onClick={() => setConfirmClear(true)}>
                Clear saved history
              </button>
            )}
          </section>
        )}
        {clearState.message && (
          <p className={`history-controls__status history-controls__status--${clearState.status}`}
            role={clearState.status === 'error' ? 'alert' : 'status'}>
            {clearState.message}
          </p>
        )}
      </main>
    </>
  );
}
