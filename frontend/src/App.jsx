// ==========================================
// File: frontend/src/App.jsx
// Role: Main application shell and routing orchestrator.
// Input Data: Auth session, Route parameters.
// Output Data: Rendered React component tree.
// Dependencies: react, react-router-dom, usePredictionState, useAccounts
// Notes: Initializes the shared prediction state hook at the top level.
// ==========================================

import React, { Suspense, lazy, useState } from 'react';
import {
  BrowserRouter as Router,
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom';
import VisitorPresence from './components/VisitorPresence';
import FeatureReach from './components/FeatureReach';
import FanTheme from './components/FanTheme';
import ErrorBoundary from './components/ErrorBoundary';
import { usePredictionState } from './hooks/usePredictionState';
import { useAccounts } from './hooks/useAccounts';
import { parseSlateLink, slatePath } from './utils/slateLinks';

const AdminActivity = lazy(() => import('./pages/AdminActivity'));
const Dashboard = lazy(() => import('./components/DashBoard/Dashboard'));
const HistoryPage = lazy(() => import('./components/HistoryPage'));
const StatsPage = lazy(() => import('./pages/StatsPage'));
const LandingPage = lazy(() => import('./pages/LandingPage'));

const SettingsPage = lazy(() => import('./pages/ProfilePage'));

function NotFoundPage({ isSignedIn }) {
  return (
    <div className="not-found-page">
      <h1>404</h1>
      <p>The page you requested does not exist in this app shell.</p>
      <a href={isSignedIn ? '/app' : '/'}>{isSignedIn ? 'Return to dashboard' : 'Return to landing'}</a>
    </div>
  );
}

function PredictionAppRoutes({ authSession, onSignOut }) {
  const location = useLocation();
  const navigate = useNavigate();
  const linkedSlate = location.pathname === "/app" ? parseSlateLink(location.search) : null;
  const predictionState = usePredictionState(authSession, linkedSlate);
  const {
    schedule,
    week,
    predictions,
    loading,
    errors,
    current,
    history,
    historySummary,
    historyStatus,
    health,
    seasonContext,
    scheduleLoading,
    scheduleError,
    loadScheduleForWeek,
    setPrediction,
    setLoading,
    setError,
    pushHistory,
    refreshHistory,
    resetHistory,
    count,
  } = predictionState;

  // A new address loads through the route. Retrying the same address only refreshes data.
  function openSlate(season, round) {
    const path = slatePath(season, round);
    if (path === location.pathname + location.search) {
      return loadScheduleForWeek(season, round);
    }
    navigate(path);
  }

  return (
    <Routes>
      <Route
        path="app"
        element={(
          <Dashboard
            authSession={authSession}
            onSignOut={onSignOut}
            schedule={schedule}
            week={week}
            predictions={predictions}
            loading={loading}
            errors={errors}
            scheduleLoading={scheduleLoading}
            scheduleError={scheduleError}
            current={current}
            health={health}
            loadScheduleForWeek={openSlate}
            setPrediction={setPrediction}
            setLoading={setLoading}
            setError={setError}
            pushHistory={pushHistory}
            refreshHistory={refreshHistory}
            seasonContext={seasonContext}
            linkedSlate={linkedSlate}
            linkedTeam={linkedSlate && new URLSearchParams(location.search).get('team')}
          />
        )}
      />
      <Route
        path="history"
        element={(
          <HistoryPage
            schedule={schedule}
            teamMeta={predictionState.teamMeta}
            authSession={authSession}
            onSignOut={onSignOut}
            history={history}
            health={health}
            onClearHistory={resetHistory}
            historyCount={count}
            historySummary={historySummary}
            historyStatus={historyStatus}
            onRefreshHistory={refreshHistory}
          />
        )}
      />
      <Route
        path="stats"
        element={<StatsPage authSession={authSession} onSignOut={onSignOut} />}
      />
      <Route
        path="settings"
        element={<SettingsPage health={health} authSession={authSession} onSignOut={onSignOut} />}
      />
      <Route path="*" element={<NotFoundPage isSignedIn />} />
    </Routes>
  );
}

function ProtectedAppShell({ authSession, onSignOut }) {
  const location = useLocation();

  // Capture only incoming links. An explicit sign-out must not carry one person's route to the next.
  const [incoming] = useState(() => authSession.isAuthenticated ? null : location.pathname + location.search);
  if (!authSession.isAuthenticated) {
    // Keep the admin URL across refreshes and email-app switches.
    if (/^\/admin\/?$/i.test(location.pathname)) {
      return <LandingPage authSession={authSession} adminEntry />;
    }
    return <Navigate to="/" replace state={incoming ? { from: incoming } : null} />;
  }

  return <FanTheme session={authSession}>
    <Suspense fallback={<div role="status">Loading…</div>}>
      <Routes>
        <Route path="admin" element={
          <AdminActivity key={authSession.userId} authSession={authSession} onSignOut={onSignOut} />
        } />
        <Route path="*" element={
          <FeatureReach key={authSession.userId} cloud={authSession.cloud}>
            <PredictionAppRoutes key={authSession.user?.generation} authSession={authSession} onSignOut={onSignOut} />
          </FeatureReach>
        } />
      </Routes>
    </Suspense>
  </FanTheme>;
}

function App() {
  const authSession = useAccounts();
  if (authSession.loading) return <main role="status">Opening account…</main>;

  return (
    <ErrorBoundary>
      <Router>
        <VisitorPresence cloud={authSession.cloud} />
        <div className="app-container">
          {authSession.warning && <div role="alert" className="profile-warning">{authSession.warning}</div>}
          <Suspense fallback={<div role="status" aria-live="polite">Loading...</div>}>
            <Routes>
              <Route
                path="/"
                element={(
                  <LandingPage
                    authSession={authSession}
                    onSignOut={authSession.signOut}
                  />
                )}
              />
              <Route
                path="/*"
                element={(
                  <ProtectedAppShell
                    authSession={authSession}
                    onSignOut={authSession.signOut}
                  />
                )}
              />
            </Routes>
          </Suspense>
        </div>
      </Router>
    </ErrorBoundary>
  );
}

export default App;
