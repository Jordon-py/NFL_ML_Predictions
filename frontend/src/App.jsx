// ==========================================
// File: frontend/src/App.jsx
// Role: Main application shell and routing orchestrator.
// Input Data: Auth session, Route parameters.
// Output Data: Rendered React component tree.
// Dependencies: react, react-router-dom, usePredictionState, useAuthSession
// Notes: Initializes the shared prediction state hook at the top level.
// ==========================================

import React, { Suspense, lazy } from 'react';
import {
  BrowserRouter as Router,
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom';
import ErrorBoundary from './components/ErrorBoundary';
import { usePredictionState } from './hooks/usePredictionState';
import { useAuthSession } from './hooks/useAuthSession';
import NavBar from './components/NavBar/NavBar';
import { parseSlateLink, slatePath } from './utils/slateLinks';

const Dashboard = lazy(() => import('./components/DashBoard/Dashboard'));
const HistoryPage = lazy(() => import('./components/HistoryPage'));
const StatsPage = lazy(() => import('./pages/StatsPage'));
const LandingPage = lazy(() => import('./pages/LandingPage'));

function SettingsPage({ authSession, onSignOut }) {
  return (
    <div className="settings-page-shell">
      <NavBar authSession={authSession} onSignOut={onSignOut} />
      <main className="settings-page">
        <div className="settings-page__card">
          <p className="settings-page__eyebrow">Account</p>
          <h1>Keep your forecasting workspace organized.</h1>
          <p>
            Your recent forecasts stay tied to this email on this device, so you can return to
            the dashboard, review history, and pick up where you left off.
          </p>
          <p>
            When you are finished, sign out to clear the active session and start fresh the next
            time you open the app.
          </p>
        </div>
      </main>
    </div>
  );
}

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
          />
        )}
      />
      <Route
        path="history"
        element={(
          <HistoryPage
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
        element={<SettingsPage authSession={authSession} onSignOut={onSignOut} />}
      />
      <Route path="*" element={<NotFoundPage isSignedIn />} />
    </Routes>
  );
}

function ProtectedAppShell({ authSession, onSignOut }) {
  const location = useLocation();

  // Redirect anonymous visitors back to the landing page while preserving the intent.
  if (!authSession.isAuthenticated) {
    return <Navigate to="/" replace state={{ from: location.pathname + location.search }} />;
  }

  return <PredictionAppRoutes authSession={authSession} onSignOut={onSignOut} />;
}

function App() {
  const authSession = useAuthSession();

  return (
    <ErrorBoundary>
      <Router>
        <div className="app-container">
          <Suspense fallback={<div role="status" aria-live="polite">Loading...</div>}>
            <Routes>
              <Route
                path="/"
                element={(
                  <LandingPage
                    authSession={authSession}
                    onSignIn={authSession.signIn}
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
