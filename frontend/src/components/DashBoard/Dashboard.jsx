import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import IntelligenceLink from "../IntelligenceLink.jsx";
import TeamGrid from "../Card/TeamGrid.jsx";
import TeamLight from './TeamLight';
import { isTeam } from '../../utils/teams';
import NavBar from "../NavBar/NavBar.jsx";
import { predictGame } from "../../api/client.js";
import { buildMatchupKey, buildPredictPayload, getGameWeek, normalizeTeamCode, normalizeMatchup } from "../../utils/gameUtils.js";
import { MAX_WEEK, makeSlateLink } from "../../utils/slateLinks.js";
import "./Dashboard.css";
import { useScorePrompt } from "../ScorePick";
import WeekCoach from "./WeekCoach.jsx";
import WeekCarousel from './WeekCarousel.jsx';

const WeekBrief = lazy(() => import('../../intelligence/WeekBrief.jsx'));
const IntelligencePreview = lazy(() => import('../../intelligence/IntelligencePreview.jsx'));

function formatKickoff(value) {
  if (!value) return "TBD";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "TBD";
  return date.toLocaleString([], {
    weekday: "short",
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function buildSeasonOptions(currentSeason, selectedSeason) {
  const baseSeason = Number.isFinite(Number(currentSeason))
    ? Number(currentSeason)
    : new Date().getFullYear();
  const seasons = new Set([selectedSeason, baseSeason, baseSeason - 1, baseSeason - 2, baseSeason + 1]);
  return Array.from(seasons)
    .filter((value) => Number.isFinite(Number(value)))
    .sort((a, b) => Number(b) - Number(a));
}

export default function Dashboard({
  authSession = null,
  onSignOut,
  schedule = [],
  week = null,
  predictions = {},
  loading = {},
  errors = {},
  pushHistory,
  refreshHistory,
  health = { status: "unknown", reason: null },
  seasonContext = null,
  scheduleLoading = false,
  scheduleError = null,
  loadScheduleForWeek,
  linkedSlate = null,
  linkedTeam = null,
  setPrediction,
  setLoading,
  setError,
}) {
  const [selectedSeason, setSelectedSeason] = useState(
    Number(linkedSlate?.season ?? seasonContext?.current_season ?? new Date().getFullYear())
  );
  const [selectedWeek, setSelectedWeek] = useState(
    Number(linkedSlate?.week ?? week ?? seasonContext?.display_week ?? 1)
  );
  const [isBulkLoading, setIsBulkLoading] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const pickerButton = useRef(null);
  const seasonField = useRef(null);
  useEffect(() => {
    if (pickerOpen) seasonField.current?.focus();
  }, [pickerOpen]);

  const closePicker = () => {
    setPickerOpen(false);
    pickerButton.current?.focus();
  };
  const lastSlateRequest = useRef(null);
  const [shareFeedback, setShareFeedback] = useState("");
  const [manualSlateUrl, setManualSlateUrl] = useState("");
  const safeGames = Array.isArray(schedule) ? schedule : [];
  const safePredictions = predictions && typeof predictions === "object" ? predictions : {};
  const safeLoading = loading && typeof loading === "object" ? loading : {};
  const safeErrors = errors && typeof errors === "object" ? errors : {};
  const userId = (authSession?.local || authSession?.cloud) ? null : authSession?.userId || null;

  // Browser history can change the active schedule without a button press.
  useEffect(() => {
    setPickerOpen(false);
    lastSlateRequest.current = null;
    setShareFeedback("");
    setManualSlateUrl("");
  }, [linkedSlate?.season, linkedSlate?.week]);

  const loadedSeason = Number(safeGames[0]?.season ?? seasonContext?.current_season);
  const weekValue = getGameWeek(safeGames[0]) ?? week ?? seasonContext?.display_week;
  const saveWeek = authSession?.saveWeek;
  useEffect(() => {
    if (safeGames.length && !scheduleLoading && !scheduleError && loadedSeason > 0 && weekValue > 0) {
      saveWeek?.(loadedSeason, Number(weekValue));
    }
  }, [loadedSeason, weekValue, scheduleLoading, scheduleError, safeGames.length, saveWeek]);
  const weekLabel = weekValue > 0 ? `Week ${weekValue}` : "Upcoming";

  useEffect(() => {
    if (scheduleLoading) return;
    if (loadedSeason > 0) setSelectedSeason(loadedSeason);
    if (weekValue > 0) setSelectedWeek(Number(weekValue));
  }, [loadedSeason, weekValue, scheduleLoading]);

  const canStepWeek = Number.isInteger(loadedSeason) && loadedSeason > 0
    && Number.isInteger(Number(weekValue)) && Number(weekValue) >= 1
    && Number(weekValue) <= MAX_WEEK && typeof loadScheduleForWeek === "function";
  const requestSlate = (season, round) => {
    if (typeof loadScheduleForWeek !== "function") return;
    setPickerOpen(false);
    lastSlateRequest.current = [season, round];
    setShareFeedback("");
    setManualSlateUrl("");
    return loadScheduleForWeek(season, round);
  };
  const stepWeek = (offset) => {
    if (!canStepWeek || scheduleLoading) return;
    const target = Number(weekValue) + offset;
    if (target >= 1 && target <= MAX_WEEK) void requestSlate(loadedSeason, target);
  };
  const firstKickoff = safeGames[0]?.kickoff;
  const gameCount = `${safeGames.length} game${safeGames.length === 1 ? "" : "s"}`;
  const start = formatKickoff(firstKickoff);
  const shortStart = start === 'TBD' ? null : new Date(firstKickoff).toLocaleDateString([], { month: 'short', day: 'numeric' });
  const loadingLabel = linkedSlate
    ? `Fetching ${linkedSlate.season} Week ${linkedSlate.week}` : "Finding upcoming games…";
  const healthyService = health?.status === "healthy";
  const seasonOptions = useMemo(
    () => buildSeasonOptions(seasonContext?.current_season, selectedSeason),
    [seasonContext?.current_season, selectedSeason]
  );
  const loadRequestedSlate = (event) => {
    event.preventDefault();
    closePicker();
    requestSlate(selectedSeason, selectedWeek);
  };
  const loadNextSlate = () => requestSlate(null, null);
  const retrySlate = () => requestSlate(...(lastSlateRequest.current
    ?? (linkedSlate ? [linkedSlate.season, linkedSlate.week] : [null, null])));
  const copySlate = async () => {
    closePicker();
    const url = makeSlateLink(window.location.origin, loadedSeason, Number(weekValue));
    try {
      await navigator.clipboard.writeText(url);
      setManualSlateUrl("");
      setShareFeedback("Week link copied.");
    } catch {
      setManualSlateUrl(url);
      setShareFeedback("Copy the link below.");
    }
  };

  const [offerPick, pickPrompt, concealed] = useScorePrompt(authSession?.savePick);
  const [selection, setSelection] = useState(null);
  const previewKey = selection?.key;
  useEffect(() => {
    setSelection(null);
    if (!linkedTeam || scheduleLoading || !linkedSlate || linkedSlate.season !== loadedSeason
        || linkedSlate.week !== Number(weekValue)) return;
    const team = normalizeTeamCode(linkedTeam);
    const game = safeGames.map(normalizeMatchup).find(row =>
      [row.away_team, row.home_team].includes(team) && Date.parse(row.kickoff) > Date.now());
    if (game) setSelection({ key: buildMatchupKey(game) });
  }, [linkedTeam, linkedSlate?.season, linkedSlate?.week, loadedSeason, weekValue, scheduleLoading]);
  const preview = previewKey && !scheduleLoading && !scheduleError && !concealed.size
    && safeGames.find(row => buildMatchupKey(row) === previewKey);
  const openPreview = (game, weekly) => setSelection({ key: buildMatchupKey(game), weekly });
  const slateRevision = useRef(0);
  useEffect(() => {
    slateRevision.current++;
  }, [loadedSeason, weekValue, scheduleLoading]);

  const onPredict = async (game, { bulk = false, coachForecast } = {}) => {
    const revision = slateRevision.current;
    const key = buildMatchupKey(game);
    if (!key || safeLoading[key]) return;

    setError?.(key, null);
    setLoading?.(key, true);

    try {
      const payload = buildPredictPayload(game);
      if (authSession?.cloud || authSession?.local) {
        const retry = safePredictions[key]?.retrySnapshot;
        const forecast = retry ?? coachForecast ?? await predictGame(payload, null, { local: true });
        if (buildMatchupKey(forecast) !== key) throw Error("Forecast does not match this game.");
        const kind = retry?.kind ?? (new Date(game.kickoff).getTime() > Date.now() ? 'pregame' : 'replay');
        const snapshot = { ...forecast, kickoff: game.kickoff, kind };
        const result = await authSession.saveForecast(snapshot, kind);
        if (!result.ok) {
          setPrediction?.(key, { ...forecast, retrySnapshot: snapshot, saveError: result.message });
          return;
        }
        const saved = result.saved;
        setPrediction?.(key, authSession.cloud ? saved : { ...saved, kind: undefined });
        if (!bulk && revision === slateRevision.current) {
          offerPick({ ...game, ...saved });
        }
        return;
      }
      const prediction = await predictGame(payload, userId);
      const predictionKey = buildMatchupKey(prediction);
      setPrediction?.(key, prediction);
      if (predictionKey && predictionKey !== key) setPrediction?.(predictionKey, prediction);
      let refreshedFromServer = false;
      if (typeof refreshHistory === "function") {
        try {
          await refreshHistory();
          refreshedFromServer = true;
        } catch (refreshError) {
          console.warn("History refresh failed after prediction", refreshError);
        }
      }
      if (!refreshedFromServer && typeof pushHistory === "function") {
        pushHistory(prediction);
      }
    } catch (error) {
      const detail =
        error?.body?.detail?.message ||
        error?.body?.error?.message ||
        error?.body?.detail ||
        error?.message ||
        "Prediction failed";
      setError?.(key, detail);
    } finally {
      setLoading?.(key, false);
    }
  };

  async function runWithLimit(items, limit, worker) {
    const queue = [...items];
    const workers = Array.from({ length: Math.max(1, limit) }, async () => {
      while (queue.length) {
        const item = queue.shift();
        if (item == null) return;
        await worker(item);
      }
    });
    await Promise.all(workers);
  }

  const onPredictAll = async (targetGames = null) => {
    if (isBulkLoading) return;
    const sourceGames = Array.isArray(targetGames) ? targetGames : safeGames;
    setIsBulkLoading(true);
    try {
      const targets = sourceGames.filter((game) => {
        const key = buildMatchupKey(game);
        return key && !safePredictions[key] && !safeLoading[key];
      });
      await runWithLimit(targets, 4, game => onPredict(game, { bulk: true }));
    } finally {
      setIsBulkLoading(false);
    }
  };

  const onReset = (gameOrMatchup) => {
    const key = buildMatchupKey(gameOrMatchup);
    if (!key) return;
    setPrediction?.(key, null);
    setError?.(key, null);
    setLoading?.(key, false);
  };

  return (
    <>
      <NavBar
        authSession={authSession}
        onSignOut={onSignOut}
        state={{
          health,
          healthLabel: healthyService ? "Service: Live" : `Service: ${health?.status ?? "unknown"}`,
        }}
      />

      <main className="dashboard" aria-label="NFL Predict Dashboard">
        <section className="dashboard__hero" onKeyDown={(event) => {
          if (event.key === "Escape" && pickerOpen && !event.target.closest(".week-coach")) closePicker();
        }}>
          {authSession?.cloud && isTeam(authSession.user?.team)
            ? <TeamLight team={authSession.user.team} />
            : <div className="dashboard__backdrop" aria-hidden="true" />}
          <div className="dashboard__titleWrap">
            <div className="dashboard__seasonRow">
              <p className="dashboard__kicker">{!scheduleLoading && loadedSeason > 0 ? `${loadedSeason} season` : "NFL Predict"}</p>
              <IntelligenceLink compact season={safeGames.length ? loadedSeason : null} week={weekValue} />
            </div>
            <h1 className="dashboard__title" aria-label={scheduleLoading ? "Loading schedule…" : `${weekLabel} predictions`}>
              <button type="button" className="dashboard__picker" aria-label="Jump to week" title="Jump to week"
                ref={pickerButton} disabled={scheduleLoading} aria-expanded={pickerOpen}
                aria-controls="week-picker" onClick={() => setPickerOpen(!pickerOpen)}>
                {scheduleLoading ? "Loading…" : weekLabel}
                <svg aria-hidden="true" viewBox="0 0 24 24"><path d="m6 9 6 6 6-6" /></svg>
              </button>
            </h1>
            {canStepWeek && (
              <div className="dashboard__weekNav" role="group" aria-label="Browse weeks">
                <button type="button" className="dashboard__btn"
                  disabled={scheduleLoading || Number(weekValue) <= 1}
                  aria-label="Previous week" title="Previous week" onClick={() => stepWeek(-1)}>
                  <svg aria-hidden="true" viewBox="0 0 24 24"><polyline points="15 6 9 12 15 18" /></svg>
                </button>
                <button type="button" className="dashboard__btn"
                  disabled={scheduleLoading || Number(weekValue) >= MAX_WEEK}
                  aria-label="Next week" title="Next week" onClick={() => stepWeek(1)}>
                  <svg aria-hidden="true" viewBox="0 0 24 24"><polyline points="9 6 15 12 9 18" /></svg>
                </button>
                <span className="dashboard__weekScale" aria-hidden="true">
                  {Array.from({ length: MAX_WEEK }, (_, index) => (
                    <i key={index} data-current={index + 1 === Number(weekValue)} />
                  ))}
                </span>
              </div>
            )}
          </div>
          <p className="dashboard__subtitle" aria-live="polite">
              {scheduleLoading ? loadingLabel : scheduleError ? "Schedule unavailable" : <>
                {gameCount}
                {shortStart && <>
                  <span className="dashboard__fullStart"> · Starts {start}</span>
                  <span className="dashboard__shortStart"> · {shortStart}</span>
                </>}
              </>}
          </p>

          <div className="dashboard__tools">
            {canStepWeek && !scheduleLoading && !scheduleError && safeGames.length > 0 && (
              <WeekCoach key={`${userId}-${loadedSeason}-${weekValue}`}
                season={loadedSeason} week={Number(weekValue)} userId={userId}
                concealed={concealed}
                onForecast={forecast => {
                  const game = safeGames.find(item => buildMatchupKey(item) === buildMatchupKey(forecast));
                  if (game && authSession?.savePick && Date.parse(game.kickoff) > Date.now()) {
                    return onPredict(game, { coachForecast: forecast });
                  }
                }} />
            )}
          </div>
          <form className="dashboard__controlGroup" id="week-picker" hidden={!pickerOpen}
            onSubmit={loadRequestedSlate} aria-label="Choose season and week">
            <label className="dashboard__control">
              <span>Season</span>
              <select ref={seasonField}
                disabled={scheduleLoading}
                value={scheduleLoading && linkedSlate ? linkedSlate.season : selectedSeason}
                onChange={(event) => setSelectedSeason(Number(event.target.value))}
              >
                {seasonOptions.map((seasonOption) => (
                  <option key={seasonOption} value={seasonOption}>
                    {seasonOption}
                  </option>
                ))}
              </select>
            </label>

            <label className="dashboard__control">
              <span>Week</span>
              <select
                disabled={scheduleLoading}
                value={scheduleLoading && linkedSlate ? linkedSlate.week : selectedWeek}
                onChange={(event) => setSelectedWeek(Number(event.target.value))}
              >
                {Array.from({ length: MAX_WEEK }, (_, index) => index + 1).map((weekOption) => (
                  <option key={weekOption} value={weekOption}>
                    Week {weekOption}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="submit"
              className="dashboard__btn"
              disabled={scheduleLoading}
              aria-busy={scheduleLoading}
            >
              {scheduleLoading ? "Loading..." : "Show games"}
            </button>
            <div className="dashboard__weekLinks">
              <button
                type="button"
                className="dashboard__btn dashboard__utility"
                aria-label="Upcoming games" onClick={() => { closePicker(); loadNextSlate(); }}
                disabled={scheduleLoading}
              >
                <svg aria-hidden="true" viewBox="0 0 24 24">
                  <rect x="3" y="5" width="18" height="16" rx="3" />
                  <path d="M7 3v4m10-4v4M3 10h18m-13 5h3" />
                </svg>
                Upcoming
              </button>
              {canStepWeek && safeGames.length > 0 && (
                <button type="button" className="dashboard__btn dashboard__utility"
                  aria-label="Copy week link" title="Copy week link" onClick={copySlate} disabled={scheduleLoading}>
                  <svg aria-hidden="true" viewBox="0 0 24 24">
                    <path d="M10 13a4 4 0 0 0 6 0l4-4a4.25 4.25 0 0 0-6-6l-2 2M14 11a4 4 0 0 0-6 0l-4 4a4.25 4.25 0 0 0 6 6l2-2" />
                  </svg>
                  Copy link
                </button>
              )}
            </div>
          </form>

          <div className="dashboard__share" role="status">
            {shareFeedback}
            {manualSlateUrl && <input aria-label="Weekly schedule link" readOnly value={manualSlateUrl}
              onFocus={(event) => event.target.select()} />}
          </div>
          {!scheduleLoading && !scheduleError && safeGames[0]?.away_team && (
            <Suspense fallback={null}>
              <WeekBrief key={loadedSeason + '-' + weekValue} concealed={concealed.size > 0}
                season={loadedSeason} week={Number(weekValue)} schedule={safeGames} onPreview={openPreview} />
            </Suspense>
          )}
        </section>

        {!scheduleLoading && !scheduleError && safeGames[0]?.away_team &&
          <WeekCarousel schedule={safeGames} />}

        {scheduleError ? (
          <section className="dashboard__notice dashboard__notice--error" role="alert">
            <p>
              <strong>Schedule load failed:</strong> {scheduleError}
            </p>
            <button type="button" className="dashboard__btn" onClick={retrySlate} disabled={scheduleLoading}>
              Retry this schedule
            </button>
          </section>
        ) : null}

        {["degraded", "unhealthy"].includes(health?.status) ? (
          <section className="dashboard__notice" role="status">
            <p>
              <strong>New forecasts may be unavailable.</strong> You can still browse the schedule and your history.
            </p>
          </section>
        ) : null}

        {scheduleLoading || scheduleError ? null : safeGames.length === 0 ? (
          <section className="dashboard__notice" aria-label="No scheduled games">
            <p>{canStepWeek ? `No games are available for ${loadedSeason} Week ${weekValue}.`
              : "No upcoming games yet. Choose a season and week to browse past games."}</p>
            {canStepWeek && <button type="button" className="dashboard__btn" onClick={loadNextSlate}>Go to upcoming games</button>}
          </section>
        ) : (
          <TeamGrid
            key={authSession?.userId}
            profileId={authSession?.userId}
            week={weekValue ?? selectedWeek}
            games={safeGames}
            predictions={safePredictions}
            concealed={concealed}
            loading={safeLoading}
            errors={safeErrors}
            onPredict={onPredict}
            onPreview={openPreview}
            onReset={onReset}
            onPredictAll={onPredictAll}
            isBulkLoading={isBulkLoading}
          />
        )}

      </main>
      {preview && <Suspense fallback={<div role="status">Opening preview…</div>}>
        <IntelligencePreview key={previewKey} matchup={normalizeMatchup(preview)}
          weekly={selection.weekly} earlier={safePredictions[previewKey]} onClose={() => setSelection(null)} />
      </Suspense>}
      {pickPrompt}
    </>
  );
}
