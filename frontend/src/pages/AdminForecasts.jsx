import { useEffect, useId, useRef, useState } from 'react';
import { loadModelForecasts } from '../api/neonAccounts';
import { getCompletedScores } from '../api/client';
import { resolveScores } from '../utils/competition';
import { chartSeries, gradeForecasts } from '../utils/forecastReport';
import './AdminForecasts.css';

const rate = value => Number((value * 100).toFixed(1)) + '%';
const signed = n => n > 0 ? '+' + n : String(n).replace('-', '−');

function AccuracyDial({ correct, missed }) {
  const id = useId();
  const n = correct + missed;
  const share = correct / n;
  // Keep the ring proportional even for a whole season of games.
  const gap = Math.min(1.3, 40 / n);
  const slices = n <= 32 ? Array.from({ length: n }, (_, i) => [i < correct, 100 * i / n, 100 / n])
    : [[true, 0, share * 100], [false, share * 100, (1 - share) * 100]];
  return <div className="accuracy-dial" aria-label={rate(share) + ' correct'} role="img">
    <svg viewBox="0 0 240 240" aria-hidden="true">
      <defs>
        <linearGradient id={id + 'hit'} x1="0" y1="0" x2="1" y2="1">
          <stop stopColor="var(--hit)" /><stop offset="1" stopColor="var(--ocean)" />
        </linearGradient>
        <linearGradient id={id + 'miss'} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="var(--miss)" /><stop offset="1" stopColor="var(--sun)" />
        </linearGradient>
      </defs>
      <circle cx="120" cy="120" r="115" fill="none" stroke="var(--mist)" opacity=".5" strokeWidth="3" pathLength="120" strokeDasharray=".18 .82" />
      <circle cx="120" cy="120" r="84" fill="none" stroke="var(--rule)" />
      <g transform="rotate(-90 120 120)" fill="none" strokeWidth="18">
        {slices.map(([hit, start, length], i) => length > 0 && <circle key={i} cx="120" cy="120" r="98"
          pathLength="100" stroke={'url(#' + id + (hit ? 'hit' : 'miss') + ')'}
          strokeDasharray={Math.max(0, length - gap) + ' 100'} strokeDashoffset={-start - gap / 2} />)}
      </g>
    </svg>
    <div><strong>{rate(share)}</strong><span>{correct} of {n} correct</span></div>
  </div>;
}

function MarginChart({ games, metric, setMetric, filter, clear }) {
  const [selection, select] = useState(null);
  const track = useRef(null);
  const { points, ticks, position, mae } = chartSeries(games, metric);
  const item = points.find(p => p.game === selection) || points[0];
  const margin = metric === 'margin';
  const value = v => margin ? signed(v) : String(v);
  const label = p => p.week + ', ' + p.matchup + ', picked ' + p.pick + ', ' + p.outcome
    + ', projected ' + value(p.forecast.toFixed(1)) + ', actual ' + value(p.actual);
  const error = p => Math.abs(p.forecast - p.actual);
  const largest = points.reduce((best, p, i) => error(p) > error(points[best]) ? i : best, 0);
  // Keep the selected matchup visible when the ordering changes on small screens.
  useEffect(() => {
    const column = track.current.querySelector('[aria-pressed="true"]');
    if (column) track.current.scrollLeft = column.offsetLeft - (track.current.clientWidth - column.offsetWidth) / 2;
  }, [metric]);
  function step(index) {
    const buttons = track.current.querySelectorAll('button');
    buttons[Math.max(0, Math.min(index, buttons.length - 1))].focus();
  }
  return <section className="activity-card forecast-plot">
    <div className="activity-heading">
      <h3>Projection vs. final</h3>
      <div className="forecast-mode" role="group" aria-label="Score comparison">
        {['margin', 'total'].map(key => <button key={key} aria-pressed={key === metric}
          onClick={() => setMetric(key)}>{key === 'margin' ? 'Margin' : 'Total'}</button>)}
      </div>
    </div>
    <div className="forecast-legend">
      <span className="forecast-key">Projected</span><span className="final-key">Final · correct</span>
      <span className="miss-key">Final · missed</span>
      <span>Mean absolute error <b>{mae.toFixed(1)} pts</b></span>
    </div>
    <div className="plot-area">
      <div className="plot-axis" aria-hidden="true">{ticks.map(t =>
        <span key={t} style={{ top: position(t) }}>{value(t)}</span>)}</div>
      <div className="plot-scroll" ref={track}>
        <div className="plot-field" style={{ '--games': points.length }}>
          {ticks.map(t => <i key={t} className={t === 0 ? 'baseline' : ''} style={{ top: position(t) }} />)}
          {points.map((p, index) => <button key={p.game} title={label(p)}
            className={p.outcome} aria-label={label(p)} aria-pressed={p.game === item.game}
            tabIndex={item.game === p.game ? 0 : -1}
            onFocus={() => select(p.game)} onClick={() => select(p.game)}
            onKeyDown={event => {
              if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
              event.preventDefault();
              step({ ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: points.length - 1 }[event.key]);
            }}>
            <i className="plot-stem" style={{ top: position(Math.max(p.forecast, p.actual)),
              bottom: 'calc(100% - ' + position(Math.min(p.forecast, p.actual)) + ')' }} />
            <i className="plot-final" style={{ top: position(p.actual) }} />
            <i className="plot-prediction" style={{ top: position(p.forecast) }} />
            <span>{p.pick}</span>
          </button>)}
        </div>
      </div>
    </div>
    <div className={'game-inspect ' + item.outcome} aria-live="polite" aria-atomic="true">
      <div><strong>{item.matchup}</strong><small>{item.week}</small></div>
      <div><strong>{item.pick} · {rate(item.chance)}</strong><small>{item.outcome === 'correct' ? 'Correct pick' : 'Missed pick'}</small></div>
      <div><strong>{item.final.away} – {item.final.home}</strong><small>Final score</small></div>
      <div><strong>{value(item.forecast.toFixed(1))} → {value(item.actual)}</strong><small>{margin ? 'Margin' : 'Total'} in points</small></div>
    </div>
    <div className="plot-help">
      <p>{margin ? 'Margin from the pick’s side. Negative means it lost.' : 'Total points scored by both teams.'}</p>
      <button onClick={() => step(largest)}>Largest gap ↗</button>
      {filter && <button onClick={clear}>Show all games</button>}
    </div>
  </section>;
}

function WeekReport({ rows }) {
  const [filter, setFilter] = useState('');
  const [metric, setMetric] = useState('margin');
  const count = outcome => rows.filter(r => r.outcome === outcome).length;
  const correct = count('correct'), missed = count('missed');
  const games = rows.filter(row => row.final && (!filter || row.outcome === filter));
  if (!correct && !missed) return <p className="activity-card">No winners to grade. {count('unscored')} without a verified final · {count('tie')} tied.</p>;
  return <div className="forecast-grid">
    <section className="activity-card forecast-dial-card">
      <h3>Winner accuracy</h3>
      <AccuracyDial correct={correct} missed={missed} />
      <div className="forecast-counts" role="group" aria-label="Filter projection chart">
        {['correct', 'missed'].map(key => <button key={key} className={key}
          aria-pressed={filter === key} disabled={!count(key)} onClick={() => setFilter(filter === key ? '' : key)}>
          <b>{count(key)}</b> {key === 'correct' ? 'Correct' : 'Missed'}
        </button>)}
      </div>
      <p>{count('unscored')} without a final · {count('tie')} tied</p>
    </section>
    <MarginChart key={filter} games={games} metric={metric} setMetric={setMetric} filter={filter} clear={() => setFilter('')} />
  </div>;
}

function ForecastView({ rows, partial }) {
  const [week, select] = useState('');
  const weeks = [...new Set(rows.map(r => r.week))].sort((a, b) => b.localeCompare(a, 'en', { numeric: true }));
  const subset = week ? rows.filter(row => row.week === week) : rows;
  return <section className="model-report" aria-label="Model performance">
    <div className="activity-heading">
      <h2>Model performance</h2>
      <select aria-label="Forecast week" value={week} onChange={e => select(e.target.value)}>
        <option value="">All saved weeks</option>
        {weeks.map(w => <option key={w}>{w}</option>)}
      </select>
    </div>
    {partial && <p role="status">Some finals are unavailable or conflicting. Refresh to retry.</p>}
    {rows.length ? <WeekReport key={week} rows={subset} /> : <p>No eligible pregame forecasts saved yet.</p>}
    <p className="forecast-method">One forecast per matchup, using the latest saved before kickoff. Accuracy counts the higher-probability team winning. Replays, ties and unconfirmed results are excluded.</p>
  </section>;
}

export default function AdminForecasts({ onDenied }) {
  const [report, setReport] = useState(null);
  useEffect(() => {
    let current = true;
    async function load() {
      const forecasts = await loadModelForecasts();
      if (!current) return;
      const keys = Object.fromEntries(forecasts.map(f => [f.game, false]));
      const { scores, partial } = await resolveScores(keys, getCompletedScores);
      if (current) setReport({ rows: gradeForecasts(forecasts, scores), partial });
    }
    load().catch(error => {
      if (!current) return;
      if (error?.code === '42501') onDenied();
      else setReport(false);
    });
    return () => { current = false; };
  }, [onDenied]);
  if (!report) return <p className="week-status" role="status">{report === null
    ? 'Matching forecasts to finals…' : 'Model report unavailable. Refresh to retry.'}</p>;
  return <ForecastView {...report} />;
}
