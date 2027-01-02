import React from 'react';
import { compareForecasts, percentage } from './insights.js';
import './intelligence.css';

function when(game) {
  const date = Date.parse(game.as_of ?? game.generated_at ?? game.ts);
  return Number.isFinite(date) ? new Date(date).toLocaleString([], {
    month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  }) : '';
}

function Comparison({ earlier, current, label, delta }) {
  const { away, home } = current;
  const { awayDelta, changes } = delta;
  const gain = Math.abs(awayDelta);
  const leader = awayDelta > 0 ? away : home;
  return <details className="intel-compare">
    <summary>
      <span>Changed since {label}</span>
      {gain >= .05 && <b>{leader} +{gain.toFixed(1)} pp</b>}
    </summary>
    <table aria-label="Forecast comparison">
      <thead><tr><th>Projection</th><th>Earlier</th><th>Preview</th></tr></thead>
      <tbody>
        {['away', 'home'].map(side => <tr key={side}>
          <th scope="row">{current[side]} points</th>
          <td>{earlier[side + '_score'].toFixed(2)}</td><td>{current[side + '_score'].toFixed(2)}</td>
        </tr>)}
        <tr><th scope="row">{away} win</th>
          <td>{percentage(1 - earlier.home_win_probability)}</td>
          <td>{percentage(1 - current.home_win_probability)}</td>
        </tr>
        {changes.includes('range') && <tr><th scope="row">80% range</th>
          {[earlier, current].map((g, i) => <td key={i}>{g.total_interval_80.map(n => n.toFixed(1)).join('–')}</td>)}
        </tr>}
      </tbody>
    </table>
    {changes.length > 0 && <div>Also updated · {changes.join(', ')}</div>}
    {when(earlier) && <div>Earlier · {when(earlier)}</div>}
    {when(current) && <div>Preview · {when(current)}</div>}
    {gain >= .05 && <div>pp = percentage points. The ring marks the earlier forecast.</div>}
  </details>;
}

export default function ForecastBalance({ game, earlier, label = 'the weekly brief' }) {
  const { home, away, home_win_probability: homeChance } = game;
  const awayChance = 1 - homeChance;
  const comparison = compareForecasts(earlier, game);
  const moved = comparison && Math.abs(comparison.awayDelta) >= .05;
  return <div className="intel-balance">
    <div className="intel-split" role="img" aria-label={'Win probability. ' + away + ' ' +
      percentage(awayChance) + ', ' + home + ' ' + percentage(homeChance) + '. Center mark is 50%.'}>
      <b>{away} {percentage(awayChance)}</b><span>Win probability</span><b>{percentage(homeChance)} {home}</b>
      <div className="intel-track" style={{ '--away-share': percentage(awayChance) }}>
        <i />
        {moved && <span style={{ left: percentage(1 - earlier.home_win_probability) }} />}
      </div>
    </div>
    {comparison?.changed
      ? <Comparison earlier={earlier} current={game} label={label} delta={comparison} />
      : comparison && label === 'your earlier forecast' &&
        <div className="intel-same" role="status">Scores and win chances match your earlier forecast.</div>}
  </div>;
}
