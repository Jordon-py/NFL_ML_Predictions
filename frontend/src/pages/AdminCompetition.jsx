import { useEffect, useState } from 'react';
import { loadCompetition } from '../api/neonAccounts';
import { getCompletedScores, getScheduleForWeek } from '../api/client';
import { resolveScores } from '../utils/competition';
import { teamAccent, teamInfo } from '../utils/teams';
import './AdminCompetition.css';

const number = n => n.toLocaleString('en-US');
const teamLabel = code => teamInfo(code)?.name || 'No favorite';
const pct = (n, total) => total ? (100 * n / total).toFixed(1).replace(/\.0$/, '') + '%' : '—';

function HeadToHead({ fans, partial }) {
  const sum = field => fans.reduce((total, row) => total + row[field], 0);
  const wins = sum('wins'), model = sum('losses'), draws = sum('draws');
  const graded = wins + model + draws;
  const identical = sum('identical');
  const groups = [['Fans', wins, 'var(--aqua)'], ['Draws', draws, 'var(--mist)'], ['Model', model, 'var(--warm)']];
  return <section className="activity-card duel">
    <h2>Fans vs. model</h2>
    <p>{number(graded)} scored · {number(sum('picks') - graded)} unscored</p>
    <div className="duel-results">
      {groups.map(([label, n, color]) => <div key={label} style={{ '--tone': color }}>
        <span>{label}</span><b>{number(n)}</b><small>{pct(n, graded)}</small>
      </div>)}
    </div>
    {graded > 0 && <div className="duel-track" aria-hidden="true">
      {groups.map(([label, n, color]) => n > 0 && <i key={label} style={{ flex: n, background: color }} />)}
    </div>}
    {draws > 0 && <p className="draw-breakdown">Of {number(draws)} {draws === 1 ? 'draw' : 'draws'}, <b>{number(identical)}</b> matched the model’s exact prediction.</p>}
    {partial && <p role="status">Some scores are unavailable or conflicting. Refresh to retry.</p>}
    <p>Each pregame pick faces its saved model score. The smaller combined miss across both teams wins. Equal misses draw.</p>
    <p>Unscored picks need a final score and a verified pregame save. Replays never compete.</p>
  </section>;
}

function FanReport({ fans, partial }) {
  const [filter, setFilter] = useState('');
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const teams = new Map();
  for (const fan of fans) {
    const code = fan.team || 'none';
    teams.set(code, (teams.get(code) || 0) + 1);
  }
  const ranked = [...teams].sort(([a, n], [b, m]) => m - n || a.localeCompare(b));
  const matching = fans.filter(fan => (!filter || (fan.team || 'none') === filter)
    && fan.name.toLowerCase().includes(query.trim().toLowerCase()));
  return <section className="competition" aria-label="Fan insights">
    <div className="activity-heading">
      <h2>Fan insights</h2><p>All retained saves · Current favorites</p>
    </div>
    <div className="competition-grid">
      <HeadToHead fans={fans} partial={partial} />
      <section className="activity-card favorites">
        <h2>Favorite teams</h2>
        <p>{fans.length - (teams.get('none') || 0)} of {fans.length} profiles chose a team. Select a row to see fans.</p>
        <div className="team-bars">
          {ranked.map(([code, n]) => <button key={code} aria-pressed={filter === code}
            onClick={() => { setFilter(filter === code ? '' : code); setQuery(''); setOpen(true); }}>
            <span>{teamLabel(code)}</span><b>{number(n)}</b><small>{pct(n, fans.length)}</small>
            <span className="team-track" aria-hidden="true"><i style={{ width: pct(n, fans.length), '--club': teamAccent(code) }} /></span>
          </button>)}
        </div>
      </section>
    </div>
    <details className="activity-card roster" open={open} onToggle={e => setOpen(e.currentTarget.open)}>
      <summary>Fan records · {number(matching.length)}{filter && ' · ' + teamLabel(filter)}</summary>
      <div className="roster-tools">
        <input aria-label="Search display names" type="search" placeholder="Search fans" value={query}
          onChange={e => setQuery(e.target.value)} />
        <button disabled={!filter && !query} onClick={() => { setQuery(''); setFilter(''); }}>Reset</button>
      </div>
      <p>One row per account. Wins and losses are from the fan’s perspective.</p>
      {!matching.length ? <p role="status">No matching profiles.</p> :
        <div className="roster-scroll">
          <table aria-label="Fan records">
            <thead><tr><th>Fan</th><th>Saves</th><th>Picks</th><th>W–L–D</th></tr></thead>
            <tbody>{matching.map((fan, i) => <tr key={i}>
              <th scope="row">{fan.name}<small>{teamLabel(fan.team)}</small></th>
              <td>{number(fan.saves)}</td><td>{number(fan.picks)}</td>
              <td aria-label={fan.wins + ' wins, ' + fan.losses + ' losses, ' + fan.draws + ' draws'}>
                {fan.wins}–{fan.losses}–{fan.draws}
              </td>
            </tr>)}</tbody>
          </table>
        </div>}
    </details>
  </section>;
}

export default function AdminCompetition({ onDenied }) {
  const [report, setReport] = useState(null);
  useEffect(() => {
    let active = true;
    async function load() {
      const games = await loadCompetition(null);
      if (!active) return;
      const { scores, partial } = await resolveScores(games, getCompletedScores, getScheduleForWeek);
      if (!active) return;
      const fans = await loadCompetition(scores);
      if (active) setReport(Array.isArray(fans) ? { fans, partial } : false);
    }
    load().catch(error => {
      if (!active) return;
      if (error?.code === '42501') onDenied();
      else setReport(false);
    });
    return () => { active = false; };
  }, [onDenied]);
  if (!report) return <p className="week-status" role="status">{report === null
    ? 'Checking fan records…' : 'Fan records unavailable. Refresh to retry.'}</p>;
  return <FanReport {...report} />;
}
