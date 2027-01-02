import React, { useState } from 'react';
import { analyze, signed } from './insights.js';
import './intelligence.css';

function ChangeChart({ analysis, game }) {
  const { steps, total, before_adjustments: base } = analysis;
  const [selected, select] = useState(null);
  const complete = base != null;
  // Running point changes use a local scale. A missing contribution breaks the bridge.
  let cursor = 0;
  const bars = steps.map(step => {
    const start = complete ? cursor : 0;
    cursor = start + step.points;
    return { ...step, start, end: cursor };
  });
  const min = Math.min(0, ...bars.map(b => b.end));
  const span = Math.max(.01, Math.max(0, ...bars.map(b => b.end)) - min);
  const x = value => (4 + 92 * (value - min) / span) + '%';
  const remark = game.availability_used === false
    ? 'No verified availability adjustment was used.'
    : !complete ? 'Only reported point changes are shown.' : 'Select a change to see how it works.';

  return <div className="intel-changes">
    {complete && <div className="intel-line"><span>Before adjustments</span><b>{base.toFixed(2)} pts</b></div>}
    {bars.map((bar, index) => (
      <button type="button" key={bar.label} aria-pressed={selected === index}
        onClick={() => select(selected === index ? null : index)}>
        <span>{bar.label}</span>
        <span className="intel-steps" aria-hidden="true">
          <span style={{ left: x(0) }} />
          <i data-direction={Math.sign(bar.points)} style={{
            left: x(Math.min(bar.start, bar.end)), width: 92 * Math.abs(bar.points) / span + '%',
          }} />
        </span>
        <b>{signed(bar.points)}</b>
      </button>
    ))}
    <div className="intel-line"><span>Model total</span><strong>{total.toFixed(2)} pts</strong></div>
    <div className="intel-caption" aria-live="polite">{bars[selected]?.reason || remark}</div>
  </div>;
}

function RangeChart({ range: [low, high], total }) {
  const ceiling = Math.max(10, Math.ceil(Math.max(high, total) / 10) * 10);
  const scale = value => 100 * value / ceiling + '%';
  return <>
    <div className="intel-line"><span>80% total range</span><strong>{low.toFixed(1)}–{high.toFixed(1)} pts</strong></div>
    <div className="intel-range" role="img" aria-label={'Model estimate ' + total.toFixed(1)
      + ' combined points. 80% interval ' + low.toFixed(1) + ' to ' + high.toFixed(1) + '.'}>
      <span style={{ left: scale(low), width: scale(high - low) }} />
      <i style={{ left: scale(total) }} />
    </div>
    <div className="intel-axis"><span>0</span><b>{total.toFixed(1)} projected</b><span>{ceiling} pts</span></div>
    <div className="intel-caption">The band estimates both teams’ combined points. The marker is the model’s projection.</div>
  </>;
}

function FormChart({ game }) {
  const teams = [game.away, game.home].filter(code => game.recent_form[code]);
  const ceiling = Math.max(1, ...teams.flatMap(code => {
    const form = game.recent_form[code];
    return [form.scored, form.allowed];
  }));
  return <>
    {teams.map(code => {
      const row = game.recent_form[code];
      return <div key={code} className="intel-form" data-away={code === game.away}>
        <div className="intel-line"><b>{code}</b><span>{row.games} {row.games === 1 ? 'game' : 'games'} · Through Week {row.through_week}</span></div>
        {['scored', 'allowed'].map(stat => (
          <div key={stat}><span>{stat === 'scored' ? 'Scored' : 'Allowed'}</span>
            <span className="intel-trace"><i style={{ width: 100 * row[stat] / ceiling + '%' }} /></span>
            <b>{row[stat].toFixed(1)}</b>
          </div>
        ))}
      </div>;
    })}
    <div className="intel-caption">Points per game before this week. These results provide context only.</div>
  </>;
}

export function MatchupInsights({ game }) {
  const [view, setView] = useState('why');
  const analysis = game.analysis ?? analyze(game);
  const views = [['why', 'Why this score?']];
  if (game.total_interval_80 && analysis.total != null) views.push(['range', 'Range']);
  if (Object.keys(game.recent_form || {}).length) views.push(['form', 'Form']);
  const current = views.some(([id]) => id === view) ? view : 'why';
  const version = game.model?.split('+').at(-1);
  const time = Date.parse(game.as_of);
  const stamp = Number.isFinite(time) && new Date(time).toLocaleString([], {
    month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit',
  });
  return <section className="intel-glass intel-detail" aria-label="Matchup intelligence">
    {views.length === 1 ? <strong>Why this score?</strong> :
    <div className="intel-switch" role="group" aria-label="Forecast views">
      {views.map(([id, label]) => <button key={id} type="button" aria-pressed={current === id}
        onClick={() => setView(id)}>{label}</button>)}
    </div>}
    <div className="intel-reading">
      {current === 'why' && <>
        <p>{analysis.edge} {analysis.caution}</p>
        {analysis.steps.length > 0 && analysis.total != null
          ? <ChangeChart analysis={analysis} game={game} />
          : <div className="intel-caption">This forecast has no recorded point adjustments.</div>}
      </>}
      {current === 'range' && <RangeChart range={game.total_interval_80} total={analysis.total} />}
      {current === 'form' && <FormChart game={game} />}
    </div>
    {(version || stamp || game.quality_warnings > 0) && <div className="intel-meta">
      <span>{[version, stamp].filter(Boolean).join(' · ')}</span>
      {game.quality_warnings > 0 && <span>{game.quality_warnings} input warning{game.quality_warnings > 1 ? 's' : ''}</span>}
    </div>}
  </section>;
}

export function Prism({ kind = 'spark' }) {
  const paths = {
    spark: 'M12 2C11 9 9 11 2 12c7 1 9 3 10 10 1-7 3-9 10-10-7-1-9-3-10-10ZM20 2v5m-2.5-2.5h5',
    close: 'M2 6l6 6-6 6M22 6l-6 6 6 6M12 4v16',
    favorite: 'M5 21V4c6-4 9 4 15 0v10c-6 4-9-4-15 0',
    total: 'M4 19v-4m5 4V9m6 10V4m5 15v-7',
    width: 'M4 7v10M20 7v10M4 12h16M12 9v6',
    availability: 'M9 3h6v6h6v6h-6v6H9v-6H3V9h6Z',
    change: 'M2 16l6-6 5 4 9-9m-6 0h6v6',
    reload: 'M20 11A8 8 0 1 0 18 18M20 4v7h-7',
    closeDialog: 'M5 5l14 14M19 5 5 19',
  };
  return <svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none"
    stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
    <path d={paths[kind]} />
  </svg>;
}

export function BriefStrip({ highlights, count, missing, onGame, active, children }) {
  const [more, setMore] = useState(false);
  const extra = highlights.length > 3;
  const displayed = more ? highlights : highlights.slice(0, 3);
  return <section className="intel-glass intel-strip" aria-label="Weekly brief">
    <div className="intel-heading">
      <h2><Prism />Weekly brief</h2>
      <span>{count}{missing ? ' of ' + (count + missing) : ''} upcoming</span>
      <div className="intel-controls">
        {extra && <button type="button" aria-expanded={more} onClick={() => setMore(!more)}>{more ? 'Less' : 'More'}</button>}
        {children}
      </div>
    </div>
    <div className="intel-highlights">
      {displayed.map(item => <button key={item.kind} type="button" data-kind={item.kind}
        aria-pressed={active === item.game_id} onClick={() => onGame(item.game_id)}>
        <span className="intel-orb"><Prism kind={item.kind} /></span>
        <span className="intel-label">{item.label}</span>
        <b>{item.away} <span>at</span> {item.home}</b>
        <strong>{item.display}</strong>
      </button>)}
    </div>
    {extra && more && <div className="intel-legend">
      {highlights.filter(x => x.kind === 'availability').length > 0 && 'Availability impact adds absolute team point changes. '}
      {highlights.some(x => x.kind === 'change') && 'Changes are in percentage points since the last refresh. '}
      {highlights.filter(x => ['availability', 'width'].includes(x.kind)).map(x => x.label + ' · ' + x.compared + ' compared').join('  /  ')}
    </div>}
  </section>;
}
