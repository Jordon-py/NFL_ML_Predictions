import { normalizeTeamCode } from '../utils/gameUtils';
import { showScore } from '../utils/matchupDisplay';
import { canPick, comparePick, hasPick } from '../utils/personalScores';

export function PickRecord({ games }) {
  const counts = { you: 0, draw: 0, model: 0 };
  let pending = 0;
  for (const game of games) {
    const grade = comparePick(game);
    if (grade) counts[grade.result]++;
    else pending++;
  }
  const total = games.length - pending;
  return (
    <section className="pick-record" aria-label="Your score record">
      <div><h2>You vs. Model</h2>
        <span>{games.length} {games.length === 1 ? 'pick' : 'picks'} · {pending} pending</span>
      </div>
      <div className="pick-record__track">
        <div className="pick-record__counts">
          <span>You <b>{counts.you}</b></span>
          <span>Draws <b>{counts.draw}</b></span>
          <span>Model <b>{counts.model}</b></span>
        </div>
        <div className="pick-record__bar" aria-hidden="true">
          {Object.entries(counts).map(([key, n]) => <i key={key} style={{ flex: n }} />)}
        </div>
        <small>{total ? 'Fewest points off across both teams wins.' :
          'Results appear after the final whistle.'}</small>
      </div>
    </section>
  );
}

function Team({ code, meta }) {
  const team = meta?.[normalizeTeamCode(code)];
  return <span className="pick-team" style={{ '--team-light': team?.secondaryColor, '--team-base': team?.primaryColor }}>
    {team?.logoUrl && <img src={team.logoUrl} loading="lazy" alt="" onError={e => { e.currentTarget.hidden = true; }} />}
    {code}
  </span>;
}

function outcomeText(grade) {
  if (!grade) return '';
  if (!grade.yours && !grade.model) return 'Both called it exactly';
  if (!grade.yours) return 'Perfect pick!';
  if (grade.result === 'draw') return 'Equally close';
  const delta = Math.abs(grade.yours - grade.model);
  return (grade.result === 'you' ? 'You were' : 'Model was') + ' closer by ' + delta + (delta === 1 ? ' point' : ' points');
}

export function PickComparison({ row, status, teamMeta, offer, now }) {
  const { game, matchup: { away, home } } = row;
  const picked = hasPick(game);
  const grade = comparePick(game);
  const editable = offer && canPick(game, now);
  const showPick = picked || editable;
  const badge = grade && status !== 'Tie' ? 'Final' : status;
  const edit = () => offer({ ...game, away_logo: teamMeta?.[normalizeTeamCode(away)]?.logoUrl,
    home_logo: teamMeta?.[normalizeTeamCode(home)]?.logoUrl });
  return (
    <>
      <div className="history-card__header">
        <span className="history-card__meta">{row.matchup.meta}</span>
        <span className={'history-card__badge history-card__badge--' + badge.toLowerCase()}>
          {badge === 'Correct' || badge === 'Missed' ? 'Model · ' : ''}{badge}
        </span>
      </div>
      <h2 className="pick-matchup"><Team code={away} meta={teamMeta} /> <em>@</em> <Team code={home} meta={teamMeta} /></h2>
      <dl className="score-comparison" data-personal={!!showPick}>
        <div><dt>Model</dt><dd>{showScore(row.predictedAway)} – {showScore(row.predictedHome)}</dd></div>
        {showPick && <div className="your-score">
          <dt>Your pick</dt>
          <dd>{picked ? game.pick_away + ' – ' + game.pick_home :
            <button type="button" onClick={edit} aria-label={'Add pick for ' + away + ' at ' + home}>+ Add</button>}</dd>
        </div>}
        <div><dt>Final</dt><dd>{row.resolved ? row.actualAway + ' – ' + row.actualHome : '—'}</dd></div>
      </dl>
      {grade && <div className="pick-outcome" data-winner={grade.result} data-perfect={grade.yours === 0}>
        <strong>{grade.yours === 0 && <span aria-hidden="true">★ </span>}{outcomeText(grade)}</strong>
        <span>Points off &nbsp;·&nbsp; You {grade.yours} &nbsp; / &nbsp; Model {grade.model}</span>
      </div>}
      {picked && editable && <button type="button" className="pick-edit" onClick={edit}
        aria-label={'Edit pick for ' + away + ' at ' + home}>Edit pick</button>}
    </>
  );
}
