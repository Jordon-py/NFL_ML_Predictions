import { normalizeTeamCode } from '../utils/gameUtils';
import { showScore, teamName } from '../utils/matchupDisplay';
import { canPick, comparePick, hasPick } from '../utils/personalScores';

export function PickRecord({ games }) {
  const counts = { you: 0, draw: 0, model: 0 };
  let pending = 0;
  for (const game of games) {
    const grade = comparePick(game);
    if (grade) counts[grade.result]++;
    else pending++;
  }
  if (games.length === pending) return null;
  return (
    <section className="pick-record" aria-label="Your score record">
      <div><h2>You vs. Model</h2>
        <span>{games.length - pending} graded</span>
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
        <small>Closest across both teams wins.</small>
      </div>
    </section>
  );
}

function ScoreRow({ code, side, meta, model, pick, final, won, showPick }) {
  const team = meta?.[normalizeTeamCode(code)];
  return (
    <tr>
      <th scope="row" aria-label={teamName(code) + ', ' + side}>
        <span className="pick-team" style={{ '--team-light': team?.secondaryColor, '--team-base': team?.primaryColor }}>
          {team?.logoUrl && <img src={team.logoUrl} loading="lazy" alt="" onError={e => { e.currentTarget.hidden = true; }} />}
          {code}
        </span>
      </th>
      <td className="score-model">{showScore(model)}</td>
      {showPick && <td className="score-personal">{pick ?? '—'}</td>}
      <td className="score-final">
        {final ?? '—'}
        {won && <svg viewBox="0 0 10 14" role="img" aria-label="Winner"><path d="M1 7 9 1v12Z" /></svg>}
      </td>
    </tr>
  );
}

function outcomeText(grade) {
  if (!grade) return '';
  if (!grade.yours && !grade.model) return 'Both called it exactly';
  if (!grade.yours) return 'Perfect pick!';
  if (grade.result === 'draw') return 'Equally close';
  const delta = Math.abs(grade.yours - grade.model);
  return (grade.result === 'you' ? 'You were' : 'Model was') + ' closer by ' + delta + (delta === 1 ? ' point' : ' points');
}

export function PickComparison({ row, status, teamMeta, offer, now, children }) {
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
      <table className="score-comparison" aria-label={away + ' at ' + home + ' scores'}>
        <thead>
          <tr>
            <th scope="col">Team</th>
            <th scope="col">Model</th>
            {showPick && <th scope="col" className="score-personal" aria-label="Your pick">You<span>r pick</span></th>}
            <th scope="col">Final</th>
          </tr>
        </thead>
        <tbody>
          <ScoreRow code={away} side="away" meta={teamMeta} model={row.predictedAway}
            showPick={showPick} pick={picked ? game.pick_away : null}
            final={row.resolved ? row.actualAway : null} won={row.actualDiff < 0} />
          <ScoreRow code={home} side="home" meta={teamMeta} model={row.predictedHome}
            showPick={showPick} pick={picked ? game.pick_home : null}
            final={row.resolved ? row.actualHome : null} won={row.actualDiff > 0} />
        </tbody>
      </table>
      {grade && <div className="pick-outcome" data-winner={grade.result} data-perfect={grade.yours === 0}>
        <strong>{grade.yours === 0 && <span aria-hidden="true">★ </span>}{outcomeText(grade)}</strong>
        <span>Points off &nbsp;·&nbsp; You {grade.yours} &nbsp; / &nbsp; Model {grade.model}</span>
      </div>}
      <div className="score-footer">
        {children}
        {editable && <button type="button" className="pick-edit" onClick={edit}
          aria-label={(picked ? 'Edit' : 'Add') + ' pick for ' + away + ' at ' + home}>
          {picked ? 'Edit pick' : '+ Add pick'}
        </button>}
      </div>
    </>
  );
}
