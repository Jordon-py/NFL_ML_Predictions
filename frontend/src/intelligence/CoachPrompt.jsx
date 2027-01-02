import { useState } from 'react';
import { normalizeTeamCode } from '../utils/gameUtils.js';
import { isTeam } from '../utils/teams.js';
import './coachPrompt.css';

// Copy public fixture coordinates only. Never serialize a forecast, chat or profile.
export default function CoachPrompt({ season, week, matchup }) {
  const [status, setStatus] = useState('');
  if (!Number.isInteger(season) || season < 1990 || season > 2100
    || !Number.isInteger(week) || week < 1 || week > 22) return null;
  const away = normalizeTeamCode(matchup?.away_team);
  const home = normalizeTeamCode(matchup?.home_team);
  if (matchup && (!isTeam(away) || !isTeam(home) || away === home
    || !(Date.parse(matchup.kickoff) > Date.now()))) return null;
  const request = matchup
    ? 'Explain the current ' + away + ' at ' + home + ' forecast. Show recorded scoring adjustments, uncertainty and the case for the other team.'
    : 'Compare the closest win chances, strongest favorite and highest projected total among upcoming games. Include coverage and a link to each matchup.';
  const prompt = '@NFL Predict Intelligence · ' + season + ' Week ' + week + '. ' + request;
  async function copy() {
    try {
      await navigator.clipboard.writeText(prompt);
      setStatus('copied');
    } catch {
      setStatus('manual');
    }
  }
  return <div className="coach-prompt">
    <button type="button" onClick={copy}>Copy ChatGPT prompt</button>
    <span role="status">{status === 'copied' ? 'Copied. Paste in ChatGPT with NFL Predict Intelligence selected.' : ''}</span>
    {status === 'manual' && <textarea readOnly rows={4} aria-label="Prompt for ChatGPT"
      value={prompt} onFocus={event => event.target.select()} />}
  </div>;
}
