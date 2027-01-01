import { normalizeTeamCode } from '../src/utils/gameUtils.js';

const DAY = 86400000;
const priority = ['Out', 'Doubtful', 'Questionable', 'Injured Reserve'];

// Retain availability facts only. A missing report is different from no recent designations.
function playerReport(rows, kickoff, now) {
  if (!Array.isArray(rows) || kickoff - now > 7 * DAY) return null;
  const latest = new Map();
  for (const row of rows) {
    const date = Date.parse(row?.date);
    const name = row?.athlete?.displayName;
    const position = row?.athlete?.position?.abbreviation || '';
    const key = name + '/' + position;
    if (!name || !Number.isFinite(date) || date < now - 7 * DAY || date > now + 300000
      || latest.get(key)?.date >= date) continue;
    latest.set(key, {
      name, short: row.athlete.shortName || name, position, date,
      status: row.status, issue: row.details?.type || '',
    });
  }
  if (rows.length && !latest.size) return null;
  // Resolve duplicates before filtering so a more recent Active clears an older Out.
  return [...latest.values()].filter(p => priority.includes(p.status))
    .sort((a, b) => priority.indexOf(a.status) - priority.indexOf(b.status)
      || Number(b.position === 'QB') - Number(a.position === 'QB') || b.date - a.date);
}

function teamInfo(side, reports, kickoff, now) {
  const code = normalizeTeamCode(side?.team?.abbreviation);
  if (!/^[A-Z]{2,3}$/.test(code)) return null;
  const overall = side.records?.find(r => r.type === 'total' || r.name === 'overall')?.summary;
  return {
    code, record: /^\d+-\d+(-\d+)?$/.test(overall) ? overall : null,
    injuries: playerReport(reports.get(String(side.team.id)), kickoff, now),
  };
}

export function weekReport(board, report, now = Date.now()) {
  if (!Array.isArray(board?.events)) throw Error('Schedule unavailable');
  const season = board.season?.year;
  const type = board.season?.type;
  const week = board.week?.number;
  const updated = Date.parse(report?.timestamp);
  const fresh = report?.status === 'success' && report.season?.year === season && report.season?.type === type
    && updated > now - DAY && updated <= now + 300000 && Array.isArray(report.injuries);
  const reports = new Map(fresh ? report.injuries.filter(t => t?.id != null).map(t => [String(t.id), t.injuries]) : []);
  const games = new Map();
  for (const event of board.events) {
    const kickoff = Date.parse(event?.date);
    const competition = event?.competitions?.[0];
    if (!(kickoff > now) || event.status?.type?.state !== 'pre'
      || /CANCEL|POSTPON|SUSPEND/.test(event.status.type.name)
      || ![2, 3].includes(type) || event.season?.year !== season || event.season?.type !== type
      || !week || event.week?.number !== week || !Array.isArray(competition?.competitors)) continue;
    const team = side => teamInfo(competition.competitors.find(c => c?.homeAway === side), reports, kickoff, now);
    const away = team('away'), home = team('home');
    if (!away || !home || away.code === home.code) continue;
    const id = away.code + '-' + home.code;
    games.set(id, { id, kickoff, timeTbd: competition.timeValid === false, away, home });
  }
  const round = type === 3
    ? ['','Wild Card', 'Divisional', 'Conference finals', 'Pro Bowl', 'Super Bowl'][week] || 'Playoffs'
    : 'Week ' + week;
  return { season, round, updated: fresh ? updated : null,
    games: [...games.values()].sort((a, b) => a.kickoff - b.kickoff) };
}
