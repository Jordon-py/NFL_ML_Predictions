// Only bundled for the review build. Never contacts a real email or forecast service.
const teams = [['DEN','LV',21,24], ['KC','BUF',27,20], ['DAL','PHI',24,31], ['SF','SEA',17,20]];
const activeSeason = 2026;
const activeWeek = 16;

function slate(season, week) {
  const ahead = season * 100 + week >= activeSeason * 100 + activeWeek;
  return teams.map(([away_team, home_team, away_score, home_score], index) => {
    const date = new Date();
    date.setUTCDate(date.getUTCDate() + (ahead ? 2 : -7));
    date.setUTCHours(17 + index, 0, 0, 0);
    const game_id = [season,week,home_team,away_team].join('_');
    const home_win_probability = home_score > away_score ? .62 : .39;
    return { away_team, home_team, game_id, season, week, kickoff: date.toISOString(),
      home_score, away_score, home_win_probability, away_win_probability: 1 - home_win_probability,
      kind: ahead ? 'pregame' : 'replay', model_version: 'sample', ts: new Date().toISOString(),
      ...(!ahead && { final_home_score: 20, final_away_score: 20 }) };
  });
}

function page(rows) {
  const finals = rows.filter(r => r.final_home_score != null);
  const picks = finals.filter(r => r.kind === 'pregame');
  const graded = picks.filter(r => r.final_home_score !== r.final_away_score);
  const wins = graded.filter(r => (r.home_score > r.away_score) === (r.final_home_score > r.final_away_score));
  return { entries: rows, summary: {
    total_predictions: rows.length, resolved_games: finals.length, pending: rows.length - finals.length,
    graded: graded.length, ties: picks.length - graded.length, win_rate: graded.length ? wins.length / graded.length : null,
    avg_abs_spread_error: graded.length ? graded.reduce((a,r) => a + Math.abs(r.home_score - r.away_score -
        r.final_home_score + r.final_away_score), 0) / graded.length : null,
    avg_confidence: rows.length ? rows.reduce((a,r) => a + Math.max(r.home_win_probability,r.away_win_probability),0)/rows.length : null
  } };
}

function newProfile(id) {
  const rows = id === 'a' ? slate(2026,15).slice(0,2).map((row,i) => ({
    ...row, kind:'pregame', final_home_score:i ? 24 : 27, final_away_score:i ? 24 : 20,
    ts: new Date(Date.parse(row.kickoff) - 86400000).toISOString()
  })) : [];
  return { name: id === 'a' ? 'Alex' : 'Jordan', rows };
}

export function sample(path, options) {
  const { pathname, searchParams } = new URL(path,'https://example.test');
  const body = JSON.parse(options.body || '{}');
  const id = pathname === '/auth/verify' ? body.email[0] : options.headers?.Authorization?.split(' ')[1];
  const key = 'nfl.preview.' + id;
  const profile = JSON.parse(sessionStorage.getItem(key) || 'null') ?? newProfile(id);
  function commit() { sessionStorage.setItem(key, JSON.stringify(profile)); }
  switch (pathname) {
    case '/auth/verify':
    case '/me':
      if (!['a','b'].includes(id)) throw Object.assign(new Error('Choose a demo profile.'), { status:401 });
      if (options.method === 'PATCH') { profile.name = body.name; commit(); }
      return { token:id, id, email:id + '@example.test', name:profile.name, expires: Date.now()/1000 + 28800 };
    case '/auth/logout': return {};
    case '/me/history': return page(profile.rows);
    case '/history':
      if (options.method === 'DELETE') { profile.rows = []; commit(); }
      return profile.rows;
    case '/me/forecast': {
      const game = slate(body.season, body.week).find(g => g.home_team === body.home_team);
      return { ...game, ticket:game };
    }
    case '/me/save': {
      const row = body.ticket;
      const existing = profile.rows.find(r => r.game_id === row.game_id && r.kind === row.kind);
      if (existing) return existing;
      profile.rows.unshift(row);
      commit();
      return row;
    }
    case '/health': return {status:'healthy'};
    case '/status/models': return {provenance:{bundle_version:'sample'}};
    case '/teams/logos': return {teams:{}};
    case '/offseason/status': return {offseason_mode:false};
    case '/schedule': return slate(Number(searchParams.get('season')), Number(searchParams.get('week')));
    case '/schedule/next-week': return slate(activeSeason, activeWeek);
    case '/premium/explain':
    case '/premium/chat': return {reply:'AI commentary is unavailable in this sample preview.'};
    default: throw new Error('Unavailable in sample preview');
  }
}
