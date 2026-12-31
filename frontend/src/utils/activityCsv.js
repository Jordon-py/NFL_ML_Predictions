// Export the same aggregates that appear on screen. Explicit fields prevent
// future additions to the RPC response from silently entering the file.
export const features = [
  ['predictions', 'Predictions'], ['history', 'History'], ['overview', 'Overview'],
  ['account', 'Account'], ['highlights', 'Highlights opened'],
];

export function activitySummary(data) {
  const saves = data.pregame + data.replays;
  const perFan = value => data.forecasters ? Number((value / data.forecasters).toFixed(1)) : null;
  return { saves, repeatRate: perFan(100 * data.repeat), perFan: perFan(saves) };
}

export function activityCsv(data) {
  const { saves, repeatRate, perFan } = activitySummary(data);
  const start = data.daily[0].day;
  const end = data.daily.at(-1).day;
  const rows = [
    ['Section', 'Start (UTC)', 'End (UTC)', 'Item', 'Metric', 'Value'],
    ['Snapshot', end, end, 'Accounts', 'Cloud profiles', data.profiles],
    ['Period', start, end, 'Accounts', 'Forecasters', data.forecasters],
    ['Period', start, end, 'Accounts', 'Saved on multiple days', data.repeat],
    ['Period', start, end, 'Accounts', 'Repeat rate (%)', repeatRate],
    ['Period', start, end, 'Saves', 'Total', saves],
    ['Period', start, end, 'Saves', 'Per forecaster', perFan],
    ['Period', start, end, 'Saves', 'Pregame', data.pregame],
    ['Period', start, end, 'Saves', 'Replays', data.replays],
    ['Period', start, end, 'Saves', 'Pregame with personal score', data.picks],
  ];
  for (const d of data.daily) {
    rows.push(['Daily', d.day, d.day, 'Accounts', 'Forecasters', d.fans],
      ['Daily', d.day, d.day, 'Saves', 'Pregame', d.pregame],
      ['Daily', d.day, d.day, 'Saves', 'Replays', d.replays]);
  }
  for (const { game, fans, saves } of data.matchups) {
    const [season, week, home, away] = game.split('-');
    const title = `${season} Week ${week} ${away} at ${home}`;
    rows.push(['Top matchups', start, end, title, 'Fans', fans],
      ['Top matchups', start, end, title, 'Saves', saves]);
  }
  if (data.started) {
    for (const [key, label] of features) {
      rows.push(['Reach', data.started > start ? data.started : start, end, label, 'Accounts', data.reach[key] ?? 0]);
    }
  }
  return rows.map(row => row.join(',')).join('\r\n') + '\r\n';
}

export function saveActivity(data) {
  const file = new Blob([activityCsv(data)], { type: 'text/csv;charset=utf-8' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = `nfl-activity-${data.daily[0].day}-to-${data.daily.at(-1).day}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}
