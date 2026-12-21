CREATE TABLE IF NOT EXISTS fan_accounts (
  owner TEXT PRIMARY KEY,
  display_name TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS fan_sessions (
  digest TEXT PRIMARY KEY,
  owner TEXT NOT NULL REFERENCES fan_accounts(owner),
  email TEXT NOT NULL,
  expires BIGINT NOT NULL
);
CREATE INDEX IF NOT EXISTS fan_session_expiry ON fan_sessions(expires);
CREATE TABLE IF NOT EXISTS fan_forecasts (
  owner TEXT NOT NULL REFERENCES fan_accounts(owner),
  game TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('pregame','replay')),
  created TEXT NOT NULL,
  snapshot TEXT NOT NULL,
  PRIMARY KEY(owner, game, kind)
);
CREATE INDEX IF NOT EXISTS fan_recent ON fan_forecasts(owner,created DESC);
