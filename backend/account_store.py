"""Private account ledger. The application uses PostgreSQL. Tests inject SQLite."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import time
from contextlib import contextmanager

from fastapi import HTTPException


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


class AccountStore:
    def __init__(self, *, fixture_path=None):
        self.fixture_path = fixture_path

    @contextmanager
    def transaction(self):
        if self.fixture_path:
            conn = sqlite3.connect(self.fixture_path, timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
        else:
            import psycopg
            from psycopg.rows import dict_row
            conn = psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row,
                                   connect_timeout=6, options="-c statement_timeout=10000")
        try:
            def execute(sql, args=()):
                return conn.execute(sql if self.fixture_path else sql.replace("?", "%s"), args)
            with conn:
                if not self.fixture_path:
                    conn.execute("SET LOCAL search_path TO nfl_private")
                yield execute
        finally:
            conn.close()

    def migrate(self, direction="up"):
        if direction not in ("up", "down"):
            raise ValueError("Invalid migration")
        path = Path(__file__).parent / "migrations" / f"accounts_{direction}.sql"
        with self.transaction() as query:
            if not self.fixture_path and direction == "up":
                query("CREATE SCHEMA IF NOT EXISTS nfl_private")
                query("REVOKE ALL ON SCHEMA nfl_private FROM PUBLIC")
            for command in path.read_text(encoding="utf-8").split(";"):
                if command.strip():
                    query(command)

    def login(self, owner, email):
        token = secrets.token_urlsafe(40)
        expires = int(time.time()) + 8 * 3600
        with self.transaction() as q:
            q("DELETE FROM fan_sessions WHERE expires<=?", (int(time.time()),))
            q("INSERT INTO fan_accounts(owner,display_name) VALUES (?,?) ON CONFLICT(owner) DO NOTHING",
              (owner, email.split("@")[0][:48]))
            q("INSERT INTO fan_sessions VALUES (?,?,?,?)", (digest(token), owner, email, expires))
        return {"token": token, **self.session(token)}

    def session(self, token):
        with self.transaction() as q:
            row = q("""SELECT a.owner AS id, display_name AS name, email, expires, revision
                       FROM fan_sessions s JOIN fan_accounts a ON s.owner=a.owner
                       WHERE digest=? AND expires>?""", (digest(token), int(time.time()))).fetchone()
            if not row:
                raise HTTPException(401, "Sign in again to continue.")
            return dict(row)

    def logout(self, token):
        with self.transaction() as q:
            q("DELETE FROM fan_sessions WHERE digest=?", (digest(token),))

    def rename(self, owner, name):
        with self.transaction() as q:
            q("UPDATE fan_accounts SET display_name=? WHERE owner=?", (name, owner))

    def save(self, owner, revision, row):
        key = (owner, row["game_id"], row["kind"])
        with self.transaction() as q:
            # Serialize saves with clear. A late retry cannot resurrect a cleared row.
            if not q("UPDATE fan_accounts SET revision=revision WHERE owner=? AND revision=?",
                     (owner, revision)).rowcount:
                raise HTTPException(409, "History changed. Generate a new forecast.")
            q("""INSERT INTO fan_forecasts VALUES (?,?,?,?,?)
                 ON CONFLICT(owner,game,kind) DO NOTHING""", (*key, row["ts"], json.dumps(row)))
            saved = q("SELECT snapshot FROM fan_forecasts WHERE owner=? AND game=? AND kind=?", key)
            return json.loads(saved.fetchone()["snapshot"])

    def rows(self, owner):
        with self.transaction() as q:
            result = q("SELECT snapshot FROM fan_forecasts WHERE owner=? ORDER BY created DESC,game",
                       (owner,))
            return [json.loads(item["snapshot"]) for item in result]

    def clear(self, owner):
        with self.transaction() as q:
            q("UPDATE fan_accounts SET revision=revision+1 WHERE owner=?", (owner,))
            q("DELETE FROM fan_forecasts WHERE owner=?", (owner,))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("direction", choices=["up", "down"])
    AccountStore().migrate(parser.parse_args().direction)
