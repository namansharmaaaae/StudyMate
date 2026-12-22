"""Database access: Postgres (Neon) when DATABASE_URL is set, else SQLite.

One tiny adapter so auth/store code stays identical in both worlds.
Queries are written with ? placeholders (SQLite style); for Postgres
they are translated to %s. Rows come back as plain dicts.
"""
from __future__ import annotations
import os, sqlite3, threading
from pathlib import Path

def database_url() -> str:
    return os.environ.get("DATABASE_URL", "").strip()

class DB:
    def __init__(self, sqlite_path: str | Path):
        self._lock = threading.Lock()
        self.pg = bool(database_url())
        if self.pg:
            self._conn = self._connect_pg()
        else:
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(sqlite_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row

    def _connect_pg(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(database_url(), row_factory=dict_row,
                               autocommit=True)

    def _run(self, fn):
        # Neon closes idle connections; reconnect once and retry.
        try:
            return fn()
        except Exception:
            if not self.pg:
                raise
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = self._connect_pg()
            return fn()

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.pg else sql

    def execute(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            def go():
                cur = self._conn.execute(self._q(sql), params)
                rows = []
                if cur.description:
                    rows = [dict(r) for r in cur.fetchall()]
                if not self.pg:
                    self._conn.commit()
                return rows
            return self._run(go)

    def insert_id(self, sql: str, params: tuple = ()) -> int:
        """INSERT and return the new row id, on either backend."""
        with self._lock:
            def go():
                if self.pg:
                    cur = self._conn.execute(
                        self._q(sql) + " RETURNING id", params)
                    return cur.fetchone()["id"]
                cur = self._conn.execute(sql, params)
                self._conn.commit()
                return cur.lastrowid
            return self._run(go)

    def script(self, statements: list[str]) -> None:
        for stmt in statements:
            self.execute(stmt)
