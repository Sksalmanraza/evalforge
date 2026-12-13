"""SQLite persistence for eval runs.

Two tables: one row per run (with the summary JSON blob) and one row per
(case, metric) score. That second table is what makes trend queries and A/B
comparison cheap later on -- you can pull every faithfulness score ever
recorded for a given config with one SELECT.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from evalforge.core.models import EvalRun


class EvalStore:
    def __init__(self, db_path: str = "evalforge.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id          TEXT PRIMARY KEY,
                    config_name     TEXT,
                    dataset_version TEXT,
                    timestamp       TEXT,
                    summary         TEXT,
                    result_count    INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS eval_results (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id       TEXT,
                    test_case_id TEXT,
                    config_name  TEXT,
                    metric_name  TEXT,
                    score        REAL,
                    threshold    REAL,
                    passed       INTEGER,
                    reason       TEXT,
                    metadata     TEXT,
                    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_results_metric "
                "ON eval_results(metric_name, config_name)"
            )

    def save_run(self, run: EvalRun) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_runs VALUES (?, ?, ?, ?, ?, ?)",
                (run.run_id, run.config_name, run.dataset_version,
                 run.timestamp.isoformat(), json.dumps(run.summary), len(run.results)),
            )
            rows = [
                (run.run_id, r.test_case_id, r.config_name, mr.metric_name,
                 mr.score, mr.threshold, int(mr.passed), mr.reason,
                 json.dumps(r.metadata))
                for r in run.results
                for mr in r.metric_results
            ]
            conn.executemany(
                "INSERT INTO eval_results "
                "(run_id, test_case_id, config_name, metric_name, score, "
                "threshold, passed, reason, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def get_runs(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["summary"] = json.loads(d["summary"]) if d["summary"] else {}
                out.append(d)
            return out

    def get_run(self, run_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["summary"] = json.loads(d["summary"]) if d["summary"] else {}
            d["results"] = [dict(x) for x in conn.execute(
                "SELECT * FROM eval_results WHERE run_id = ?", (run_id,)
            ).fetchall()]
            return d

    def get_scores(self, run_id: str, metric_name: str) -> list[float]:
        """Raw per-case scores for one metric in one run. Used by the A/B test."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT score FROM eval_results WHERE run_id = ? AND metric_name = ? "
                "ORDER BY test_case_id",
                (run_id, metric_name),
            ).fetchall()
            return [r["score"] for r in rows]

    def get_scores_over_time(self, metric_name: str, config_name: str | None = None) -> list[dict]:
        query = (
            "SELECT er.run_id, er.score, r.timestamp, r.config_name "
            "FROM eval_results er JOIN eval_runs r ON er.run_id = r.run_id "
            "WHERE er.metric_name = ?"
        )
        params: list = [metric_name]
        if config_name:
            query += " AND r.config_name = ?"
            params.append(config_name)
        query += " ORDER BY r.timestamp"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def worst_cases(self, run_id: str, limit: int = 10) -> list[dict]:
        """Lowest-scoring (case, metric) rows in a run -- the failure list."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT test_case_id, metric_name, score, threshold, reason "
                "FROM eval_results WHERE run_id = ? AND passed = 0 "
                "ORDER BY score ASC LIMIT ?",
                (run_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
