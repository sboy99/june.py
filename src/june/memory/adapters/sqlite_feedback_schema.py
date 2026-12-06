"""Tables of the feedback signals and Skill stats, shared by the migration and the adapters."""

import sqlite3

FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback_signals (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    episode_id TEXT,
    kind TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS feedback_signals_turn
    ON feedback_signals (user_id, session_id, turn_id, created_at, id);
CREATE TABLE IF NOT EXISTS skill_stats (
    user_id TEXT NOT NULL,
    skill_name TEXT NOT NULL,
    uses INTEGER NOT NULL,
    successes INTEGER NOT NULL,
    PRIMARY KEY (user_id, skill_name)
);
"""


def ensure_feedback_tables(conn: sqlite3.Connection) -> None:
    """Create the tables if missing; safe to repeat and to run inside a transaction.

    A `skill_stats` table from before stats were scoped by user (no `user_id` column) held
    counts that cannot be attributed to a user, so it is dropped.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(skill_stats)")}
    if columns and "user_id" not in columns:
        conn.execute("DROP TABLE skill_stats")
    for statement in FEEDBACK_SCHEMA.split(";"):
        if statement.strip():
            conn.execute(statement)
