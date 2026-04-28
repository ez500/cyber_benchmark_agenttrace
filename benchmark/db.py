"""In-memory SQLite log database for the threat-hunt environment.

Provides schema creation, log insertion (with field-alias normalization),
SQL query execution against a `logs` table, and a schema-help text the
agent renders into its system prompt.

The schema (487 TEXT columns + `id` + `raw_json`) and `query_row_limit`
are loaded from `benchmark/reference/log_schema.json` so we have one source of truth and
can refresh it without touching this file.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "reference" / "log_schema.json"


class _Schema:
    """Cached schema bundle: deduped column list + alias map + indexes."""

    def __init__(
        self,
        fields: List[str],
        aliases: Dict[str, Tuple[str, ...]],
        index_fields: Tuple[str, ...],
        row_limit: int,
    ) -> None:
        self.aliases = aliases
        self.index_fields = index_fields
        self.row_limit = row_limit
        self.cols = self._dedup(fields)

    @staticmethod
    def _dedup(fields: List[str]) -> List[str]:
        """Return `fields` with case-insensitive duplicates and the reserved
        `id` column removed (sqlite column names are case-insensitive). First
        occurrence wins after sorting.
        """
        seen: set = {"id"}
        out: List[str] = []
        for f in sorted(fields):
            low = f.lower()
            if low not in seen:
                seen.add(low)
                out.append(f)
        return out


def load_schema(path: Optional[Path] = None) -> _Schema:
    src = Path(path) if path else DEFAULT_SCHEMA_PATH
    raw = json.loads(src.read_text(encoding="utf-8"))
    return _Schema(
        fields=list(raw.get("fields", [])),
        aliases={k: tuple(v) for k, v in raw.get("aliases", {}).items()},
        index_fields=tuple(raw.get("index_fields", ("EventID", "Computer", "Hostname", "User"))),
        row_limit=int(raw.get("query_row_limit", 10)),
    )


def _sql_col(field: str) -> str:
    return f'"{field}"'


def _extract(log: Dict[str, Any], field: str, aliases: Dict[str, Tuple[str, ...]]) -> str:
    """Get a field value from a log dict, falling back to case-variant aliases."""
    if field in log:
        return str(log[field])
    matching = [a for a in aliases.get(field, ()) if a in log]
    if len(matching) == 1:
        return str(log[matching[0]])
    if len(matching) == 0:
        return ""
    vals = {a: log[a] for a in matching}
    raise ValueError(f"Multiple alias matches for {field}: {matching} (values: {vals})")


class LogDatabase:
    """In-memory sqlite store for a single hunt episode.

    Constructor accepts an optional schema bundle so tests can swap in a
    smaller schema; production callers leave it unset and the default
    `benchmark/reference/log_schema.json` is used.
    """

    def __init__(self, schema: Optional[_Schema] = None) -> None:
        self.schema = schema or load_schema()
        self.row_limit = self.schema.row_limit
        self.conn: Optional[sqlite3.Connection] = None

    def open(self) -> None:
        if self.conn is not None:
            self.conn.close()
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self._create_schema()

    def insert(self, logs: List[Dict[str, Any]]) -> None:
        assert self.conn is not None, "open() must be called before insert()"
        cols = ", ".join(_sql_col(f) for f in self.schema.cols)
        placeholders = ", ".join("?" for _ in self.schema.cols)
        sql = f"INSERT INTO logs ({cols}, raw_json) VALUES ({placeholders}, ?)"
        for log in logs:
            values = tuple(_extract(log, f, self.schema.aliases) for f in self.schema.cols)
            self.conn.execute(sql, values + (json.dumps(log, default=str),))
        self.conn.commit()

    def execute_query(self, query: str) -> Tuple[bool, str, int, int, Optional[Dict[str, Any]]]:
        """Run a SQL query and return `(ok, result_json, total_rows, shown_rows, error)`.

        On error, `error` is `{"type": "<sqlite3 error class>", "messages": [str]}`.
        On success, results are JSON-encoded and truncated to `row_limit`.
        """
        assert self.conn is not None, "open() must be called before execute_query()"
        try:
            cursor = self.conn.execute(query)
            rows = cursor.fetchall()
            columns = [d[0] for d in cursor.description] if cursor.description else []
            results = [dict(zip(columns, row)) for row in rows]
            truncated = results[: self.row_limit]
            return (
                True,
                json.dumps(truncated, indent=2, default=str),
                len(results),
                len(truncated),
                None,
            )
        except sqlite3.Error as exc:
            return False, "", 0, 0, {"type": type(exc).__name__, "messages": [str(exc)]}

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def _create_schema(self) -> None:
        assert self.conn is not None
        cols = ",\n                ".join(f"{_sql_col(f)} TEXT" for f in self.schema.cols)
        self.conn.execute(
            f"""
            CREATE TABLE logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                {cols},
                raw_json TEXT
            )
        """
        )
        for f in self.schema.index_fields:
            if f in self.schema.cols:
                self.conn.execute(f'CREATE INDEX "idx_{f}" ON logs({_sql_col(f)})')

    def schema_help(self) -> str:
        col_lines = "\n".join(f'  - "{f}" (TEXT)' for f in self.schema.cols)
        return (
            "DATABASE SCHEMA:\n"
            "================\n"
            "Table: logs\n\n"
            "Columns:\n"
            "  - id (INTEGER): Auto-increment primary key\n"
            f"{col_lines}\n"
            "  - raw_json (TEXT): Full JSON log entry (use json_extract for fields not in schema)\n\n"
            "Column names use the original Windows/Sysmon field names and MUST be\n"
            "double-quoted in SQL because some contain special characters.\n\n"
            "Example Queries:\n"
            "  SELECT * FROM logs WHERE \"EventID\" = '1' LIMIT 10\n"
            '  SELECT DISTINCT "Computer" FROM logs\n'
            "  SELECT * FROM logs WHERE \"CommandLine\" LIKE '%powershell%'\n"
            '  SELECT * FROM logs WHERE "DestinationIp" != \'\' AND "DestinationIp" IS NOT NULL\n'
            f"\nResult cap: {self.row_limit} rows per query."
        )
