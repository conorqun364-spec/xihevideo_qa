from __future__ import annotations

import hashlib
import importlib.resources
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Sequence

from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode


_MIGRATION_NAME = re.compile(r"^(?P<version>\d{4})_(?P<slug>[a-z0-9_]+)\.sql$")


class MigrationError(CausalQAError):
    pass


@dataclass(frozen=True, slots=True)
class Migration:
    version: str
    name: str
    sql: str
    checksum: str

    @classmethod
    def from_sql(cls, name: str, sql: str) -> "Migration":
        match = _MIGRATION_NAME.fullmatch(name)
        if match is None:
            raise MigrationError(
                ErrorCode.MIGRATION_FAILED,
                "migration filename must use NNNN_slug.sql",
                details={"name": name},
            )
        if not sql.strip():
            raise MigrationError(
                ErrorCode.MIGRATION_FAILED,
                "migration SQL cannot be empty",
                details={"name": name},
            )
        checksum = f"sha256:{hashlib.sha256(sql.encode('utf-8')).hexdigest()}"
        return cls(
            version=match.group("version"),
            name=name,
            sql=sql,
            checksum=checksum,
        )


@dataclass(frozen=True, slots=True)
class MigrationReport:
    applied_versions: tuple[str, ...]
    already_applied_versions: tuple[str, ...]


def discover_migrations() -> tuple[Migration, ...]:
    root = importlib.resources.files("xihevideo_causal_qa.migrations")
    migrations = []
    for resource in root.iterdir():
        if resource.is_file() and _MIGRATION_NAME.fullmatch(resource.name):
            migrations.append(Migration.from_sql(resource.name, resource.read_text(encoding="utf-8")))
    return tuple(sorted(migrations, key=lambda migration: migration.name))


class MigrationRunner:
    def __init__(self, migrations: Sequence[Migration] | None = None) -> None:
        resolved = tuple(migrations) if migrations is not None else discover_migrations()
        ordered = tuple(sorted(resolved, key=lambda migration: migration.name))
        versions = [migration.version for migration in ordered]
        if len(versions) != len(set(versions)):
            raise MigrationError(
                ErrorCode.MIGRATION_FAILED,
                "migration versions must be unique",
            )
        if tuple(versions) != tuple(sorted(versions)):
            raise MigrationError(
                ErrorCode.MIGRATION_FAILED,
                "migration versions must be lexically ordered",
            )
        self._migrations = ordered

    @property
    def migrations(self) -> tuple[Migration, ...]:
        return self._migrations

    def apply(self, connection: sqlite3.Connection) -> MigrationReport:
        self._ensure_history_table(connection)
        history = tuple(
            connection.execute(
                "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
            )
        )
        applied = {
            row[0]: {"name": row[1], "checksum": row[2]}
            for row in history
        }
        known = {migration.version: migration for migration in self._migrations}
        unknown = tuple(sorted(set(applied).difference(known)))
        if unknown:
            raise MigrationError(
                ErrorCode.UNKNOWN_MIGRATION,
                "database contains migration versions unavailable to this build",
                details={"versions": unknown},
            )
        actual_history = tuple(row[0] for row in history)
        expected_prefix = tuple(
            migration.version for migration in self._migrations[: len(actual_history)]
        )
        if actual_history != expected_prefix:
            raise MigrationError(
                ErrorCode.UNKNOWN_MIGRATION,
                "applied migrations must be an exact lexical prefix of this build",
                details={
                    "expected_prefix": expected_prefix,
                    "actual_history": actual_history,
                },
            )
        already_applied: list[str] = []
        pending: list[Migration] = []
        for migration in self._migrations:
            existing = applied.get(migration.version)
            if existing is None:
                pending.append(migration)
                continue
            if existing["name"] != migration.name or existing["checksum"] != migration.checksum:
                raise MigrationError(
                    ErrorCode.MIGRATION_CHECKSUM_MISMATCH,
                    "an applied migration no longer matches its immutable resource",
                    details={
                        "version": migration.version,
                        "expected_name": migration.name,
                        "actual_name": existing["name"],
                        "expected_checksum": migration.checksum,
                        "actual_checksum": existing["checksum"],
                    },
                )
            already_applied.append(migration.version)

        applied_now: list[str] = []
        for migration in pending:
            self._apply_one(connection, migration)
            applied_now.append(migration.version)
        return MigrationReport(tuple(applied_now), tuple(already_applied))

    @staticmethod
    def _ensure_history_table(connection: sqlite3.Connection) -> None:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                checksum TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        connection.commit()

    @staticmethod
    def _apply_one(connection: sqlite3.Connection, migration: Migration) -> None:
        applied_at = datetime.now(timezone.utc).isoformat()
        values = {
            "version": migration.version.replace("'", "''"),
            "name": migration.name.replace("'", "''"),
            "checksum": migration.checksum.replace("'", "''"),
            "applied_at": applied_at.replace("'", "''"),
        }
        script = (
            "BEGIN IMMEDIATE;\n"
            f"{migration.sql.rstrip()}\n"
            "INSERT INTO schema_migrations(version, name, checksum, applied_at) "
            f"VALUES ('{values['version']}', '{values['name']}', "
            f"'{values['checksum']}', '{values['applied_at']}');\n"
            "COMMIT;"
        )
        try:
            connection.executescript(script)
        except sqlite3.DatabaseError as exc:
            if connection.in_transaction:
                connection.rollback()
            raise MigrationError(
                ErrorCode.MIGRATION_FAILED,
                "migration transaction failed",
                details={"version": migration.version, "name": migration.name},
            ) from exc


__all__ = [
    "Migration",
    "MigrationError",
    "MigrationReport",
    "MigrationRunner",
    "discover_migrations",
]
