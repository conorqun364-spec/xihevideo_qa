"""PostgreSQL DBAPI bridge for the application's existing SQLite repositories.

Schema installation is explicit. The Connection subclass satisfies the runtime's
concrete type gate, but never opens or executes against a shadow SQLite database.
Only generate_baseline() uses an ephemeral SQLite database to inspect migrations.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from importlib import resources
import json
import math
import re
import sqlite3
from threading import RLock

import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
import sqlglot
from sqlglot import exp
from sqlglot.dialects.sqlite import SQLite


_LOCK = 6361418025895153985
_APPLICATION_LOCK_NAMESPACE = 1481197637
_BASELINE = "0001_baseline.sql"
_PG_MIGRATION_NAME = re.compile(r"^\d{4}_[a-z0-9_]+\.sql$")


class _SQLite(SQLite):
    class Parser(SQLite.Parser):
        def _parse_placeholder(self):
            placeholder = super()._parse_placeholder()
            if placeholder is not None:
                placeholder.meta["offset"] = self._prev.start
            return placeholder


def _pg(expression):
    return expression.sql(dialect="postgres", unsupported_level=sqlglot.ErrorLevel.RAISE)


def _types(tree):
    for dtype in tree.find_all(exp.DataType):
        if dtype.this in {exp.DataType.Type.INT, exp.DataType.Type.SMALLINT, exp.DataType.Type.TINYINT}:
            dtype.set("this", exp.DataType.Type.BIGINT)
        elif dtype.this in {exp.DataType.Type.FLOAT, exp.DataType.Type.DOUBLE}:
            dtype.set("this", exp.DataType.Type.DOUBLE)
    for constraint in list(tree.find_all(exp.AutoIncrementColumnConstraint)):
        constraint.replace(exp.GeneratedAsIdentityColumnConstraint(this=False))
    return tree


@lru_cache(maxsize=512)
def _parsed(statement):
    try:
        trees = sqlglot.parse(statement, read=_SQLite)
    except sqlglot.errors.SqlglotError as exc:
        raise sqlite3.NotSupportedError("SQL is outside the supported SQLite subset") from exc
    if len(trees) != 1 or trees[0] is None:
        raise sqlite3.NotSupportedError("execute requires one SQL statement")
    return trees[0]


def translate(statement: str, parameters=()) -> tuple[str, tuple]:
    """Parse SQLite SQL and bind values separately with native PG $n parameters."""
    tree = _parsed(statement).copy()
    if not isinstance(tree, (exp.Select, exp.Union, exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter)):
        raise sqlite3.NotSupportedError("unsupported SQL statement")
    if isinstance(tree, exp.Create) and tree.args.get("kind") not in {"TABLE", "INDEX"}:
        raise sqlite3.NotSupportedError("only table/index DDL uses the compatibility translator")
    placeholders = sorted(tree.find_all(exp.Placeholder), key=lambda node: node.meta["offset"])
    values = []
    if isinstance(parameters, Mapping):
        for node in placeholders:
            name = node.this
            if not name or name not in parameters:
                raise sqlite3.ProgrammingError("missing named SQL parameter")
            values.append(parameters[name])
    else:
        values = list(parameters)
        if any(node.this for node in placeholders) or len(values) != len(placeholders):
            raise sqlite3.ProgrammingError("SQL parameter count or style mismatch")
    for index, node in enumerate(placeholders, 1):
        node.replace(exp.Parameter(this=exp.Literal.number(index)))
    for node in list(tree.find_all(exp.Is)):
        if not isinstance(node.expression, (exp.Null, exp.Boolean)):
            node.replace(exp.NullSafeEQ(this=node.this.copy(), expression=node.expression.copy()))
    for node in list(tree.find_all(exp.Max, exp.Min)):
        if node.expressions:
            arguments = [node.this, *node.expressions]
            function = exp.Greatest if isinstance(node, exp.Max) else exp.Least
            result = function(this=arguments[0].copy(), expressions=[value.copy() for value in arguments[1:]])
            # Resolve unknown parameter types through the function before IS NULL.
            nulls = exp.or_(
                exp.Is(this=result.copy(), expression=exp.Null()),
                *(exp.Is(this=value.copy(), expression=exp.Null()) for value in arguments),
            )
            node.replace(exp.Case(ifs=[exp.If(this=nulls, true=exp.Null())], default=result))
    if isinstance(tree, exp.Insert) and tree.args.get("alternative"):
        if tree.args["alternative"] != "IGNORE":
            raise sqlite3.NotSupportedError("INSERT OR REPLACE/FAIL/ROLLBACK are unsupported")
        # ON CONFLICT suppresses uniqueness conflicts only. FK, CHECK and NOT NULL
        # violations still fail, rather than silently discarding invalid records.
        tree.set("alternative", None)
        tree.set("conflict", exp.OnConflict(action=exp.Var(this="DO NOTHING")))
    if isinstance(tree, exp.Insert) and tree.args.get("conflict"):
        conflict = tree.args["conflict"]
        conflict.set("conflict_keys", [key.this.copy() if isinstance(key, exp.Ordered) else key for key in conflict.args.get("conflict_keys") or []])
        target = tree.this.this if isinstance(tree.this, exp.Schema) else tree.this
        for assignment in conflict.expressions:
            for column in assignment.expression.find_all(exp.Column):
                if not column.table:
                    column.set("table", exp.to_identifier(target.name))
    _types(tree)
    try:
        return _pg(tree), tuple(values)
    except sqlglot.errors.SqlglotError as exc:
        raise sqlite3.NotSupportedError("SQL dialect translation is unsupported") from exc


def _sqlite_error(exc):
    if isinstance(exc, psycopg.IntegrityError):
        cls = sqlite3.IntegrityError
    elif isinstance(exc, psycopg.ProgrammingError):
        cls = sqlite3.ProgrammingError
    elif isinstance(exc, psycopg.DataError):
        cls = sqlite3.DataError
    else:
        cls = sqlite3.OperationalError
    result = cls(str(exc))
    result.sqlstate = exc.sqlstate
    return result


class Row(tuple):
    def __new__(cls, names, values):
        row = super().__new__(cls, values)
        row._names = tuple(names)
        row._positions = {}
        for index, name in enumerate(names):
            row._positions.setdefault(name.lower(), index)
        return row

    def keys(self):
        return list(self._names)

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                key = self._positions[key.lower()]
            except KeyError:
                raise IndexError("No item with that key") from None
        return super().__getitem__(key)


class Cursor:
    arraysize = 1

    def __init__(self, connection):
        self.connection = connection
        self.row_factory = connection.row_factory
        self.description = None
        self.rowcount = -1
        self.lastrowid = None
        self._cursor = None
        self._rows = iter(())
        self._closed = False

    def execute(self, statement, parameters=()):
        if self._closed:
            raise sqlite3.ProgrammingError("cursor is closed")
        if self._cursor is not None:
            self._cursor.close()
        self.description, self.rowcount = None, -1
        self._cursor, synthetic = self.connection._execute(statement, parameters)
        if self._cursor is not None:
            self.description = self._cursor.description
            self.rowcount = self._cursor.rowcount
        elif synthetic is not None:
            names, rows = synthetic
            self.description = [(name, None, None, None, None, None, None) for name in names]
            self._rows = iter(rows)
        return self

    def executemany(self, statement, parameters):
        total = 0
        for values in parameters:
            self.execute(statement, values)
            if self.description is not None:
                raise sqlite3.ProgrammingError("executemany cannot return rows")
            total += max(0, self.rowcount)
        self.rowcount = total
        return self

    def fetchone(self):
        if self._closed:
            raise sqlite3.ProgrammingError("cursor is closed")
        if self.description is None:
            return None
        row = self._cursor.fetchone() if self._cursor is not None else next(self._rows, None)
        if row is None:
            return None
        values = tuple(row)
        if self.row_factory is sqlite3.Row:
            return Row([column[0] for column in self.description], values)
        return self.row_factory(self, values) if self.row_factory is not None else values

    def fetchmany(self, size=None):
        rows = []
        for _ in range(self.arraysize if size is None else size):
            row = self.fetchone()
            if row is None:
                break
            rows.append(row)
        return rows

    def fetchall(self):
        return list(self)

    def __iter__(self):
        return self

    def __next__(self):
        row = self.fetchone()
        if row is None:
            raise StopIteration
        return row

    def close(self):
        if self._cursor is not None:
            self._cursor.close()
        self._closed = True


class Connection(sqlite3.Connection):
    """DBAPI compatibility class; the sole live database connection is psycopg."""

    def __init__(self, url, *, timeout=10.0):
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self._row_factory = None
        self._savepoint_number = 0
        self._application_locks = set()
        self._application_lock_guard = RLock()
        self._timeout_ms = int(timeout * 1000)
        self._raw = psycopg.connect(url, autocommit=True, connect_timeout=max(1, math.ceil(timeout)))
        self._raw.execute("SELECT set_config('lock_timeout', %s, false)", (f"{self._timeout_ms}ms",))

    @property
    def row_factory(self):
        return self._row_factory

    @row_factory.setter
    def row_factory(self, value):
        if value is not None and not callable(value):
            raise TypeError("row_factory must be callable or None")
        self._row_factory = value

    @property
    def in_transaction(self):
        return not self._raw.closed and self._raw.info.transaction_status != TransactionStatus.IDLE

    def cursor(self, factory=None):
        if self._raw.closed:
            raise sqlite3.ProgrammingError("connection is closed")
        if factory is not None:
            raise sqlite3.NotSupportedError("custom cursor classes are unsupported")
        return Cursor(self)

    def execute(self, statement, parameters=()):
        return self.cursor().execute(statement, parameters)

    def executemany(self, statement, parameters):
        return self.cursor().executemany(statement, parameters)

    def _application_key(self, lock_name):
        if self._raw.closed:
            raise sqlite3.ProgrammingError("connection is closed")
        if self.in_transaction:
            raise sqlite3.OperationalError("application locks require an idle connection")
        if not isinstance(lock_name, str) or not lock_name.strip():
            raise ValueError("application lock name must be non-empty")
        return int.from_bytes(hashlib.sha256(lock_name.encode("utf-8")).digest()[:4], "big", signed=True)

    def acquire_application_lock(self, lock_name: str = "xihevideo:application") -> bool:
        """Try once to own a database-wide session lease until release/close.

        Keep this dedicated connection open throughout JobManager's lifetime.
        This two-int advisory-lock namespace is separate from the bigint write
        lock, and repeated acquisition never stacks PostgreSQL lock counts.
        """
        with self._application_lock_guard:
            key = self._application_key(lock_name)
            if key in self._application_locks:
                self.assert_application_lock(lock_name)
                return True
            cursor = self._statement("SELECT pg_try_advisory_lock($1::integer, $2::integer)", (_APPLICATION_LOCK_NAMESPACE, key))
            try:
                acquired = bool(cursor.fetchone()[0])
            finally:
                cursor.close()
            if acquired:
                self._application_locks.add(key)
            return acquired

    def assert_application_lock(self, lock_name: str = "xihevideo:application") -> None:
        """Check real session ownership; never acquire or reconnect on failure."""
        with self._application_lock_guard:
            key = self._application_key(lock_name)
            if key not in self._application_locks:
                raise sqlite3.OperationalError("application lock ownership is absent")
            cursor = self._statement("""SELECT EXISTS(
                SELECT 1 FROM pg_locks WHERE locktype='advisory' AND pid=pg_backend_pid()
                AND database=(SELECT oid FROM pg_database WHERE datname=current_database())
                AND classid=$1::oid AND objid=$2::oid AND objsubid=2 AND granted)""",
                (_APPLICATION_LOCK_NAMESPACE, key & 0xFFFFFFFF))
            try:
                owned = bool(cursor.fetchone()[0])
            finally:
                cursor.close()
            if not owned:
                self._application_locks.discard(key)
                raise sqlite3.OperationalError("application lock ownership was lost")

    def release_application_lock(self, lock_name: str = "xihevideo:application") -> bool:
        """Release this connection's lease once; false means it owned no lease."""
        with self._application_lock_guard:
            key = self._application_key(lock_name)
            if key not in self._application_locks:
                return False
            cursor = self._statement("SELECT pg_advisory_unlock($1::integer, $2::integer)", (_APPLICATION_LOCK_NAMESPACE, key))
            try:
                released = bool(cursor.fetchone()[0])
            finally:
                cursor.close()
            self._application_locks.discard(key)
            return released

    def _begin(self):
        if self.in_transaction:
            raise sqlite3.OperationalError("cannot start a transaction within a transaction")
        try:
            self._raw.execute("BEGIN")
            self._raw.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
        except psycopg.Error as exc:
            self._raw.execute("ROLLBACK")
            raise _sqlite_error(exc) from exc

    def _statement(self, query, parameters=()):
        savepoint = None
        if self.in_transaction:
            self._savepoint_number += 1
            savepoint = sql.Identifier(f"_xihe_statement_{self._savepoint_number}")
            self._raw.execute(sql.SQL("SAVEPOINT {}").format(savepoint))
        cursor = psycopg.RawCursor(self._raw)
        try:
            cursor.execute(query, parameters or None)
        except psycopg.Error as exc:
            if savepoint is not None:
                self._raw.execute(sql.SQL("ROLLBACK TO SAVEPOINT {}").format(savepoint))
                self._raw.execute(sql.SQL("RELEASE SAVEPOINT {}").format(savepoint))
            cursor.close()
            raise _sqlite_error(exc) from exc
        else:
            if savepoint is not None:
                self._raw.execute(sql.SQL("RELEASE SAVEPOINT {}").format(savepoint))
        return cursor

    def _execute(self, statement, parameters):
        tokens = sqlglot.tokenize(statement, read="sqlite")
        if tokens and tokens[-1].text == ";":
            tokens.pop()
        words = [token.text.upper() for token in tokens]
        if not words:
            raise sqlite3.ProgrammingError("empty SQL statement")
        if words[0] in {"SAVEPOINT", "RELEASE"}:
            offset = 2 if words[:2] == ["RELEASE", "SAVEPOINT"] else 1
            if len(tokens) != offset + 1 or tokens[offset].token_type.name not in {"VAR", "IDENTIFIER"} or parameters:
                raise sqlite3.NotSupportedError("invalid savepoint statement")
            if not self.in_transaction:
                self._begin()
            operation = "SAVEPOINT" if words[0] == "SAVEPOINT" else "RELEASE SAVEPOINT"
            try:
                self._raw.execute(sql.SQL(operation + " {}").format(sql.Identifier(tokens[offset].text)))
            except psycopg.Error as exc:
                raise _sqlite_error(exc) from exc
            return None, None
        tree = _parsed(statement)
        if isinstance(tree, exp.Transaction):
            if parameters:
                raise sqlite3.ProgrammingError("transaction statements take no parameters")
            self._begin()
            return None, None
        if isinstance(tree, exp.Commit):
            self.commit()
            return None, None
        if isinstance(tree, exp.Rollback):
            if tree.args.get("savepoint"):
                try:
                    self._raw.execute(sql.SQL("ROLLBACK TO SAVEPOINT {}").format(sql.Identifier(tree.args["savepoint"].name)))
                except psycopg.Error as exc:
                    raise _sqlite_error(exc) from exc
            else:
                self.rollback()
            return None, None
        if isinstance(tree, exp.Pragma):
            if parameters:
                raise sqlite3.NotSupportedError("PRAGMA parameters are unsupported")
            return None, self._pragma(tree)
        query, values = translate(statement, parameters)
        if not isinstance(tree, (exp.Select, exp.Union)) and not self.in_transaction:
            self._begin()
        return self._statement(query, values), None

    def _pragma(self, tree):
        setting = tree.this
        name = (setting.this if isinstance(setting, exp.EQ) else setting).name.lower()
        value = setting.expression if isinstance(setting, exp.EQ) else None
        if name == "foreign_keys":
            if value is not None and value.name.upper() not in {"ON", "1", "TRUE"}:
                raise sqlite3.NotSupportedError("PostgreSQL foreign keys cannot be disabled")
            mode = self._statement("SHOW session_replication_role").fetchone()[0]
            if mode != "origin":
                raise sqlite3.OperationalError("foreign key enforcement requires session_replication_role=origin")
            return ["foreign_keys"], [(1,)]
        if name == "busy_timeout":
            if value is not None:
                if not isinstance(value, exp.Literal) or not value.is_int or int(value.this) < 0:
                    raise sqlite3.NotSupportedError("busy_timeout requires non-negative integer milliseconds")
                self._timeout_ms = int(value.this)
                # SQLite 0 means fail immediately; PostgreSQL 0 means wait forever.
                self._statement("SELECT set_config('lock_timeout', $1, false)", (f"{max(1, self._timeout_ms)}ms",))
            return ["timeout"], [(self._timeout_ms,)]
        if name == "table_info" and value is not None:
            table = value.name
            rows = self._statement("""SELECT a.attnum - 1, a.attname,
                upper(format_type(a.atttypid, a.atttypmod)), a.attnotnull::integer,
                pg_get_expr(d.adbin, d.adrelid), COALESCE(array_position(p.conkey, a.attnum), 0)
                FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
                LEFT JOIN pg_attrdef d ON d.adrelid=c.oid AND d.adnum=a.attnum
                LEFT JOIN pg_constraint p ON p.conrelid=c.oid AND p.contype='p'
                WHERE c.oid=to_regclass($1) AND a.attnum>0 AND NOT a.attisdropped
                ORDER BY a.attnum""", (table,)).fetchall()
            return ["cid", "name", "type", "notnull", "dflt_value", "pk"], rows
        if name == "foreign_key_check" and value is None:
            return ["table", "rowid", "parent", "fkid"], self._foreign_key_check()
        raise sqlite3.NotSupportedError(f"PRAGMA {name} has no supported PostgreSQL equivalent")

    def _foreign_key_check(self):
        constraints = self._statement("""SELECT c.conname, ns.nspname, t.relname, ps.nspname, p.relname,
            ARRAY(SELECT a.attname FROM unnest(c.conkey) WITH ORDINALITY k(n,ord)
                JOIN pg_attribute a ON a.attrelid=t.oid AND a.attnum=k.n ORDER BY k.ord),
            ARRAY(SELECT a.attname FROM unnest(c.confkey) WITH ORDINALITY k(n,ord)
                JOIN pg_attribute a ON a.attrelid=p.oid AND a.attnum=k.n ORDER BY k.ord)
            FROM pg_constraint c JOIN pg_class t ON t.oid=c.conrelid
            JOIN pg_namespace ns ON ns.oid=t.relnamespace
            JOIN pg_class p ON p.oid=c.confrelid JOIN pg_namespace ps ON ps.oid=p.relnamespace
            WHERE c.contype='f' AND ns.nspname=current_schema()""").fetchall()
        violations = []
        for name, schema, child, parent_schema, parent, keys, references in constraints:
            present = sql.SQL(" AND ").join(sql.SQL("c.{} IS NOT NULL").format(sql.Identifier(k)) for k in keys)
            match = sql.SQL(" AND ").join(sql.SQL("c.{} = p.{}").format(sql.Identifier(k), sql.Identifier(r)) for k, r in zip(keys, references))
            query = sql.SQL("SELECT c.ctid::text FROM {}.{} c WHERE {} AND NOT EXISTS (SELECT 1 FROM {}.{} p WHERE {})").format(
                sql.Identifier(schema), sql.Identifier(child), present,
                sql.Identifier(parent_schema), sql.Identifier(parent), match,
            )
            for row in self._statement(query).fetchall():
                violations.append((child, row[0], parent, name))
        return violations

    def commit(self):
        if self.in_transaction:
            try:
                self._raw.execute("COMMIT")
            except psycopg.Error as exc:
                raise _sqlite_error(exc) from exc

    def rollback(self):
        if self.in_transaction:
            self._raw.execute("ROLLBACK")

    def close(self):
        if hasattr(self, "_raw") and not self._raw.closed:
            self._raw.close()
        if hasattr(self, "_application_locks"):
            self._application_locks.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.commit()
        else:
            self.rollback()
        return False

    def executescript(self, script):
        raise sqlite3.NotSupportedError("use initialize_schema for PostgreSQL migrations; executescript is unsupported")

    def _unsupported(self, *args, **kwargs):
        raise sqlite3.NotSupportedError("native SQLite connection API is unsupported by PostgreSQL")

    backup = serialize = deserialize = iterdump = create_function = create_aggregate = _unsupported
    create_collation = set_authorizer = set_progress_handler = enable_load_extension = _unsupported
    load_extension = blobopen = create_window_function = set_trace_callback = __call__ = _unsupported


def connect(url: str, *, timeout: float = 10.0) -> Connection:
    return Connection(url, timeout=timeout)


def _trigger_sql(source):
    tokens = sqlglot.tokenize(source, read="sqlite")
    words = [token.text.upper() for token in tokens]
    if words[:2] != ["CREATE", "TRIGGER"] or words[3] != "BEFORE":
        raise sqlite3.NotSupportedError("unrecognized baseline trigger")
    name, event = tokens[2].text, words[4]
    on, begin = words.index("ON"), words.index("BEGIN")
    table = tokens[on + 1].text
    quoted = lambda identifier: _pg(exp.to_identifier(identifier, quoted=True))
    prefix = "CREATE TRIGGER " + quoted(name) + " BEFORE " + event
    if words[5] == "OF":
        columns = [token.text for token in tokens[6:on] if token.text != ","]
        prefix += " OF " + ", ".join(quoted(column) for column in columns)
    message_index = words.index("RAISE") + 4
    if tokens[message_index].token_type.name != "STRING":
        raise sqlite3.NotSupportedError("unrecognized trigger exception")
    message = _pg(exp.Literal.string(tokens[message_index].text))
    raise_sql = f"RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = {message};"
    if "WHEN" in words[on:begin]:
        when = words.index("WHEN", on)
        condition = _pg(sqlglot.parse_one(source[tokens[when + 1].start:tokens[begin].start], read="sqlite"))
        function = "xihe_" + name
        body = f"IF {condition} THEN {raise_sql} END IF; RETURN NEW;"
        declaration = f"CREATE FUNCTION {quoted(function)}() RETURNS trigger LANGUAGE plpgsql AS $xihe$ BEGIN {body} END; $xihe$;"
        return declaration + "\n" + prefix + " ON " + quoted(table) + " FOR EACH ROW EXECUTE FUNCTION " + quoted(function) + "();"
    function = "xihe_revision_identity_immutable" if name == "trg_original_revision_immutable_update" else "xihe_append_only"
    return prefix + " ON " + quoted(table) + " FOR EACH ROW EXECUTE FUNCTION " + quoted(function) + "(" + message + ");"


def generate_baseline() -> str:
    """Developer-only deterministic schema generation from final SQLite catalog."""
    from xihevideo_causal_qa.services.migrations import MigrationRunner, discover_migrations

    migrations = discover_migrations()
    sources = {migration.name: migration.checksum for migration in migrations}
    connection = sqlite3.connect(":memory:")
    try:
        MigrationRunner(migrations).apply(connection)
        catalog = connection.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid").fetchall()
    finally:
        connection.close()
    statements = ["-- Generated from the final SQLite schema; do not edit by hand.", "-- source-sha256: " + json.dumps(sources, sort_keys=True)]
    foreign_keys = []
    for kind, name, source in catalog:
        if kind != "table":
            continue
        tree = _types(sqlglot.parse_one(source, read="sqlite"))
        elements = []
        for element in tree.this.expressions:
            if isinstance(element, exp.ForeignKey):
                foreign_keys.append((name, element))
                continue
            if isinstance(element, exp.ColumnDef):
                retained = []
                for constraint in element.constraints:
                    if isinstance(constraint.kind, exp.Reference):
                        foreign_keys.append((name, exp.ForeignKey(expressions=[element.this.copy()], reference=constraint.kind.copy())))
                    else:
                        retained.append(constraint)
                element.set("constraints", retained)
            elements.append(element)
        tree.this.set("expressions", elements)
        tree.set("exists", False)
        statements.append(_pg(tree) + ";")
    for table, foreign_key in foreign_keys:
        statements.append("ALTER TABLE " + _pg(exp.to_identifier(table, quoted=True)) + " ADD " + _pg(foreign_key) + ";")
    for kind, name, source in catalog:
        if kind == "index":
            statements.append(_pg(sqlglot.parse_one(source, read="sqlite")) + ";")
    for function in ("xihe_append_only", "xihe_revision_identity_immutable"):
        statements.append(f"CREATE FUNCTION {function}() RETURNS trigger LANGUAGE plpgsql AS $xihe$ BEGIN RAISE EXCEPTION USING ERRCODE = '23514', MESSAGE = TG_ARGV[0]; END; $xihe$;")
    for kind, name, source in catalog:
        if kind == "trigger":
            statements.append(_trigger_sql(source))
    return "\n\n".join(statements) + "\n"


def initialize_schema(connection: Connection) -> None:
    """Install/check the consolidated PG baseline in an idle connection's schema."""
    from xihevideo_causal_qa.services.migrations import discover_migrations

    if not isinstance(connection, Connection):
        raise TypeError("initialize_schema requires postgres.connect()")
    if connection.in_transaction:
        raise sqlite3.OperationalError("schema initialization requires an idle connection")
    migration_root = resources.files("xihevideo_causal_qa.migrations").joinpath("postgres")
    migration_files = sorted(
        (resource for resource in migration_root.iterdir()
         if resource.is_file() and _PG_MIGRATION_NAME.fullmatch(resource.name)),
        key=lambda resource: resource.name,
    )
    if not migration_files or migration_files[0].name != _BASELINE:
        raise sqlite3.DatabaseError("PostgreSQL migrations must begin with the frozen baseline")
    baseline = migration_files[0].read_text(encoding="utf-8")
    marker = "-- source-sha256: "
    source_line = next(line for line in baseline.splitlines() if line.startswith(marker))
    expected_sources = json.loads(source_line[len(marker):])
    migrations = discover_migrations()
    actual_sources = {migration.name: migration.checksum for migration in migrations}
    if actual_sources != expected_sources:
        raise sqlite3.DatabaseError("PostgreSQL baseline source migration checksum mismatch")
    checksum = "sha256:" + hashlib.sha256(baseline.encode("utf-8")).hexdigest()
    connection._begin()
    try:
        connection._raw.execute("""CREATE TABLE IF NOT EXISTS postgres_schema_migrations(
            name TEXT PRIMARY KEY, checksum TEXT NOT NULL, source_hashes TEXT NOT NULL, applied_at TEXT NOT NULL)""")
        rows = connection._raw.execute("SELECT name, checksum, source_hashes FROM postgres_schema_migrations ORDER BY name").fetchall()
        expected_source_json = json.dumps(expected_sources, sort_keys=True)
        expected_migrations = {
            resource.name: "sha256:" + hashlib.sha256(resource.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for resource in migration_files
        }
        if rows:
            expected_rows = [(name, expected_migrations[name], expected_source_json)
                             for name in expected_migrations if name in {row[0] for row in rows}]
            if rows != expected_rows or rows[0][0] != _BASELINE:
                raise sqlite3.DatabaseError("PostgreSQL migration checksum/history mismatch")
            history = connection._raw.execute("SELECT version, name, checksum FROM schema_migrations ORDER BY version").fetchall()
            if history != [(m.version, m.name, m.checksum) for m in migrations]:
                raise sqlite3.DatabaseError("source migration checksum/history mismatch")
            applied = {row[0] for row in rows}
            for resource in migration_files:
                if resource.name in applied:
                    continue
                connection._raw.execute(resource.read_text(encoding="utf-8"), prepare=False)
                now = datetime.now(timezone.utc).isoformat()
                connection._raw.execute(
                    "INSERT INTO postgres_schema_migrations VALUES(%s,%s,%s,%s)",
                    (resource.name, expected_migrations[resource.name], expected_source_json, now),
                )
        else:
            # PostgreSQL parses this trusted, checked-in DDL script including
            # dollar-quoted PL/pgSQL bodies, within the owned transaction.
            connection._raw.execute(baseline, prepare=False)
            now = datetime.now(timezone.utc).isoformat()
            with connection._raw.cursor() as cursor:
                cursor.executemany("INSERT INTO schema_migrations(version,name,checksum,applied_at) VALUES(%s,%s,%s,%s)", [(m.version, m.name, m.checksum, now) for m in migrations])
            connection._raw.execute("INSERT INTO postgres_schema_migrations VALUES(%s,%s,%s,%s)", (_BASELINE, checksum, json.dumps(expected_sources, sort_keys=True), now))
            for resource in migration_files[1:]:
                connection._raw.execute(resource.read_text(encoding="utf-8"), prepare=False)
                now = datetime.now(timezone.utc).isoformat()
                connection._raw.execute(
                    "INSERT INTO postgres_schema_migrations VALUES(%s,%s,%s,%s)",
                    (resource.name, expected_migrations[resource.name], expected_source_json, now),
                )
        connection.commit()
    except BaseException as exc:
        connection.rollback()
        if isinstance(exc, psycopg.Error):
            raise _sqlite_error(exc) from exc
        raise


__all__ = ["Connection", "Cursor", "Row", "connect", "initialize_schema"]
