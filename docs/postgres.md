# Optional PostgreSQL Backend

The adapter is `xihevideo_causal_qa.storage.postgres`. It is verified against
PostgreSQL 17. Runtime dependencies are `psycopg[binary]>=3.2,<4` and
`sqlglot>=30.22,<31`. The application connection factory selects the backend;
this module does not read settings or silently fall back to SQLite.

## Integration Contract

```python
import sqlite3
from xihevideo_causal_qa.storage import postgres

connection = postgres.connect(database_url, timeout=10.0)
try:
    postgres.initialize_schema(connection)  # Explicit startup migration owner.
finally:
    connection.close()

connection = postgres.connect(database_url)
connection.row_factory = sqlite3.Row
connection.execute("PRAGMA foreign_keys = ON")
connection.execute("PRAGMA busy_timeout = 15000")
# Pass this dedicated connection to an existing repository.
```

`connect(url: str, *, timeout: float = 10.0) -> Connection` accepts a PostgreSQL
URL or libpq connection string. It opens a connection without installing schema.
`initialize_schema(connection) -> None` requires an idle adapter connection.
Only the startup migration owner should call it. A connection context manager
commits on success and rolls back on failure; as with sqlite3, it does not close
the connection. Call `close()` explicitly. Repositories should own dedicated
connections; do not share an active transaction between repositories or threads.

`Connection` subclasses `sqlite3.Connection` solely to satisfy the runtime
repository's concrete type check. It never initializes an underlying SQLite
connection. All live SQL executes through psycopg. `row_factory=None` returns
tuples; `row_factory=sqlite3.Row` returns rows supporting numeric, slice and
case-insensitive name access, `keys()`, iteration, and `dict(row)`. Callable row
factories receive `(cursor, tuple)`. `execute`, `executemany`, `cursor`, fetch
methods, iteration, `description`, `rowcount`, `in_transaction`, `commit`,
`rollback`, and `close` are available. `lastrowid` is `None`; use explicit keys or
`RETURNING` for generated identifiers.

Keep `PRAGMA journal_mode=WAL` and the SQLite migration runner in the SQLite
factory branch. The PostgreSQL branch uses `initialize_schema`. A local
`database_path` may remain for local filesystem coordination; it is not the
PostgreSQL metadata store.

## Application Ownership

```python
lease = postgres.connect(database_url)
if not lease.acquire_application_lock():
    lease.close()
    raise RuntimeError("Another application process owns this database")
try:
    # Retain lease for the complete worker/job-recovery lifetime.
    # Workers use separate repository connections.
    run_application()
finally:
    lease.release_application_lock()
    lease.close()
```

The methods are
`acquire_application_lock(lock_name: str = "xihevideo:application") -> bool`
and `release_application_lock(lock_name: str = "xihevideo:application") -> bool`.
`assert_application_lock(lock_name: str = "xihevideo:application") -> None`
checks actual ownership in `pg_locks` and raises `sqlite3.OperationalError` when
ownership is missing; it never reacquires or reconnects. Use it before recovery
and dispatch and in the job manager's lease-health loop.
They require an idle connection. Acquisition is nonblocking; repeated acquisition
on the owning connection returns true without stacking lock counts. Release
returns false when that connection has no tracked ownership. Closing the
connection or losing its server session releases the lock automatically.

This uses a database-wide PostgreSQL session advisory lock, including across
hosts and schemas. Keep the default name consistent for all processes serving
the same database. The two-integer key namespace is separate from the bigint
transaction lock. Ordinary commit/rollback does not release application
ownership. The adapter never reconnects automatically. Treat failure of the
dedicated lease connection as loss of ownership: stop scheduling and stop the
workers. This advisory lock is not a distributed fencing-token protocol for
external providers. Transaction-pooling proxies are incompatible with the
session lease; use direct connections or session pooling.

## Transactions And Translation

`BEGIN IMMEDIATE` opens a real PostgreSQL transaction and acquires a database-wide
transaction advisory lock. Implicit write transactions and other supported BEGIN
forms use the same lock, conservatively serializing adapter writers. Idle SELECTs
use autocommit so a read does not accidentally make a repository connection busy.
SQL statement failures inside a transaction are isolated by savepoints; psycopg
integrity errors become `sqlite3.IntegrityError`, with the original SQLSTATE
attached as `sqlstate`. Callers can continue a transaction after a failed INSERT.
DDL runs transactionally and rolls back with its owning transaction.

SQLGlot parses each complete SQLite statement. Placeholder nodes are emitted as
native PostgreSQL `$n` bindings through psycopg RawCursor. No SQL string
replacement interpolates values or edits literal question marks or percent signs.
Positional `?` and mapping-based `:name` bindings are supported. Nullable `IS ?`
comparisons become `IS NOT DISTINCT FROM`. UPSERT conflict targets and RHS column
references are converted structurally. `INSERT OR IGNORE` suppresses uniqueness
conflicts using `ON CONFLICT DO NOTHING`; CHECK, NOT NULL and FK failures remain
errors. SQLite REPLACE semantics are intentionally unsupported.
Scalar `MIN`/`MAX` preserve SQLite's NULL propagation when translated to
PostgreSQL `LEAST`/`GREATEST`.

All cooperating writes must use the adapter. Native SQL from another client does
not automatically acquire its advisory transaction lock. PostgreSQL constraints
still protect FK/unique/check invariants, but the repository's multi-statement CAS
serialization relies on cooperating writers.

Supported PRAGMAs:

| PRAGMA | PostgreSQL behavior |
| --- | --- |
| `foreign_keys`, `foreign_keys=ON` | Requires normal PostgreSQL FK enforcement (`session_replication_role=origin`); OFF is rejected. |
| `busy_timeout` | Sets session `lock_timeout` in milliseconds. SQLite zero maps to 1 ms because PostgreSQL zero disables timeouts. |
| `table_info(table)` | Reads PostgreSQL catalogs for actual columns, types, defaults, nullability and primary-key positions. |
| `foreign_key_check` | Executes anti-join checks for actual FK violations in the current schema. Row identifiers are PostgreSQL `ctid` strings; FK identifiers are constraint names. |

`integrity_check` is explicitly unsupported: the adapter does not claim to run
SQLite's physical-page and index checks on PostgreSQL. WAL PRAGMAs, ATTACH, VACUUM,
SQLite `executescript`, backup/serialization, custom SQLite functions, extensions,
and unsupported statement kinds raise `sqlite3.NotSupportedError`. This is a
compatibility adapter for the application's SQL, not a full SQLite emulator.

## Baseline Ownership

The explicit packaged baseline is:

`src/xihevideo_causal_qa/migrations/postgres/0001_baseline.sql`

The package must include `migrations/postgres/*.sql`. It contains the final schema
after SQLite migrations `0001` through `0010`: 70 tables including
`schema_migrations`, 81 explicit indexes, and 46 translated triggers. Integer
columns use BIGINT, real columns use DOUBLE PRECISION, and AUTOINCREMENT columns
use PostgreSQL identity sequences. FKs are added after table creation to preserve
cyclic and forward references. Dedicated PL/pgSQL functions enforce revision
identity immutability and append-only records. SQLite migrations remain unchanged.

`generate_baseline()` is a developer utility. It applies the original migrations
to an ephemeral SQLite database, introspects the final catalog, converts schema
statements with SQLGlot, and converts the known trigger grammar into explicit
PostgreSQL triggers. The checked-in output is reproducible and contains every
source migration SHA-256 checksum. Runtime initialization reads that output;
it does not regenerate schema.

Installation runs atomically under the write lock. The additional
`postgres_schema_migrations` table records the baseline checksum, source checksums
and application timestamp. `schema_migrations` retains the exact original
version/name/checksum identities. Repeated initialization verifies both histories
and refuses changed or unknown checksums. Existing populated SQLite files are not
imported. This baseline installs into an empty PostgreSQL schema; no automatic
upgrade or destructive reconciliation of a different PostgreSQL schema is offered.
Future schema changes require an explicit PostgreSQL migration rather than editing
an installed baseline. History checks detect migration drift, not arbitrary manual
DDL changes made by privileged database administrators.

## Verification

The tests use a real service only when `XIHE_TEST_POSTGRES_URL` is set. Each test
creates a uniquely named schema, exercises PostgreSQL, then drops only that schema.
The test role therefore needs schema creation permission in a disposable database.
Optional dependencies and unconfigured live tests skip explicitly.

```powershell
$env:XIHE_TEST_POSTGRES_URL = 'postgresql://USER:PASSWORD@127.0.0.1:55432/DATABASE'
.venv/Scripts/python.exe -m pytest tests/storage/test_postgres.py -q
```

The dedicated development service is container `xihevideo-postgres-task2`, image
`postgres:17`, published only on `127.0.0.1:55432`, with isolated volume
`xihevideo-postgres-task2-data`. It is separate from application or unrelated
containers. Live tests cover media/runtime/batch/index repositories, restart
persistence, concurrent CAS, two-process application exclusion, recovery after
integrity errors, DDL rollback, schema parity, immutable triggers and checksums.
