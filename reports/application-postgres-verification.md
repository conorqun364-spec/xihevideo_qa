# PostgreSQL Verification

Date: 2026-10-11

Final joint application/PostgreSQL/S3 restart and cold-cache verification is
recorded in [application-verification.md](application-verification.md). The
earlier adapter results and environment observations below are retained.

## Result

The PostgreSQL adapter suite passed against a real native PostgreSQL service:

```text
25 passed in 211.75s (0:03:31)
```

Verified server:

```text
PostgreSQL 17.6 on x86_64-windows
```

The test command was run with `TEMP` and `TMP` redirected to the worktree's E:
verification directory because the C: drive was exhausted during the application
verification run:

```powershell
$env:TEMP = 'E:/code/my/_code/xihevideo_causal_qa/.worktrees/phase3b-3c/data/verification-temp'
$env:TMP = $env:TEMP
$env:XIHE_TEST_POSTGRES_URL = (Get-Content data/verification-temp/postgres17-native/test.env -Raw).Trim().Split('=', 2)[1]
.venv/Scripts/python.exe -m pytest tests/storage/test_postgres.py -q --tb=short
```

The generated test-only DSN is stored outside tracked project files at:

`data/verification-temp/postgres17-native/test.env`

This report intentionally contains no database credentials.

## Native Service

The live test service was a dedicated native PostgreSQL 17.6 Windows runtime on
`127.0.0.1:55433`. Its binaries, cluster, log, and test environment file are
under:

`data/verification-temp/postgres17-native/`

The cluster used the isolated `xihe_test` role and database. Authentication was
restored to SCRAM after test setup. The service was used because Docker's
PostgreSQL 17 container on `127.0.0.1:55432` became unavailable while the host
C: drive ran out of space. No unrelated Docker containers or Docker data were
cleaned or modified.

## Interfaces

The coordinator's connection factory can use:

```python
from xihevideo_causal_qa.storage import postgres

connection = postgres.connect(database_url, timeout=10.0)
postgres.initialize_schema(connection)
```

`connect()` returns the PostgreSQL-backed DBAPI compatibility connection. It
supports `execute`, `executemany`, `cursor`, fetch methods, `row_factory`,
`description`, `rowcount`, `in_transaction`, `commit`, `rollback`, `close`, and
context-manager commit/rollback behavior. `sqlite3.Row` and callable row
factories are supported.

Application ownership uses a dedicated persistent connection:

```python
lease = postgres.connect(database_url)
if not lease.acquire_application_lock():
    raise RuntimeError("application database lease is already owned")
lease.assert_application_lock()
lease.release_application_lock()
lease.close()
```

The default lock name is `xihevideo:application`. Acquisition is nonblocking,
cross-process, and database-wide. `assert_application_lock()` checks actual
session ownership through `pg_locks`; it never reconnects or reacquires a lost
lease. Keep this lease connection separate from repository connections and open
it for the full JobManager lifetime.

## Verified Behavior

The suite covered:

- Final SQLite schema conversion through migration `0010`, including BIGINT,
  DOUBLE PRECISION, foreign keys, indexes, identity columns, and immutable
  triggers.
- Baseline source migration hashes and idempotent PostgreSQL initialization.
- Migration identity/checksum drift rejection and transactional DDL rollback.
- Positional and named parameter translation through SQLGlot without string
  replacement of literals or values.
- Nullable `IS ?`, SQLite scalar `MIN`/`MAX` NULL behavior, and `INSERT OR IGNORE`.
- Savepoint recovery after integrity and programming errors.
- Real media repository persistence and append-only revision triggers.
- Runtime repository persistence and immutable ledger triggers.
- Batch claim CAS and restart persistence.
- Index publication CAS and restart persistence.
- Cross-process transaction advisory locking.
- Cross-process application session lease acquisition, assertion, release, and
  lost-session behavior.

## Limitations

This is a compatibility adapter for the repository SQL surface, not a complete
SQLite emulator. It intentionally raises `sqlite3.NotSupportedError` for SQLite
WAL mode, `integrity_check`, `ATTACH`, `VACUUM`, `executescript`, backup APIs,
custom SQLite functions/extensions, SQLite `REPLACE` semantics, and unsupported
SQL statements.

PostgreSQL schema installation is explicit and owned by
`postgres.initialize_schema()`. The SQLite migration runner must remain on the
SQLite branch. The checked-in PostgreSQL baseline is frozen for the current
schema; future changes require an explicit PostgreSQL migration.

The application advisory lease requires a direct PostgreSQL session or session
pool. Transaction-pooling proxies cannot preserve session advisory ownership.
The adapter does not auto-reconnect after a lease connection failure; the
application must stop dispatch and recover ownership explicitly.

The coordinator still owns the full-stack application workflow verification,
including AppRepository, JobManager, API startup, and cross-host recovery using
the PostgreSQL database URL.
