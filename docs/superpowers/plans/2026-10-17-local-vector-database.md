# Local Vector Database Implementation Plan

**Goal:** Make SQLite + sqlite-vec the default persistent vector database, with no Milvus server or Docker needed for normal use.

**Architecture:** Adapt the existing vector store methods to a separate local SQLite file. sqlite-vec computes exact distances after parameterized scope and timestamp filtering. Keep legacy manifest field names for historical compatibility, but report the real retrieval backend. Historical embeddings are restored from immutable evidence into new validated generations where exact stored vectors cannot be recovered; publish only after reconciliation.

**Constraints:** Preserve source videos, evidence, model configuration, historical queries and the dirty working tree. Keep original metadata migrations immutable. Do not remove existing Docker volumes. Reuse real embedding services, not synthetic vectors. Default vector file is `data/vectors.sqlite3`; support an explicit path override. Local storage needs restart, scope-isolation, concurrency, rollback, dimension/checksum and numerical-distance tests.

## Work

- [x] Add the sqlite-vec dependency and `retrieval/sqlite_store.py`. Exercise real extension persistence, metric ordering, metadata filters, atomic writes and runtime publication in `tests/indexing/test_sqlite_store.py`.
- [x] Add `vector_backend=sqlite` / `vector_database_path` settings, store factory, truthful health and frontend labels. Default startup and container deployment must not start or require Milvus. Preserve explicit legacy backend only for compatibility and migration.
- [x] Add a resumable local index rebuild command using validated immutable evidence and CAS publication. Keep old generations immutable; update app metadata only after successful publication. Test rerun and interrupted-publication recovery.
- [ ] Switch this installation, finish or cancel/recover active work without corrupting state, migrate ready videos, restart the service and verify local retrieval, health and a real question. Run relevant tests and full regression; document limitations and evidence.

SQLite + sqlite-vec is chosen over a server-based local container or an additional local client runtime because it supports Windows, transactions and independent connections in the application's existing deployment. Exact search trades large-scale ANN throughput for simpler operation and deterministic filtering on this single-machine corpus.
