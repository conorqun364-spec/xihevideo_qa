# xihevideo_causal_qa

Standalone implementation of the contract, causal tool facade, media timeline,
and agent runtime layers defined by the XiheVideo + XiHeRAG phased causal QA
architecture.

The existing `XiheVideo` and `XiHeRAG` repositories are read-only references.
This repository owns its package, tests, migration history, and implementation
documents.

## Delivery scope

- Batch 0: standalone implementation-document paths and migration ownership.
- Batch 1: Phase 0 contracts and baseline fixtures.
- Batch 2: Phase 1 causal tool pool, Phase 3A media timeline, and Phase 4A runtime.

See `.superpowers/sdd/progress.md` for the verified implementation status.

## Development

```powershell
uv sync --extra dev
uv run pytest -q
```
