"""Build and validate a compact SQLite candidate without modifying the source."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from xihevideo_causal_qa.storage.compact_mappings import compact_database


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--backup-pages', type=int, default=4096)
    args = parser.parse_args(argv)
    try:
        compact_database(args.source, args.output, args.report, backup_pages=args.backup_pages,
            progress=lambda event: print(json.dumps(event, separators=(',', ':')), flush=True))
    except KeyboardInterrupt:
        print('Compaction interrupted; candidate is not validated.', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'Compaction failed ({type(exc).__name__}); candidate is not validated.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
