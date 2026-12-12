"""Command-line entry point for the standalone application."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='xihevideo', description='XiheVideo causal QA workspace')
    root.add_argument('command', choices=('serve', 'check', 'reindex-local'), nargs='?', default='serve')
    root.add_argument('--config-file', action='append', default=[], help='Server-side dotenv configuration; repeatable')
    root.add_argument('--host', default=None)
    root.add_argument('--port', type=int, default=None)
    root.add_argument('--data-dir', default=None)
    root.add_argument('--video-id', default=None, help='Reindex one ready video; defaults to all ready videos')
    return root


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.config_file:
        os.environ['XIHE_CONFIG_FILES'] = os.pathsep.join(args.config_file)
    from xihevideo_causal_qa.app.settings import Settings
    settings = Settings.from_env()
    changes = {key: value for key, value in vars(args).items()
               if key in ('host', 'port', 'data_dir') and value is not None}
    if 'data_dir' in changes:
        from pathlib import Path
        changes['data_dir'] = Path(changes['data_dir']).resolve()
    settings = replace(settings, **changes)
    if args.command == 'reindex-local':
        from xihevideo_causal_qa.app.local_reindex import run_local_reindex
        return run_local_reindex(settings,args.video_id)
    if settings.host not in ('127.0.0.1', 'localhost', '::1') and not settings.api_token:
        parser().error('external bind requires XIHE_API_TOKEN')
    if args.command == 'check':
        from xihevideo_causal_qa.app.bootstrap import check_dependencies
        result = check_dependencies(settings, live=True)
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0 if result['status'] in {'ok', 'unchecked'} else 1
    import uvicorn
    from xihevideo_causal_qa.app.api import create_app
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level='info',
                proxy_headers=False, access_log=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
