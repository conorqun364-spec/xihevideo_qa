from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import prepare_mio
from .sources import SOURCES
from .validation import validate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Road person/vehicle dataset, training and evaluation workflow')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('sources', help='Print official dataset acquisition links; does not download')
    prepare = commands.add_parser('prepare-mio', help='Convert labelled MIO training images to a portable YOLO dataset')
    prepare.add_argument('--images', type=Path, required=True)
    prepare.add_argument('--annotations', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    prepare.add_argument('--groups', type=Path)
    prepare.add_argument('--allow-image-split', action='store_true')
    prepare.add_argument('--max-images', type=int)
    prepare.add_argument('--seed', type=int, default=42)
    prepare.add_argument('--ratios', type=float, nargs=3, default=(.8, .1, .1), metavar=('TRAIN', 'VAL', 'TEST'))
    focus = commands.add_parser('prepare-person-focus', help='Add unused pedestrian samples while preserving original holdouts')
    for field in ('base', 'images', 'annotations', 'output'):
        focus.add_argument('--'+field, type=Path, required=True)
    focus.add_argument('--vehicle-images', type=int, default=6000)
    focus.add_argument('--seed', type=int, default=42)
    validate = commands.add_parser('validate')
    validate.add_argument('--data', type=Path, required=True, help='Prepared dataset directory')
    train = commands.add_parser('train')
    train.add_argument('--data', type=Path, required=True)
    train.add_argument('--config', type=Path)
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--model')
    train.add_argument('--device')
    train.add_argument('--epochs', type=int)
    train.add_argument('--batch', type=int)
    train.add_argument('--imgsz', type=int)
    train.add_argument('--dry-run', action='store_true')
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--data', type=Path, required=True)
    evaluate.add_argument('--model', required=True)
    evaluate.add_argument('--output', type=Path, required=True)
    evaluate.add_argument('--label-space', choices=['coco', 'road'], required=True)
    evaluate.add_argument('--split', choices=['val', 'test'], default='test')
    evaluate.add_argument('--device', default='0')
    evaluate.add_argument('--imgsz', type=int, default=640)
    evaluate.add_argument('--batch', type=int, default=16)
    evaluate.add_argument('--confidence', type=float, default=.25)
    evaluate.add_argument('--prediction-confidence', type=float, default=.001)
    compare = commands.add_parser('compare')
    compare.add_argument('--baseline', type=Path, required=True)
    compare.add_argument('--candidate', type=Path, required=True)
    export = commands.add_parser('export')
    export.add_argument('--model', required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--imgsz', type=int, default=640)
    export.add_argument('--opset', type=int, default=17)
    options = vars(parser.parse_args(argv))
    command = options.pop('command')
    try:
        if command == 'sources':
            result = SOURCES
        elif command == 'prepare-mio':
            result = {'dataset': str(prepare_mio(**options))}
        elif command == 'prepare-person-focus':
            from .person_focus import prepare_person_focus
            result = {'dataset': str(prepare_person_focus(**options))}
        elif command == 'validate':
            result = validate_dataset(options['data'])
        else:
            from . import runtime
            result = getattr(runtime, command)(**options)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f'road-detector: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
