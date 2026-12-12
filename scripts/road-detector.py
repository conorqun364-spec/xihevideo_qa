"""Repository-local entry point; usable without installing the web application."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from xihevideo_causal_qa.road_training.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
