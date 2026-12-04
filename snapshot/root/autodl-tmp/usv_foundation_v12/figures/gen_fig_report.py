"""Reproducible vector/PDF and 300-dpi PNG charts from actual experiment files.

Forward the same --evaluation/--training/--out arguments as the report CLI.
No measured values are embedded in this drawing entry point.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_foundation_report import main

if __name__ == '__main__':
    raise SystemExit(main())
