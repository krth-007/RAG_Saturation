"""Backward-compatible wrapper. Use run_full_research.py for the complete pipeline."""
from __future__ import annotations

from run_full_research import main

if __name__ == "__main__":
    raise SystemExit(main())
