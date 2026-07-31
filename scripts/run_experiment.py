#!/usr/bin/env python3
"""Run the fine-tuning / hallucination experiment.

Thin wrapper so the experiment can be launched without installing the package:

    python scripts/run_experiment.py --help

If you have installed the package (`pip install -e .`), `run-hallucination-experiment`
and `python -m hallucination.cli` are equivalent.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hallucination.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
