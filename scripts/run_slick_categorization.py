#!/usr/bin/env python3
"""Categorise a QA dataset into SliCK knowledge buckets.

    python scripts/run_slick_categorization.py \\
        --dataset_path data/entityquestions \\
        --output_dir output/slick \\
        --model_name Qwen/Qwen2.5-1.5B

See `slick/README.md` for the full argument list and the definition of the
HighlyKnown / MaybeKnown / WeaklyKnown / Unknown buckets.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slick.categorization import main  # noqa: E402

if __name__ == "__main__":
    main()
