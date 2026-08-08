#!/usr/bin/env python3
"""Build the synthetic P17 control sets used in Section 5 of the paper.

    # semantic (token-mix) keys paired with real countries
    python scripts/generate_synthetic_p17.py \\
        --dataset_dir data/entityquestions \\
        --output_parquet data/categorized/synthetic_p17_tokenmix_places_real_countries_500k.parquet \\
        --places token_mix --countries real --count 500000

    # UUID keys paired with real countries
    python scripts/generate_synthetic_p17.py \\
        --dataset_dir data/entityquestions \\
        --output_parquet data/categorized/synthetic_p17_uuid_places_real_countries_500k.parquet \\
        --places uuid --countries real --count 500000

See `slick/synthetic.py` for the construction procedure and `data/README.md`
for how the resulting parquets feed into `scripts/run_experiment.py`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slick.synthetic import main  # noqa: E402

if __name__ == "__main__":
    main()
