#!/usr/bin/env python3
"""Build the token-mix k-noise P17 sets used in the dose-response analysis.

These sit between the token-mix and UUID extremes: k of the tokens in each
token-mix name are replaced with UUID-style identifier tokens, respecting token
position. The paper uses k = 1 and k = 2 (Section 5.1, Appendix G).

Requires a token-mix countries parquet (produced by
`scripts/generate_synthetic_p17.py --countries token_mix`) so that country
marginals match the rest of the family:

    python scripts/generate_synthetic_p17_noise.py \\
        --p17_source data/categorized/categorized_entityquestions_all_splits.parquet \\
        --countries_source data/categorized/synthetic_p17_tokenmix_places_tokenmix_countries_500k.parquet \\
        --output_parquet data/categorized/synthetic_p17_tokenmix1noise_places_tokenmix_countries_100k.parquet \\
        --noise_count 1 --count 100000
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slick.synthetic_noise import main  # noqa: E402

if __name__ == "__main__":
    main()
