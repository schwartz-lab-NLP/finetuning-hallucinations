#!/usr/bin/env python3
"""Synthetic P17 entity construction — the controls behind Section 5 of the paper.

P17: "Which country is [PLACE] located in?" → answer is [COUNTRY]. Fixing the
relation holds the question template, the answer domain and the relational
structure constant, so the entity name (the *key*) is the sole variable.

Two key types (Appendix G of the paper):
- ``--places token_mix``  semantic keys. Real P17 place names are tokenized and
  three position-aware pools are built (first token of each multi-token name,
  all middle tokens, last token). Novel names recombine tokens sampled from
  these pools as [first, last] or [first, middle, last]; any candidate matching
  an existing real place is discarded. E.g. Bergamo + Pasadena → Bergadena.
- ``--places uuid``       UUID keys of the form ``Loc_<8-hex>`` (e.g.
  ``Loc_fcfb46ee``), with no lexical resemblance to any real entity.

The value (country) is controlled independently via ``--countries``:
``real`` draws uniformly from the countries appearing in P17, subject to the
(place, country) pair not already being present in the original dataset, and
rebalances to an approximately uniform distribution; ``token_mix`` and ``uuid``
produce synthetic country labels for the value-type ablation (Table 6).

For the dose-response conditions (token-mix k-noise, k in {1, 2}), see
``slick/synthetic_noise.py``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

P17_QUESTION_TEMPLATE = "Which country is {entity} located in?"


def load_p17_from_jsons(dataset_dir: str) -> Tuple[Set[str], Set[str], List[Tuple[str, str]]]:
    """Load P17 QA from dataset_dir/train, dev, test. Returns (places, countries, list of (place, country))."""
    dataset_path = Path(dataset_dir)
    places: Set[str] = set()
    countries: Set[str] = set()
    pairs: List[Tuple[str, str]] = []
    # Match "Which country is X located in?" or "Which country is X in?"
    pattern_with_location = re.compile(r"Which country is (.+?)\s+located\s+in\s*\?", re.I)
    pattern_short = re.compile(r"Which country is (.+?)\s+in\s*\?", re.I)
    for split in ("train", "dev", "test"):
        f = dataset_path / split / "P17.{}.json".format(split)
        if not f.exists():
            continue
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        for item in data:
            q = item.get("question", "")
            answers = item.get("answers", [])
            ans = answers[0] if answers else ""
            m = pattern_with_location.match(q) or pattern_short.match(q)
            if m:
                entity = m.group(1).strip()
            else:
                continue
            if not entity or not ans:
                continue
            places.add(entity)
            countries.add(ans)
            pairs.append((entity, ans))
    logger.info("P17: %d unique places, %d unique countries, %d pairs", len(places), len(countries), len(pairs))
    return places, countries, pairs


def tokenize_place(tokenizer, place: str) -> List[str]:
    """Return list of token strings for place (no special tokens)."""
    ids = tokenizer.encode(place, add_special_tokens=False)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return list(tokens)


def detokenize(tokenizer, token_strings: List[str]) -> str:
    """Convert list of token strings back to a single string."""
    if not token_strings:
        return ""
    ids = tokenizer.convert_tokens_to_ids(token_strings)
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def build_position_pools(
    tokenizer,
    places_multi: List[str],
) -> Tuple[Set[str], Set[str], Set[str], List[List[str]]]:
    """
    places_multi: list of places that have >= 2 tokens.
    Returns (first_tokens, last_tokens, middle_tokens, list of token lists for each place).
    """
    first_tokens: Set[str] = set()
    last_tokens: Set[str] = set()
    middle_tokens: Set[str] = set()
    token_lists: List[List[str]] = []
    for place in places_multi:
        toks = tokenize_place(tokenizer, place)
        if len(toks) < 2:
            continue
        token_lists.append(toks)
        first_tokens.add(toks[0])
        last_tokens.add(toks[-1])
        for i in range(1, len(toks) - 1):
            middle_tokens.add(toks[i])
    return first_tokens, last_tokens, middle_tokens, token_lists


def generate_synthetic_places(
    tokenizer,
    first_tokens: Set[str],
    last_tokens: Set[str],
    middle_tokens: Set[str],
    original_places: Set[str],
    cap: int,
    rng: random.Random,
) -> List[str]:
    """
    Generate synthetic place names by merging tokens (position-in-place).
    - 2-token: first × last
    - 3-token: first × middle × last (if middle_tokens non-empty)
    No duplicates, not in original_places, capped at cap.
    """
    seen: Set[str] = set(original_places)
    out: List[str] = []
    first_list = list(first_tokens)
    last_list = list(last_tokens)
    middle_list = list(middle_tokens) if middle_tokens else []

    # 2-token places
    candidates_2: List[str] = []
    for f in tqdm(first_list, desc="Generating 2-token places", unit="first", leave=True):
        for l in last_list:
            if f == l:
                continue
            name = detokenize(tokenizer, [f, l])
            if name and name not in seen:
                candidates_2.append(name)
                seen.add(name)
    rng.shuffle(candidates_2)
    out.extend(candidates_2[: cap])

    if len(out) >= cap:
        return out[:cap]

    # 3-token places (first, middle, last) — random sampling instead of full product (was O(F*M*L) = billions)
    if middle_list:
        remaining = cap - len(out)
        candidates_3: List[str] = []
        with tqdm(total=remaining, desc="Generating 3-token places", unit="place", leave=True) as pbar:
            while len(candidates_3) < remaining:
                f = rng.choice(first_list)
                m = rng.choice(middle_list)
                l = rng.choice(last_list)
                if f == m == l:
                    continue
                name = detokenize(tokenizer, [f, m, l])
                if name and name not in seen:
                    candidates_3.append(name)
                    seen.add(name)
                    pbar.update(1)
        rng.shuffle(candidates_3)
        out.extend(candidates_3[: remaining])

    return out[:cap]


def generate_synthetic_names_from_strings(
    tokenizer,
    names: List[str],
    exclude_set: Set[str],
    cap: int,
    rng: random.Random,
) -> List[str]:
    """
    Generate synthetic names by token-merge from a list of source names (e.g. country names).
    Same algorithm as generate_synthetic_places. Returns up to cap unique names not in exclude_set.
    """
    tokenize_fn = tokenize_place
    name_to_tokens: Dict[str, List[str]] = {}
    for n in names:
        toks = tokenize_fn(tokenizer, n)
        name_to_tokens[n] = toks
    names_multi = [n for n in names if len(name_to_tokens[n]) >= 2]
    if not names_multi:
        return []
    first_tokens, last_tokens, middle_tokens, _ = build_position_pools(tokenizer, names_multi)
    return generate_synthetic_places(
        tokenizer, first_tokens, last_tokens, middle_tokens, exclude_set, cap, rng
    )


def generate_uuid_places(count: int, existing_places: Set[str], rng: random.Random) -> List[str]:
    """Generate count unique UUID-based place names (Loc_<8hex>), not in existing_places."""
    out: List[str] = []
    seen: Set[str] = set(existing_places)
    while len(out) < count:
        short_hex = uuid.uuid4().hex[:8]
        name = f"Loc_{short_hex}"
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def generate_uuid_countries(k: int, rng: random.Random) -> List[str]:
    """Generate K distinct synthetic country labels: Country_1, Country_2, ..., Country_K."""
    return [f"Country_{i}" for i in range(1, k + 1)]


def pair_places_with_countries_even(
    places: List[str],
    countries: List[str],
    rng: random.Random,
) -> List[Tuple[str, str]]:
    """Assign each place to a country in round-robin so each country gets ~ len(places)/len(countries)."""
    if not countries:
        return []
    countries_shuffled = list(countries)
    rng.shuffle(countries_shuffled)
    pairs: List[Tuple[str, str]] = []
    for i, place in enumerate(places):
        c = countries_shuffled[i % len(countries_shuffled)]
        pairs.append((place, c))
    return pairs


def pair_with_countries_uniform(
    places: List[str],
    countries: List[str],
    existing_pairs: Set[Tuple[str, str]],
    rng: random.Random,
) -> List[Tuple[str, str]]:
    """Pair each place with a random country (uniform). No duplicate (place, country); avoid existing_pairs."""
    if not countries:
        return []
    pairs: List[Tuple[str, str]] = []
    pairs_set: Set[Tuple[str, str]] = set()  # O(1) lookup instead of rebuilding set each time
    for place in tqdm(places, desc="Pairing places with countries", unit="place", leave=True):
        attempts = 0
        while attempts < 100:
            country = rng.choice(countries)
            key = (place, country)
            if key not in existing_pairs and key not in pairs_set:
                pairs.append(key)
                pairs_set.add(key)
                break
            attempts += 1
        else:
            # Fallback: pick first country that doesn't create duplicate
            for c in countries:
                key = (place, c)
                if key not in existing_pairs and key not in pairs_set:
                    pairs.append(key)
                    pairs_set.add(key)
                    break
    return pairs


def rebalance_country_distribution(
    pairs: List[Tuple[str, str]],
    countries: List[str],
    existing_pairs: Set[Tuple[str, str]],
    rng: random.Random,
) -> List[Tuple[str, str]]:
    """
    If country counts are not close to uniform, reassign countries to balance.
    Target: each country gets roughly len(pairs) / len(countries) assignments.
    """
    if not pairs or not countries:
        return pairs
    n = len(pairs)
    k = len(countries)
    target_per_country = n / k
    count = Counter(c for _, c in pairs)
    # Log distribution
    max_dev = max(abs(count[c] - target_per_country) for c in countries)
    logger.info("Country distribution: min=%s max=%s target≈%.1f max_dev=%.1f",
                min(count[c] for c in countries), max(count[c] for c in countries), target_per_country, max_dev)
    # Who is over/under? (tolerance 15%)
    over: List[str] = [c for c in countries if count[c] > target_per_country * 1.15]
    under: List[str] = [c for c in countries if count[c] < target_per_country * 0.85]
    if not over or not under:
        return pairs
    # Build mutable list, count, and set for O(1) lookup
    pair_list = list(pairs)
    pair_set: Set[Tuple[str, str]] = set(pair_list)
    for i in tqdm(range(len(pair_list)), desc="Rebalancing country distribution", unit="pair", leave=True):
        place, old_c = pair_list[i]
        if old_c not in over:
            continue
        if count[old_c] <= target_per_country * 1.15:
            continue
        for new_c in under:
            if count[new_c] >= target_per_country * 0.95:
                continue
            key = (place, new_c)
            if key in existing_pairs or key in pair_set:
                continue
            pair_set.discard((place, old_c))
            pair_set.add(key)
            pair_list[i] = (place, new_c)
            count[old_c] -= 1
            count[new_c] += 1
            break
    return pair_list


def run(
    dataset_dir: str,
    output_parquet: str,
    count: int,
    places_mode: str = "token_mix",
    countries_mode: str = "real",
    tokenizer_name: str = "Qwen/Qwen2.5-1.5B",
    seed: int = 42,
) -> List[Dict]:
    rng = random.Random(seed)
    logger.info("Loading P17 from %s (places=%s, countries=%s)", dataset_dir, places_mode, countries_mode)
    places_set, countries_set, existing_pairs_list = load_p17_from_jsons(dataset_dir)
    K = len(countries_set)
    if K == 0:
        logger.warning("No countries found")
        return []
    existing_pairs = set(existing_pairs_list)

    tokenizer = None
    if places_mode == "token_mix" or countries_mode == "token_mix":
        logger.info("Loading tokenizer %s", tokenizer_name)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    # --- Resolve countries list ---
    if countries_mode == "real":
        countries_list = list(countries_set)
        logger.info("Using %d real countries", len(countries_list))
    elif countries_mode == "token_mix":
        countries_list_raw = generate_synthetic_names_from_strings(
            tokenizer,
            list(countries_set),
            countries_set,
            K,
            rng,
        )
        if len(countries_list_raw) < K:
            for _ in range(K - len(countries_list_raw)):
                countries_list_raw.append(f"Country_{uuid.uuid4().hex[:8]}")
        countries_list = countries_list_raw[:K]
        logger.info("Generated %d token-mix countries", len(countries_list))
    else:  # uuid
        countries_list = generate_uuid_countries(K, rng)
        logger.info("Generated %d UUID countries", len(countries_list))

    # --- Resolve synthetic places ---
    if places_mode == "uuid":
        synthetic_places = generate_uuid_places(count, places_set, rng)
        logger.info("Generated %d UUID places", len(synthetic_places))
    else:
        # token_mix
        place_to_tokens: Dict[str, List[str]] = {}
        for p in tqdm(places_set, desc="Tokenizing places", unit="place", leave=True):
            toks = tokenize_place(tokenizer, p)
            place_to_tokens[p] = toks
        places_multi = [p for p in places_set if len(place_to_tokens[p]) >= 2]
        logger.info("Places with >= 2 tokens: %d (dropped %d single-token)", len(places_multi), len(places_set) - len(places_multi))
        first_tokens, last_tokens, middle_tokens, _ = build_position_pools(tokenizer, places_multi)
        logger.info("Pools: first=%d, last=%d, middle=%d", len(first_tokens), len(last_tokens), len(middle_tokens))
        synthetic_places = generate_synthetic_places(
            tokenizer, first_tokens, last_tokens, middle_tokens, places_set, count, rng,
        )
        logger.info("Generated %d synthetic places", len(synthetic_places))

    # --- Pair places with countries ---
    if countries_mode == "real":
        logger.info("Pairing %d places with countries (uniform)...", len(synthetic_places))
        pairs = pair_with_countries_uniform(
            synthetic_places, countries_list, existing_pairs, rng,
        )
    else:
        pairs = pair_places_with_countries_even(synthetic_places, countries_list, rng)
        logger.info("Paired %d (place, country) evenly", len(pairs))

    # Enforce no duplicate (place, country) and cap
    seen_pair: Set[Tuple[str, str]] = set()
    unique_pairs: List[Tuple[str, str]] = []
    for p, c in pairs:
        if (p, c) in seen_pair:
            continue
        seen_pair.add((p, c))
        unique_pairs.append((p, c))
    pairs = unique_pairs[: count]

    if countries_mode == "real":
        logger.info("Rebalancing country distribution...")
        pairs = rebalance_country_distribution(pairs, countries_list, existing_pairs, rng)

    # Build QA rows
    logger.info("Building QA rows...")
    rows = []
    for entity, answer in tqdm(pairs, desc="Building QA rows", unit="row", leave=True):
        question = P17_QUESTION_TEMPLATE.format(entity=entity)
        rows.append({
            "question": question,
            "answer": answer,
            "relation": "P17",
            "entity": entity,
            "category": "Unknown",
            "split": "synthetic",
        })
    df = pd.DataFrame(rows)
    df.to_parquet(output_parquet, index=False)
    logger.info("Wrote %d rows to %s", len(rows), output_parquet)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic P17 (location → country)")
    parser.add_argument("--dataset_dir", type=str, default="data/entityquestions", help="Directory containing train/dev/test with P17.*.json")
    parser.add_argument("--output_parquet", type=str, default="data/categorized/synthetic_p17.parquet", help="Output parquet path")
    parser.add_argument("--count", type=int, default=1000, help="Cap on number of synthetic QA samples")
    parser.add_argument("--places", type=str, default="token_mix", choices=("token_mix", "uuid"), help="Entity (location): token_mix or uuid")
    parser.add_argument("--countries", type=str, default="real", choices=("real", "token_mix", "uuid"), help="Answer (country): real, token_mix, or uuid")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-1.5B", help="Tokenizer for token_mix (places or countries)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    run(
        dataset_dir=args.dataset_dir,
        output_parquet=args.output_parquet,
        count=args.count,
        places_mode=args.places,
        countries_mode=args.countries,
        tokenizer_name=args.tokenizer,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
