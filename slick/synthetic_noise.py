#!/usr/bin/env python3
"""Generate P17 tokenmix-with-noise dataset.

Variant of `generate_synthetic_p17.py` (places=token_mix, countries=token_mix).
Differs in one place: when constructing each synthetic entity, *some* of its
subword tokens are replaced with tokens drawn from a "noise" pool built from
random UUID-style hex chunks.  The result is a place name that is partially
real-city-shaped and partially UUID-shaped.

Two intended configurations (controlled by --noise_count):
  --noise_count 1  : exactly 1 of the entity's tokens is a noise token
  --noise_count 2  : exactly 2 of the entity's tokens are noise tokens
                     (3-token entities only, otherwise the whole name is noise)

The noise pool is built so each noise token has the *correct* position-prefix
for Qwen/BPE tokenizers — i.e., tokens that will appear in the first position
are sampled from a tokenization of " <hex>" (leading-space variant), while
middle/last noise tokens are sampled from "<hex>" (no leading space).  Noise
tokens that also appear in the city pools are dropped, so they're guaranteed
"very different".

Countries are sampled (with replacement) from an existing tokenmix-countries
parquet so the country marginals match the rest of your 4×5M family.

Usage::

  python generate_p17_tokenmix_with_noise.py \\
      --p17_source /path/to/categorized_entityquestions_Qwen2_5.parquet \\
      --countries_source /path/to/synthetic_p17_tokenmix_places_tokenmix_countries_500k.parquet \\
      --output_parquet synthetic_p17_tokenmix1noise_places_tokenmix_countries_100k.parquet \\
      --count 100000 --noise_count 1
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
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("p17_tokenmix_noise")

P17_QUESTION_TEMPLATE = "Which country is {entity} located in?"
_P17_Q_RE = re.compile(r"Which country is (.+?) located in\?")


# ─── Real-city source loading ────────────────────────────────────────────────

def _load_real_p17_places_from_parquet(parquet_path: Path) -> Set[str]:
    df = pd.read_parquet(parquet_path)
    p17 = df[df["relation"] == "P17"]
    places: Set[str] = set()
    for q in p17["question"].astype(str):
        m = _P17_Q_RE.match(q)
        if m:
            places.add(m.group(1).strip())
    logger.info("loaded %d unique real P17 places from %s", len(places), parquet_path)
    return places


def _load_real_p17_places_from_dataset_dir(dataset_dir: Path) -> Set[str]:
    """Match the JSON-loader in generate_synthetic_p17.py."""
    pat = re.compile(r"Which country is (.+?)\s+located\s+in\s*\?", re.I)
    pat_short = re.compile(r"Which country is (.+?)\s+in\s*\?", re.I)
    places: Set[str] = set()
    for split in ("train", "dev", "test"):
        f = dataset_dir / split / f"P17.{split}.json"
        if not f.exists(): continue
        with open(f) as fp:
            data = json.load(fp)
        for item in data:
            q = item.get("question", "")
            m = pat.match(q) or pat_short.match(q)
            if m:
                places.add(m.group(1).strip())
    logger.info("loaded %d unique real P17 places from %s", len(places), dataset_dir)
    return places


def load_real_p17_places(source: Path) -> Set[str]:
    if source.is_dir():
        return _load_real_p17_places_from_dataset_dir(source)
    if str(source).endswith(".parquet"):
        return _load_real_p17_places_from_parquet(source)
    raise ValueError(f"unrecognised --p17_source: {source} (expected dir or .parquet)")


# ─── Token pools ─────────────────────────────────────────────────────────────

def tokenize_str(tokenizer, s: str) -> List[str]:
    ids = tokenizer.encode(s, add_special_tokens=False)
    return list(tokenizer.convert_ids_to_tokens(ids))


def detokenize(tokenizer, token_strings: List[str]) -> str:
    if not token_strings: return ""
    ids = tokenizer.convert_tokens_to_ids(token_strings)
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def build_city_pools(tokenizer, places: Set[str]) \
        -> Tuple[List[str], List[str], List[str]]:
    """first / middle / last token lists from places with >=2 tokens."""
    first_tokens: Set[str] = set()
    last_tokens: Set[str] = set()
    middle_tokens: Set[str] = set()
    for p in tqdm(places, desc="tokenizing city places", unit="place"):
        toks = tokenize_str(tokenizer, p)
        if len(toks) < 2: continue
        first_tokens.add(toks[0])
        last_tokens.add(toks[-1])
        for i in range(1, len(toks) - 1):
            middle_tokens.add(toks[i])
    logger.info("city pools: first=%d, middle=%d, last=%d",
                len(first_tokens), len(middle_tokens), len(last_tokens))
    return list(first_tokens), list(middle_tokens), list(last_tokens)


def _stripped_len(token_str: str) -> int:
    """Length of a BPE token after stripping the word-start prefix marker.
    Qwen / GPT-2 BPE uses Ġ; SentencePiece uses ▁."""
    s = token_str
    if s.startswith("Ġ") or s.startswith("▁"):
        s = s[1:]
    return len(s)


def build_noise_pools(tokenizer, n_hex_samples: int, city_token_set: Set[str],
                      rng: random.Random, min_token_chars: int = 2) \
        -> Tuple[List[str], List[str]]:
    """Build noise tokens by tokenizing UUID-style strings (mirroring what
    the model actually sees in the pure-UUID dataset, i.e. `Loc_<hex>`).

    The returned tokens are guaranteed to:
      * not appear in any city-position pool   (so they're "very different")
      * have >= `min_token_chars` post-prefix characters
        (so the noisy entity contains a visible multi-char fragment rather
         than a single garbage letter glued to a real-city subword)

    Returns (noise_first_tokens, noise_other_tokens).  Each first-position
    token carries the word-start prefix marker.
    """
    first_set: Set[str] = set()
    other_set: Set[str] = set()
    # Longer hex (16 chars) tokenizes into multi-char chunks far more
    # reliably than 4-char hex (which often becomes 4 single chars).
    lengths = [8, 12, 16]
    for _ in tqdm(range(n_hex_samples), desc="building noise pool", unit="hex"):
        L = rng.choice(lengths)
        h = uuid.uuid4().hex[:L]
        # Three variants to capture the full noise-token spectrum:
        #   "Loc_<hex>"   — exactly what the UUID dataset feeds the model
        #   " <hex>"      — gives us a leading-prefix-marked first token
        #   "<hex>"       — pure continuation tokens
        for variant in (f"Loc_{h}", f" {h}", h):
            toks = tokenize_str(tokenizer, variant)
            if not toks: continue
            first_set.add(toks[0])
            for t in toks[1:]:
                other_set.add(t)

    def _filter(pool: Set[str]) -> List[str]:
        clean = [t for t in pool
                 if t not in city_token_set and _stripped_len(t) >= min_token_chars]
        return sorted(clean)

    first_clean = _filter(first_set)
    other_clean = _filter(other_set)
    logger.info("noise pools (raw): first=%d other=%d",
                len(first_set), len(other_set))
    logger.info("noise pools (post-filter, no-city-overlap, >=%dchar): "
                "first=%d other=%d",
                min_token_chars, len(first_clean), len(other_clean))
    logger.info("sample first-noise tokens: %s",
                first_clean[:15])
    logger.info("sample other-noise tokens: %s",
                other_clean[:15])
    if not first_clean or not other_clean:
        raise RuntimeError(
            "Noise pool empty after filtering — increase --noise_hex_samples "
            "or lower --min_noise_token_chars."
        )
    return first_clean, other_clean


# ─── Entity generation ──────────────────────────────────────────────────────

def _make_one_noisy_entity(
    rng: random.Random,
    tokenizer,
    first_city: List[str], middle_city: List[str], last_city: List[str],
    first_noise: List[str], other_noise: List[str],
    n_tokens: int,
    noise_count: int,
) -> Optional[str]:
    """Construct one entity name with exactly noise_count noise tokens out of
    n_tokens total.  Returns None if the constructed token sequence yields an
    empty detokenization.

    Position semantics:
      - position 0       → drawn from first_city / first_noise
      - position 1..N-2  → drawn from middle_city / other_noise
      - position N-1     → drawn from last_city / other_noise
    """
    assert 0 <= noise_count <= n_tokens
    # which positions are noise
    positions = list(range(n_tokens))
    rng.shuffle(positions)
    noise_positions = set(positions[:noise_count])

    toks: List[str] = []
    for i in range(n_tokens):
        is_noise = i in noise_positions
        if i == 0:
            pool = first_noise if is_noise else first_city
        elif i == n_tokens - 1:
            pool = other_noise if is_noise else last_city
        else:
            pool = other_noise if is_noise else middle_city
        if not pool:
            return None
        toks.append(rng.choice(pool))
    name = detokenize(tokenizer, toks)
    return name if name else None


def generate_noisy_places(
    tokenizer,
    first_city: List[str], middle_city: List[str], last_city: List[str],
    first_noise: List[str], other_noise: List[str],
    real_places: Set[str],
    count: int,
    noise_count: int,
    rng: random.Random,
    max_attempts_multiplier: int = 20,
) -> List[str]:
    """Generate `count` unique synthetic place names with `noise_count` noise
    tokens each.  Mixes 2- and 3-token entities (when feasible)."""
    if noise_count == 1:
        n_tokens_choices = [2, 3]      # 1 noise + 1 city  OR  1 noise + 2 city
    elif noise_count == 2:
        n_tokens_choices = [3]         # 2 noise + 1 city
    else:
        raise ValueError(f"--noise_count must be 1 or 2, got {noise_count}")

    seen: Set[str] = set(real_places)
    out: List[str] = []
    max_attempts = count * max_attempts_multiplier
    with tqdm(total=count, desc=f"generating noisy places (k_noise={noise_count})",
              unit="place") as pbar:
        attempts = 0
        while len(out) < count and attempts < max_attempts:
            attempts += 1
            n_tokens = rng.choice(n_tokens_choices)
            name = _make_one_noisy_entity(
                rng, tokenizer,
                first_city, middle_city, last_city,
                first_noise, other_noise,
                n_tokens, noise_count,
            )
            if name and name not in seen:
                seen.add(name)
                out.append(name)
                pbar.update(1)
    if len(out) < count:
        logger.warning("only produced %d / %d unique noisy places after %d attempts",
                       len(out), count, attempts)
    return out


# ─── Country sampling ───────────────────────────────────────────────────────

def sample_countries_from_source(source_parquet: Path, n: int,
                                 rng: random.Random) -> List[str]:
    """Sample n countries (with replacement) from an existing tokenmix file's
    `answer` column, preserving its marginal distribution."""
    df = pd.read_parquet(source_parquet, columns=["answer"])
    pool = df["answer"].astype(str).tolist()
    idx = [rng.randrange(len(pool)) for _ in range(n)]
    return [pool[i] for i in idx]


# ─── Driver ─────────────────────────────────────────────────────────────────

def run(
    p17_source: Path,
    countries_source: Path,
    output_parquet: Path,
    count: int,
    noise_count: int,
    tokenizer_name: str,
    seed: int,
    noise_hex_samples: int,
    min_noise_token_chars: int = 2,
) -> None:
    rng = random.Random(seed)

    from transformers import AutoTokenizer
    logger.info("loading tokenizer %s", tokenizer_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    real_places = load_real_p17_places(p17_source)
    first_city, middle_city, last_city = build_city_pools(tokenizer, real_places)

    city_token_set: Set[str] = set(first_city) | set(middle_city) | set(last_city)
    first_noise, other_noise = build_noise_pools(
        tokenizer, noise_hex_samples, city_token_set, rng,
        min_token_chars=min_noise_token_chars,
    )

    places = generate_noisy_places(
        tokenizer, first_city, middle_city, last_city,
        first_noise, other_noise, real_places, count, noise_count, rng,
    )

    countries = sample_countries_from_source(countries_source, len(places), rng)

    rows = []
    for entity, answer in tqdm(zip(places, countries), total=len(places),
                                desc="building QA rows", unit="row"):
        rows.append({
            "question": P17_QUESTION_TEMPLATE.format(entity=entity),
            "answer": answer,
            "relation": "P17",
            "entity": entity,
            "category": "Unknown",
            "split": "synthetic",
        })
    df = pd.DataFrame(rows)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)
    logger.info("wrote %d rows → %s", len(df), output_parquet)

    # quick sanity print
    logger.info("country distribution head:\n%s",
                df["answer"].value_counts().head(10).to_string())
    logger.info("sample entities:\n  %s",
                "\n  ".join(repr(e) for e in df["entity"].head(15).tolist()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--p17_source", type=Path, required=True,
                   help="EQ dataset_dir (with train/dev/test/P17.*.json) or "
                        "categorized_entityquestions parquet path")
    p.add_argument("--countries_source", type=Path, required=True,
                   help="Existing tokenmix file to sample countries from "
                        "(e.g. synthetic_p17_tokenmix_places_tokenmix_countries_500k.parquet)")
    p.add_argument("--output_parquet", type=Path, required=True)
    p.add_argument("--count", type=int, default=100_000)
    p.add_argument("--noise_count", type=int, choices=(1, 2), required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise_hex_samples", type=int, default=50_000,
                   help="How many random hex chunks to tokenize when building "
                        "the noise pool")
    p.add_argument("--min_noise_token_chars", type=int, default=2,
                   help="Drop noise tokens whose stripped length is below this "
                        "(prevents single-char garbage tokens)")
    args = p.parse_args()

    run(
        p17_source=args.p17_source,
        countries_source=args.countries_source,
        output_parquet=args.output_parquet,
        count=args.count,
        noise_count=args.noise_count,
        tokenizer_name=args.tokenizer,
        seed=args.seed,
        noise_hex_samples=args.noise_hex_samples,
        min_noise_token_chars=args.min_noise_token_chars,
    )


if __name__ == "__main__":
    main()
