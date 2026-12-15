#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "pandas", "scipy", "numpy"]
# ///
"""Summarize the ear ratings of a C1 audition set against the automatic scores.

Written with Claude Code. Inputs are the three files the C1 track already
produces:

- ``ratings.json`` written by ``rate_server.py`` (one dict per clip, keyed by
  ``<role>/<original stem>``, holding the user's answers);
- ``index.csv`` of the phone audition copy written by ``phone_drop.py`` (CAM++
  voice group and loudness gain per file);
- ``convert.jsonl`` and ``novel.jsonl`` of ``restyle.py`` (ECAPA similarities,
  nearest shipped voice, ultra CER).

The answers are fuzzy by nature (the rater said so: the words for an artifact
are hard to pick), so every answer is mapped to a small ordinal score and only
GROUP contrasts are reported, with a rank test or a bootstrap interval. Per
target voice there are only 4 clips, which is too few to rank targets, so that
table is printed for browsing, not for decisions.

Ordinal maps (higher is better):

- intelligibility: Every word clear 3, A few words lost 2, Mostly lost 1,
  Unintelligible 0 ("Can't judge" is missing, not zero);
- quality: Natural 3, Slightly synthetic 2, Strong artifacts 1, Broken 0;
- usable: Yes 2, Maybe 1, No 0.

Usage::

    uv run voxtral/cloning/rate_summary.py --cache <C1 cache> --set <audition dir>
"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import mannwhitneyu, spearmanr

INTEL = {"Every word clear": 3, "A few words lost": 2, "Mostly lost": 1, "Unintelligible": 0}
QUALITY = {"Natural": 3, "Slightly synthetic": 2, "Strong artifacts": 1, "Broken / noise": 0}
USABLE = {"Yes": 2, "Maybe": 1, "No": 0}
# The three English voices carry a style name instead of a language prefix.
ENGLISH_PREFIXES = ("casual", "cheerful", "neutral")


def load_jsonl_by_stem(*, path: Path) -> dict[str, dict]:
    """Read a restyle.py jsonl and key it by the stem of its ``wav`` column.

    Parameters
    ----------
    path : Path
        ``convert.jsonl`` or ``novel.jsonl``.

    Returns
    -------
    dict[str, dict]
        Stem (file name without ``.wav``) to row, which is the ``<original
        stem>`` half of a ratings key.
    """
    rows = (json.loads(line) for line in path.open())
    return {Path(row["wav"]).stem: row for row in rows}


def gender_of(*, voice: str) -> str:
    """Return ``female`` or ``male`` from a shipped voice name like ``es_female``."""
    return "female" if voice.endswith("female") else "male"


def build_table(*, cache: Path, audition: Path) -> pd.DataFrame:
    """Join ratings, audition index and restyle metrics into one row per clip.

    Parameters
    ----------
    cache : Path
        C1 cache dir (``ratings.json``, ``convert.jsonl``, ``novel.jsonl``).
    audition : Path
        Phone audition dir holding ``index.csv``.

    Returns
    -------
    pd.DataFrame
        One row per rated clip with ordinal scores and the automatic metrics.
    """
    ratings = json.loads((cache / "ratings.json").read_text())
    index = {row["file"]: row for row in csv.DictReader((audition / "index.csv").open())}
    metrics = load_jsonl_by_stem(path=cache / "convert.jsonl") | load_jsonl_by_stem(path=cache / "novel.jsonl")
    rows = []
    for key, answer in ratings.items():
        role, stem = key.split("/", 1)
        idx = index[answer["file"]]
        meta = metrics.get(stem, {})
        rows.append(
            dict(
                key=key,
                role=role,
                stem=stem,
                group=int(idx["group"]),
                gain=float(idx["gain_db"]),
                intel=INTEL.get(answer.get("intel")),
                quality=QUALITY.get(answer.get("quality")),
                usable=USABLE.get(answer.get("usable")),
                who=answer.get("who", "-"),
                heard_gender=answer.get("gender"),
                artifacts=answer.get("artifacts", []),
                note=answer.get("note", ""),
                cer=meta.get("cer"),
                sim_src=meta.get("sim_src"),
                sim_tgt=meta.get("sim_tgt"),
                nearest=meta.get("nearest"),
                source=meta.get("source"),
                target=meta.get("target"),
                utt=meta.get("utt"),
                t=meta.get("t"),
            )
        )
    return pd.DataFrame(rows)


def bootstrap_rate(*, values: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a 0/1 array with a percentile bootstrap 95% interval.

    Parameters
    ----------
    values : np.ndarray
        Boolean outcomes, e.g. "rated Yes or Maybe".
    n_boot : int
        Number of resamples.
    seed : int
        RNG seed, fixed so the plan's numbers are reproducible.

    Returns
    -------
    tuple[float, float, float]
        (rate, low, high).
    """
    rng = np.random.default_rng(seed)
    boots = [rng.choice(values, len(values)).mean() for _ in range(n_boot)]
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


@click.command()
@click.option("--cache", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True, help="C1 cache dir.")
@click.option("--set", "audition", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True, help="Phone audition dir (index.csv).")
def main(cache: Path, audition: Path) -> None:
    """Print the C1 rating summary used in PLAN_VOXTRALTTS_CLONING_TEST.md."""
    pd.set_option("display.width", 200)
    df = build_table(cache=cache, audition=audition)
    logger.info(f"{len(df)} rated clips")

    print("== usable counts per role (0 No, 1 Maybe, 2 Yes)")
    print(pd.crosstab(df.role, df.usable))
    print(df.groupby("role")[["intel", "quality", "usable"]].mean().round(2))

    conv = df[df.role == "conv"].copy()
    conv["src_gender"] = conv.source.map(lambda v: gender_of(voice=v))
    conv["tgt_gender"] = conv.target.map(lambda v: gender_of(voice=v))
    conv["same_gender"] = conv.src_gender == conv.tgt_gender
    conv["ok"] = conv.usable >= 1

    print("\n== conversions: who it sounds like")
    print(conv.who.value_counts())
    print("\n== conversions: same vs cross gender")
    print(conv.groupby(["src_gender", "tgt_gender"])[["intel", "quality", "usable"]].mean().round(2))
    p = mannwhitneyu(conv[conv.same_gender].usable, conv[~conv.same_gender].usable).pvalue
    print(f"Mann-Whitney usable same vs cross gender: p={p:.4f}")
    for name, part in [("same gender", conv[conv.same_gender]), ("cross gender", conv[~conv.same_gender]), ("all", conv)]:
        rate, low, high = bootstrap_rate(values=part.ok.to_numpy())
        print(f"Yes+Maybe {name}: {rate:.2f} (95% CI {low:.2f}-{high:.2f}, n={len(part)})")

    print("\n== conversions: ear vs automatic scores (Spearman)")
    for col in ["sim_src", "sim_tgt", "cer", "gain"]:
        for y in ["intel", "quality", "usable"]:
            both = conv[[col, y]].dropna()
            rho, pval = spearmanr(both[col], both[y])
            print(f"{col:8s} vs {y:8s} rho={rho:+.2f} p={pval:.3f} n={len(both)}")

    # CAM++ view: is the conversion in the same CAM++ group as its untouched source?
    group_of = dict(zip(df.key, df.group))
    conv["campp_with_source"] = [group_of[k] == group_of.get(f"src/{u}") for k, u in zip(conv.key, conv.utt)]
    print("\n== CAM++ same group as source vs usable")
    print(conv.groupby("campp_with_source").usable.agg(["mean", "size"]).round(2))
    print("\n== ECAPA nearest == target vs who")
    print(pd.crosstab(conv.who, conv.nearest == conv.target))

    # Hiss is what a loudness boost would amplify; metallic should not depend on it.
    conv["hiss"] = conv.artifacts.map(lambda arts: "Hiss / noise" in arts)
    conv["metallic"] = conv.artifacts.map(lambda arts: "Metallic / buzzy" in arts)
    print("\n== artifact rate by loudness gain bin (dB)")
    print(conv.groupby(pd.cut(conv.gain, [-30, 5, 12, 40]), observed=True)[["hiss", "metallic"]].mean().round(2))

    print("\n== artifact counts per role")
    for role, part in df.groupby("role"):
        print(role, dict(collections.Counter(a for arts in part.artifacts for a in arts).most_common()))

    novel = df[df.role == "novel"]
    print("\n== novel by t")
    print(novel.groupby("t")[["intel", "quality", "usable", "cer"]].mean().round(2))

    print("\n== ear intelligibility vs ultra CER (conv + novel)")
    print(df[df.role.isin(["conv", "novel"])].groupby("intel").cer.agg(["mean", "median", "max", "size"]).round(3))

    print("\n== per target (4 clips each, browse only)")
    print(conv.groupby("target")[["intel", "quality", "usable", "sim_tgt"]].mean().round(2).sort_values("usable", ascending=False))

    print("\n== clips rated Yes, and notes")
    print(df[df.usable == 2][["key", "who"]].to_string(index=False))
    print(df[df.note != ""][["key", "note"]].to_string(index=False))


if __name__ == "__main__":
    main()
