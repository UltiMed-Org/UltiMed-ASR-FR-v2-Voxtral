#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "torch", "torchaudio", "numpy", "scipy", "speechbrain", "einops", "regex", "tqdm"]
# ///
"""Move a voice's identity by re-styling its acoustic codes (Track C, stage C1).

Why this exists
---------------
Track B tried to clone a clip by recovering its exact codes and died on the semantic
half: 8192 unordered rows per frame, no encoder to seed the search, and an encoder
cannot be trained because only 20 speakers exist to learn from. A7 found the way
around: speaker identity lives in the 36 acoustic (FSQ) codes, the semantic code only
decides how well a voice reads a language. So the semantic stream can be borrowed
from a clean reader and never searched, and the only question left is whether the
ACOUSTIC stream can be steered towards a chosen or a new speaker.

This stage asks that question offline, with no server and no GPU: take real code
sequences of one speaker, transform only their acoustic half towards another speaker's
statistics, decode with the standalone decoder (`decoder.py`), and ask ECAPA
(`voice_distance.py`) who the result sounds like. If identity follows the transform,
stage C2 can search the same small parameter space for speakers who do not exist,
and C3 checks that stage 0 keeps the identity when such a prefix conditions it.

What a transform is
-------------------
Each frame's acoustic half is 36 levels on a 0..20 grid. The statistics of a voice are
taken from the codes stage 0 minted in that voice (B7, `cache/cloning/codes/m_*.npy`,
about 18 minutes of speech per voice) plus its shipped prefix, so they describe the
speaker over many sentences rather than over one 8 s reference. Four transforms, from
cheapest to richest, all applied frame by frame and then rounded and clipped back to
the grid so every output frame is a valid code tuple (the A2 "seam" failure came from
frames that were not):

- `offset`:   y = x - mu_s + mu_t                       (36 parameters)
- `affine`:   y = (x - mu_s) / sd_s * sd_t + mu_t       (72 parameters, per dim)
- `quantile`: per dim, source CDF value -> target quantile (36 lookup tables)
- `gauss`:    optimal transport between the two full-covariance Gaussians,
              y = mu_t + A (x - mu_s), which also moves cross-dim correlations

For `novel`, a speaker who does not exist is a point in that statistics space that is
not one of the 20: an interpolation or extrapolation between two voices' Gaussians,
applied with the `gauss` map. Its success measure is the opposite of `convert`'s:
far from every shipped voice (ECAPA similarity to the nearest below about 0.5,
`voice_distance.SAME_SPEAKER`), which says nothing about naturalness, so listen.

How it is scored
----------------
Each voice gets a reference embedding: the mean ECAPA embedding of a few of its own
minted utterances, decoded the same way, so references and conversions share the
decoder's colouring and differ only by speaker. A conversion is reported with its
similarity to the source reference, to the target reference, and the nearest voice.
Shipped voices sit at most 0.53 from each other (A6), so a conversion that lands
above that on the target and below it on the source has changed speaker.

Usage
-----
    ./restyle.py convert                 # C1 grid, writes cache/cloning/C1/report.md
    ./restyle.py novel                   # interpolated / extrapolated speakers
    ./restyle.py convert --sources fr_female --targets fr_male,de_male --methods gauss
    CRISPASR_API_KEY=... ./restyle.py listen   # CER of every output vs its source decode

CPU only on purpose: the GPU belongs to training while this runs.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click
import numpy as np
import scipy.linalg
import torch
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoder import SPECIAL_TOKEN_OFFSET, load_decoder, write_wav  # noqa: E402
from voice_distance import SAME_SPEAKER, embed_wav, load_classifier  # noqa: E402
from voice_survey import character_error_rate, transcribe  # noqa: E402
from wav_stats import median_f0, read_wav  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CODES_DIR = REPO_ROOT / "cache" / "cloning" / "codes"
# The B7 held-out voice's minted utterances live apart so B7 could not train on them.
TEST_CODES_DIR = REPO_ROOT / "cache" / "cloning" / "codes_test"
OUT_DIR = REPO_ROOT / "cache" / "cloning" / "C1"

N_LEVELS = 21  # FSQ grid per acoustic dim, quantizer space 0..20
METHODS = ("offset", "affine", "quantile", "gauss")
# Utterances are cut to this many frames (12.5 Hz, so 12 s): long enough for a stable
# ECAPA embedding, short enough that a few hundred CPU decodes stay in minutes.
MAX_FRAMES = 150


def voice_files(voice: str) -> list[Path]:
    """Minted utterance files of one voice, in a stable order.

    Parameters
    ----------
    voice : str
        Voice name, e.g. `fr_female`.

    Returns
    -------
    list of Path
        `m_<voice>_<n>.npy` files from the training and held-out pools.
    """
    files = sorted(CODES_DIR.glob(f"m_{voice}_*.npy")) + sorted(TEST_CODES_DIR.glob(f"m_{voice}_*.npy"))
    return files


def all_voices() -> list[str]:
    """Every voice that has a shipped prefix recovered by B1 AND minted utterances.

    Returns
    -------
    list of str
        Names, sorted. Derived A2 voices (`d_*`) are excluded, they are not speakers,
        and so is any stray dump in the directory (e.g. `verify_*.npy`, a B1 check):
        requiring minted files keeps only the 20 voices statistics can be built for.
    """
    return sorted(p.stem for p in CODES_DIR.glob("*.npy")
                  if not p.stem.startswith(("m_", "d_")) and voice_files(p.stem))


def load_quantizer_codes(path: Path) -> np.ndarray:
    """Load a code sequence and convert it to quantizer space.

    Table-space ids (what B1 recovers and patch 0007 dumps) sit 2 above quantizer ids
    because of the 2 reserved special ids. Frames holding a special id (the trailing
    end-of-audio marker) are not audio and are dropped, which is what
    `decoder.codes_from_table_space` does too.

    Parameters
    ----------
    path : Path
        `[N, 37]` table-space code array.

    Returns
    -------
    numpy.ndarray
        `[T, 37]` int64, column 0 semantic (0..8191), columns 1..36 acoustic (0..20).
    """
    codes = np.load(path).astype(np.int64) - SPECIAL_TOKEN_OFFSET
    return codes[(codes >= 0).all(axis=1)]


class VoiceStats:
    """Acoustic-code statistics of one speaker.

    Parameters
    ----------
    acoustic : numpy.ndarray
        `[F, 36]` acoustic levels pooled over every frame of the voice.
    """

    def __init__(self, acoustic: np.ndarray) -> None:
        self.samples = acoustic.astype(np.float64)
        self.mean = self.samples.mean(axis=0)
        self.std = self.samples.std(axis=0) + 1e-6
        # A small ridge keeps the matrix square roots in `gauss` well conditioned:
        # some dims barely move for some voices.
        self.cov = np.cov(self.samples, rowvar=False) + 1e-3 * np.eye(self.samples.shape[1])

    @classmethod
    def of_voice(cls, voice: str) -> "VoiceStats":
        """Pool the shipped prefix and every minted utterance of a voice.

        Parameters
        ----------
        voice : str
            Voice name.

        Returns
        -------
        VoiceStats
            Statistics over all its frames.
        """
        paths = [CODES_DIR / f"{voice}.npy"] + voice_files(voice)
        frames = np.concatenate([load_quantizer_codes(p)[:, 1:] for p in paths])
        logger.debug(f"{voice}: {len(paths)} files, {len(frames)} frames")
        return cls(frames)


def sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    """Symmetric square root of a positive semi-definite matrix.

    Parameters
    ----------
    matrix : numpy.ndarray
        Symmetric PSD matrix.

    Returns
    -------
    numpy.ndarray
        Its symmetric square root (real part, negative eigenvalues clipped to 0).
    """
    values, vectors = scipy.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


def gaussian_ot_map(cov_s: np.ndarray, cov_t: np.ndarray) -> np.ndarray:
    """Linear part of the optimal transport map between two centred Gaussians.

    A = S^-1/2 (S^1/2 T S^1/2)^1/2 S^-1/2, the map that moves N(0, S) onto N(0, T)
    with the least squared displacement. Unlike per-dim `affine` it also rotates the
    correlations between dims, which matter if B8's finding (the acoustic dims are
    strongly coupled) holds for identity too.

    Parameters
    ----------
    cov_s, cov_t : numpy.ndarray
        `[36, 36]` source and target covariances.

    Returns
    -------
    numpy.ndarray
        `[36, 36]` matrix A.
    """
    root_s = sqrtm_psd(cov_s)
    inv_root_s = np.linalg.inv(root_s)
    return inv_root_s @ sqrtm_psd(root_s @ cov_t @ root_s) @ inv_root_s


def transform(acoustic: np.ndarray, src: VoiceStats, tgt: VoiceStats, method: str) -> np.ndarray:
    """Move an acoustic stream from one speaker's statistics to another's.

    Parameters
    ----------
    acoustic : numpy.ndarray
        `[T, 36]` levels of the utterance to convert.
    src, tgt : VoiceStats
        Statistics of the speaker the utterance is in, and of the destination.
    method : str
        One of `METHODS`.

    Returns
    -------
    numpy.ndarray
        `[T, 36]` int64 levels, rounded and clipped to the 0..20 grid so every frame is
        a valid code tuple.
    """
    x = acoustic.astype(np.float64)
    if method == "offset":
        y = x - src.mean + tgt.mean
    elif method == "affine":
        y = (x - src.mean) / src.std * tgt.std + tgt.mean
    elif method == "quantile":
        y = np.empty_like(x)
        for d in range(x.shape[1]):
            # Mid-rank CDF: on a discrete grid many frames share a level, and giving
            # them the middle of their tie keeps the map symmetric instead of pushing
            # every tie to the top of its interval.
            s = np.sort(src.samples[:, d])
            cdf = (np.searchsorted(s, x[:, d], side="left") + np.searchsorted(s, x[:, d], side="right")) / (2 * len(s))
            y[:, d] = np.quantile(tgt.samples[:, d], cdf)
    elif method == "gauss":
        y = tgt.mean + (x - src.mean) @ gaussian_ot_map(src.cov, tgt.cov).T
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.clip(np.rint(y), 0, N_LEVELS - 1).astype(np.int64)


def gauss_to(acoustic: np.ndarray, src: VoiceStats, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Apply the `gauss` map towards an arbitrary target Gaussian (for `novel`).

    Parameters
    ----------
    acoustic : numpy.ndarray
        `[T, 36]` source levels.
    src : VoiceStats
        Source statistics.
    mean, cov : numpy.ndarray
        Target mean `[36]` and covariance `[36, 36]`.

    Returns
    -------
    numpy.ndarray
        `[T, 36]` int64 levels on the grid.
    """
    y = mean + (acoustic.astype(np.float64) - src.mean) @ gaussian_ot_map(src.cov, cov).T
    return np.clip(np.rint(y), 0, N_LEVELS - 1).astype(np.int64)


class Workbench:
    """Decoder, ECAPA and the per-voice references, loaded once.

    Parameters
    ----------
    out_dir : Path
        Where wavs and reports go.
    n_ref : int
        Minted utterances per voice averaged into its reference embedding.
    """

    def __init__(self, out_dir: Path, n_ref: int) -> None:
        torch.set_num_threads(8)
        self.out_dir = out_dir
        self.decoder = load_decoder()
        self.rate = int(self.decoder.sampling_rate)
        self.ecapa = load_classifier("cpu")
        self.stats: dict[str, VoiceStats] = {}
        self.refs: dict[str, np.ndarray] = {}
        self.n_ref = n_ref

    def voice_stats(self, voice: str) -> VoiceStats:
        """Cached `VoiceStats.of_voice`."""
        if voice not in self.stats:
            self.stats[voice] = VoiceStats.of_voice(voice)
        return self.stats[voice]

    def render(self, codes: np.ndarray, path: Path) -> np.ndarray:
        """Decode quantizer codes to a wav (reused if it already exists) and embed it.

        Parameters
        ----------
        codes : numpy.ndarray
            `[T, 37]` quantizer-space codes.
        path : Path
            Destination wav.

        Returns
        -------
        numpy.ndarray
            `[192]` L2-normalised ECAPA embedding.
        """
        if not path.is_file():
            with torch.no_grad():
                wav = self.decoder.decode(torch.as_tensor(codes.T.copy())[None])
            write_wav(path, wav[0, 0], self.rate)
        return embed_wav(self.ecapa, path, "cpu")

    def reference(self, voice: str) -> np.ndarray:
        """Mean embedding of a voice's own decoded minted utterances.

        The LAST `n_ref` files are used, so the first ones stay free to serve as
        conversion sources without scoring an utterance against itself.

        Parameters
        ----------
        voice : str
            Voice name.

        Returns
        -------
        numpy.ndarray
            `[192]` L2-normalised reference embedding.
        """
        if voice not in self.refs:
            vectors = []
            for path in voice_files(voice)[-self.n_ref:]:
                codes = load_quantizer_codes(path)[:MAX_FRAMES]
                vectors.append(self.render(codes, self.out_dir / "ref" / f"{path.stem}.wav"))
            mean = np.mean(vectors, axis=0)
            self.refs[voice] = mean / np.linalg.norm(mean)
        return self.refs[voice]

    def nearest(self, embedding: np.ndarray, voices: list[str]) -> tuple[str, float]:
        """Most similar shipped voice.

        Parameters
        ----------
        embedding : numpy.ndarray
            `[192]` embedding to place.
        voices : list of str
            Candidates.

        Returns
        -------
        tuple of (str, float)
            Name and cosine similarity of the closest one.
        """
        sims = {v: float(embedding @ self.reference(v)) for v in voices}
        best = max(sims, key=sims.get)
        return best, sims[best]


def f0_of(path: Path) -> float:
    """Median F0 of a wav in Hz (a coarse, human-readable sanity column)."""
    samples, rate = read_wav(path)
    return median_f0(samples, rate)


def split(value: str | None, default: list[str]) -> list[str]:
    """Comma list option, or the default when empty."""
    return [v for v in value.split(",") if v] if value else default


@click.group()
def cli() -> None:
    """Track C: steer speaker identity through the acoustic codes only."""


@cli.command()
@click.option("--sources", default="fr_female,fr_male", show_default=True,
              help="Comma list of source voices (their utterances get converted).")
@click.option("--targets", default=None, help="Comma list of target voices (default: every voice).")
@click.option("--methods", default=",".join(METHODS), show_default=True, help="Comma list of transforms.")
@click.option("--n-src", default=2, show_default=True, help="Source utterances per source voice.")
@click.option("--n-ref", default=3, show_default=True, help="Utterances per voice in its reference embedding.")
@click.option("--out-dir", default=str(OUT_DIR), show_default=True, type=click.Path(path_type=Path))
def convert(sources: str | None, targets: str | None, methods: str, n_src: int, n_ref: int, out_dir: Path) -> None:
    """Convert source utterances towards every target voice and score who they sound like."""
    bench = Workbench(out_dir=out_dir, n_ref=n_ref)
    voices = all_voices()
    src_voices = split(sources, ["fr_female", "fr_male"])
    tgt_voices = split(targets, voices)
    method_list = split(methods, list(METHODS))
    rows: list[dict] = []
    for src in src_voices:
        for path in voice_files(src)[:n_src]:
            codes = load_quantizer_codes(path)[:MAX_FRAMES]
            original = bench.render(codes, out_dir / "src" / f"{path.stem}.wav")
            for tgt in tgt_voices:
                if tgt == src:
                    continue
                for method in method_list:
                    new = codes.copy()
                    new[:, 1:] = transform(codes[:, 1:], bench.voice_stats(src), bench.voice_stats(tgt), method)
                    wav = out_dir / "conv" / f"{path.stem}__{tgt}__{method}.wav"
                    emb = bench.render(new, wav)
                    near, near_sim = bench.nearest(emb, voices)
                    rows.append(dict(
                        source=src, utt=path.stem, target=tgt, method=method,
                        sim_src=float(emb @ bench.reference(src)),
                        sim_tgt=float(emb @ bench.reference(tgt)),
                        # How far the untouched utterance already was from the target:
                        # the baseline any transform has to beat.
                        base_tgt=float(original @ bench.reference(tgt)),
                        # How well the untouched utterance matches its OWN voice: the
                        # ceiling a perfect conversion could reach on the target side,
                        # since references and utterances differ by sentence too.
                        base_src=float(original @ bench.reference(src)),
                        nearest=near, nearest_sim=near_sim,
                        changed=float((new[:, 1:] != codes[:, 1:]).mean()),
                        f0=f0_of(wav), wav=str(wav.relative_to(out_dir)),
                    ))
                    r = rows[-1]
                    logger.info(f"{path.stem} -> {tgt:16} {method:8} src {r['sim_src']:.2f} "
                                f"tgt {r['sim_tgt']:.2f} (was {r['base_tgt']:.2f}) nearest {near} {near_sim:.2f}")
    (out_dir / "convert.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_convert_report(rows, out_dir / "report.md")


def write_convert_report(rows: list[dict], path: Path) -> None:
    """Summarise the conversion grid per method as markdown.

    Parameters
    ----------
    rows : list of dict
        One per conversion, as built by `convert`.
    path : Path
        Report destination.
    """
    lines = ["# C1 conversion report", "",
             f"A conversion 'hits' when it lands on the target (sim_tgt > {SAME_SPEAKER}) and "
             "the nearest shipped voice is the target. Similarities are ECAPA cosines to each "
             "voice's reference (mean of its own decoded minted utterances).", "",
             "base_src is the untouched utterance against its own voice (the ceiling), base_tgt "
             "the untouched utterance against the target (the floor).", "",
             "| method | n | mean sim_src | mean sim_tgt | mean base_tgt | mean base_src | nearest = target | sim_tgt > threshold | frames changed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for method in dict.fromkeys(r["method"] for r in rows):
        sub = [r for r in rows if r["method"] == method]
        lines.append(
            f"| {method} | {len(sub)} | {np.mean([r['sim_src'] for r in sub]):.3f} "
            f"| {np.mean([r['sim_tgt'] for r in sub]):.3f} | {np.mean([r['base_tgt'] for r in sub]):.3f} "
            f"| {np.mean([r['base_src'] for r in sub]):.3f} "
            f"| {np.mean([r['nearest'] == r['target'] for r in sub]):.0%} "
            f"| {np.mean([r['sim_tgt'] > SAME_SPEAKER for r in sub]):.0%} "
            f"| {np.mean([r['changed'] for r in sub]):.0%} |")
    lines += ["", "## Per target (best method by sim_tgt)", "",
              "| source | target | best method | sim_tgt | base_tgt | nearest |", "|---|---|---|---|---|---|"]
    pairs = dict.fromkeys((r["source"], r["target"]) for r in rows)
    for src, tgt in pairs:
        sub = [r for r in rows if r["source"] == src and r["target"] == tgt]
        best = max(sub, key=lambda r: r["sim_tgt"])
        lines.append(f"| {src} | {tgt} | {best['method']} | {best['sim_tgt']:.2f} | {best['base_tgt']:.2f} "
                     f"| {best['nearest']} ({best['nearest_sim']:.2f}) |")
    path.write_text("\n".join(lines) + "\n")
    logger.success(f"report in {path}")


@cli.command()
@click.option("--source", default="fr_female", show_default=True, help="Voice whose utterances carry the content.")
@click.option("--n-pairs", default=12, show_default=True, help="Random voice pairs to interpolate between.")
@click.option("--ts", default="0.5,1.5", show_default=True,
              help="Comma list of positions on the a->b line (0.5 midpoint, 1.5 extrapolation past b).")
@click.option("--n-ref", default=3, show_default=True, help="Utterances per voice in its reference embedding.")
@click.option("--seed", default=0, show_default=True, help="Seed for the pair draw.")
@click.option("--out-dir", default=str(OUT_DIR), show_default=True, type=click.Path(path_type=Path))
def novel(source: str, n_pairs: int, ts: str, n_ref: int, seed: int, out_dir: Path) -> None:
    """Make speakers who are none of the 20, by moving between two voices' Gaussians."""
    bench = Workbench(out_dir=out_dir, n_ref=n_ref)
    voices = all_voices()
    rng = random.Random(seed)
    pairs = [tuple(rng.sample(voices, 2)) for _ in range(n_pairs)]
    path = voice_files(source)[0]
    codes = load_quantizer_codes(path)[:MAX_FRAMES]
    # The untouched decode is what `listen` compares every novel output against.
    bench.render(codes, out_dir / "src" / f"{path.stem}.wav")
    src = bench.voice_stats(source)
    rows: list[dict] = []
    for a, b in pairs:
        sa, sb = bench.voice_stats(a), bench.voice_stats(b)
        for t in (float(x) for x in ts.split(",")):
            # Means move on the straight line; covariances on the same line, which stays
            # positive definite for t in [0, 1] and is ridged back to PD past it.
            mean = (1 - t) * sa.mean + t * sb.mean
            cov = (1 - t) * sa.cov + t * sb.cov
            values, vectors = np.linalg.eigh(cov)
            cov = (vectors * np.clip(values, 1e-2, None)) @ vectors.T
            new = codes.copy()
            new[:, 1:] = gauss_to(codes[:, 1:], src, mean, cov)
            wav = out_dir / "novel" / f"{a}__{b}__t{t:g}.wav"
            emb = bench.render(new, wav)
            near, near_sim = bench.nearest(emb, voices)
            rows.append(dict(a=a, b=b, t=t, utt=path.stem, sim_a=float(emb @ bench.reference(a)),
                             sim_b=float(emb @ bench.reference(b)), nearest=near, nearest_sim=near_sim,
                             f0=f0_of(wav), wav=str(wav.relative_to(out_dir))))
            r = rows[-1]
            logger.info(f"{a:16} -> {b:16} t={t:g}: sim_a {r['sim_a']:.2f} sim_b {r['sim_b']:.2f} "
                        f"nearest {near} {near_sim:.2f} f0 {r['f0']:.0f}")
    (out_dir / "novel.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines = ["# C1 novel speakers", "",
             f"Novel = nearest shipped voice below {SAME_SPEAKER}. Says nothing about naturalness: listen.", "",
             "| a | b | t | sim_a | sim_b | nearest | novel | f0 | wav |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['a']} | {r['b']} | {r['t']:g} | {r['sim_a']:.2f} | {r['sim_b']:.2f} "
                     f"| {r['nearest']} ({r['nearest_sim']:.2f}) | {'yes' if r['nearest_sim'] < SAME_SPEAKER else 'no'} "
                     f"| {r['f0']:.0f} | {r['wav']} |")
    (out_dir / "novel.md").write_text("\n".join(lines) + "\n")
    logger.success(f"report in {out_dir / 'novel.md'}")


@cli.command()
@click.option("--url", default="http://localhost:8002", show_default=True, help="CrispASR base URL.")
@click.option("--api-key", default=None, envvar="CRISPASR_API_KEY", help="ASR API key (env: CRISPASR_API_KEY).")
@click.option("--model", default=None, envvar="CRISPASR_MODEL", help="ASR model name (env: CRISPASR_MODEL).")
@click.option("--out-dir", default=str(OUT_DIR), show_default=True, type=click.Path(path_type=Path))
@click.option("--hyps", default=None, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Read transcripts from this jsonl ({audio: abs path, hyp: text}) instead of calling CrispASR.")
def listen(url: str, api_key: str | None, model: str | None, out_dir: Path, hyps: Path | None) -> None:
    """Score intelligibility of every `convert` and `novel` output with CrispASR.

    `--hyps` swaps CrispASR for transcripts made elsewhere, in the format the
    ultra ONNX repo's `scripts/drug-rules/transcribe_onnx.py` writes. That one runs
    parakeet ultra on CPU, so intelligibility can be scored while the GPU (and
    with it CrispASR) is busy, and it is the base model UltiMed trains from, i.e.
    the listener whose opinion of the audio matters most.

    ECAPA alone cannot tell a new speaker from broken audio: noise also sits far from
    every reference. So each output is transcribed and compared, as CER, with the
    transcript of the UNTOUCHED decode of the same utterance. That reference is the
    ASR's own reading of the source, not the minted text, so the number isolates what
    the transform cost (0 = the transform kept every character the ASR heard before).
    Results are written back into `convert.jsonl` / `novel.jsonl` as `cer`, and a
    summary is appended to `listen.md`.
    """
    heard: dict[Path, str] = {}
    if hyps is not None:
        for line in hyps.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            heard[Path(row["audio"]).resolve()] = row["hyp"]
        logger.info(f"{len(heard)} transcripts from {hyps.name}")

    def hear(wav: Path) -> str:
        wav = wav.resolve()
        if wav not in heard:
            if hyps is not None:
                raise click.ClickException(f"{wav} has no transcript in {hyps}")
            heard[wav] = transcribe(wav, url=url, api_key=api_key, model=model, language="fr")
        return heard[wav]

    asr = f"`{hyps.name}`" if hyps is not None else "CrispASR"
    lines = [f"# C1 intelligibility ({asr} CER vs the untouched source decode)", ""]
    for name in ("convert", "novel"):
        path = out_dir / f"{name}.jsonl"
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            # Both commands render the untouched source to src/<utt>.wav.
            ref = hear(out_dir / "src" / f"{r['utt']}.wav")
            if not ref:
                # An empty reference means the server refused or is down (transcribe
                # logs why and returns ""), and every CER would silently become NaN.
                raise click.ClickException(f"empty transcript for the source of {r['wav']}" + ("" if hyps else f": is CrispASR up on {url}?"))
            r["hyp"] = hear(out_dir / r["wav"])
            r["cer"] = character_error_rate(ref, r["hyp"])
            logger.info(f"{name} {r['wav']}: cer {r['cer']:.2f}")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        key = "method" if name == "convert" else "t"
        lines += [f"## {name}", "", f"| {key} | n | median cer | cer < 0.2 |", "|---|---|---|---|"]
        for value in dict.fromkeys(r[key] for r in rows):
            sub = [r["cer"] for r in rows if r[key] == value]
            lines.append(f"| {value} | {len(sub)} | {np.median(sub):.2f} | {np.mean(np.array(sub) < 0.2):.0%} |")
        lines.append("")
    (out_dir / "listen.md").write_text("\n".join(lines) + "\n")
    logger.success(f"report in {out_dir / 'listen.md'}")


if __name__ == "__main__":
    cli()
