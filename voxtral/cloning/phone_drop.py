#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "numpy", "scipy", "soundfile", "pyloudnorm", "onnxruntime", "kaldi-native-fbank", "huggingface_hub"]
# ///
"""Copy a pile of wavs to the phone drop box, loudness-matched and ordered by voice.

Why this exists
---------------
Listening tests happen on a phone, through the Nextcloud drop box. Two things
made the raw C1 renders (`restyle.py`) painful there:

1. Levels. The decoder output of a re-styled code stream can sit 15 dB below
   an untouched decode, so a quiet clip after a loud one is either inaudible or
   makes you reach for the volume. Every file is therefore gain-matched to one
   integrated loudness (ITU-R BS.1770, `pyloudnorm`).
2. Order. Judging "does this conversion sound like voice X" is easiest when
   the clips that sound alike play back to back. The files are sorted by
   speaker-embedding similarity so a phone file manager sorting by name plays
   similar voices one after the other.

Why the original level is kept
------------------------------
Gain can create artifacts of its own: a clip boosted by +18 dB also raises its
noise floor and decoder hiss by 18 dB. So the original integrated loudness and
the gain applied are written in each file name AND in the index, and a listener
who hears hiss can tell whether it was amplified (`g+18`) or was there already
(`g+0`). No limiter or compressor is used, because that would add artifacts the
listener cannot attribute: when the gain needed to reach the target would push
the peak above the ceiling, the gain is CAPPED instead (that file plays quieter
than the others and the index says `capped`).

Which embedding, and why not ECAPA
----------------------------------
The ordering uses CAM++ (3D-Speaker `speech_campplus_sv_zh_en_16k-common_advanced`,
the sherpa-onnx ONNX export), the same speaker model parakeet_web uses for
diarization. ECAPA (`voice_distance.py`) is what scored the C1 conversions, so
ordering with a DIFFERENT model gives the listener a second, independent
opinion: if a conversion that ECAPA called "target voice" lands next to the
target's reference under CAM++ too, the claim survives a model swap.

The front-end follows sherpa-onnx exactly by using the same library it uses
(`kaldi-native-fbank`): 80 mel bins, 25 ms / 10 ms frames, no dither, samples
in [-1, 1] (the model's `normalize_samples=1` metadata), then the per-bin mean
over time is subtracted (`feature_normalize_type=global-mean`). Embeddings are
taken on the ORIGINAL audio, before any gain, so the ordering does not depend
on the loudness fix.

How the order is built
----------------------
Cosine distances between all embeddings, average-linkage hierarchical
clustering, then `scipy`'s optimal leaf ordering, which flips subtrees so that
ADJACENT leaves are as close as possible (a plain dendrogram order only
guarantees each subtree is contiguous). Cutting the tree at `1 - same_speaker`
gives the cluster number written in the file name, so `c03` files are one
group of voices that CAM++ thinks could be the same person.

Layout produced
---------------
<dest>/README.md   what this is, settings, the full index as a table
<dest>/index.csv   the same index, machine readable
<dest>/NNN_cCC_<role>_<stem>__lufs-31_g+11.wav

`role` is the name of the directory a file came from (for C1: src, ref, conv,
novel), `lufs-31` the original integrated loudness, `g+11` the gain applied in
dB. Extra per-file columns (similarities, nearest voice, F0...) come from any
`--meta` jsonl whose rows carry a `wav` path relative to the jsonl's directory,
like the ones `restyle.py` writes.

Written with Claude Code.
"""

from __future__ import annotations

import csv
import json
import shutil
from math import gcd
from pathlib import Path

import click
import numpy as np
import soundfile
from loguru import logger
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
from scipy.signal import resample_poly
from scipy.spatial.distance import squareform

# sherpa-onnx's export of the multilingual CAM++; parakeet_web defaults to the
# same file (`app/ui/src/lib/diarizationModels.js`), so both projects judge
# speakers with one model.
CAMPPLUS_REPO = "csukuangfj/speaker-embedding-models"
CAMPPLUS_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
CAMPPLUS_RATE = 16000

# -23 LUFS (the EBU R128 broadcast level) leaves 22 dB of headroom under the
# -1 dBFS ceiling. Voxtral renders measured on C1 have a crest factor (sample
# peak minus integrated loudness) of 17.6 to 24 dB, median about 19.5: at
# -20 LUFS 72 of 124 files had to be capped, which defeats the equalization,
# at -23 only the few spikiest ones are.
TARGET_LUFS = -23.0
PEAK_CEILING_DBFS = -1.0


def collect(paths: tuple[Path, ...]) -> list[Path]:
    """Expand directories into their wavs and keep the given order otherwise.

    Parameters
    ----------
    paths : tuple of Path
        Wav files and/or directories (non-recursive).

    Returns
    -------
    list of Path
        Unique wav paths, resolved.
    """
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(path.glob("*.wav")))
        else:
            found.append(path)
    unique = list(dict.fromkeys(p.resolve() for p in found))
    if not unique:
        raise click.ClickException("no wav file given")
    return unique


def read_meta(files: tuple[Path, ...]) -> dict[Path, dict]:
    """Map every wav named in the `--meta` jsonl files to its row.

    Parameters
    ----------
    files : tuple of Path
        Jsonl files whose rows carry a `wav` path relative to the file's dir.

    Returns
    -------
    dict
        Resolved wav path -> row (the `wav` key removed).
    """
    meta: dict[Path, dict] = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            wav = (path.parent / row.pop("wav")).resolve()
            meta[wav] = row
    return meta


def mono(path: Path) -> tuple[np.ndarray, int]:
    """Read a wav as float64 mono in [-1, 1]."""
    samples, rate = soundfile.read(str(path), dtype="float64", always_2d=True)
    return samples.mean(axis=1), rate


def db(value: float) -> float:
    """Amplitude ratio to dB, -inf for silence."""
    return 20.0 * np.log10(value) if value > 0 else float("-inf")


def level_plan(samples: np.ndarray, rate: int, target: float, ceiling: float) -> dict:
    """Measure a clip and decide its gain.

    Parameters
    ----------
    samples : np.ndarray
        Mono float samples.
    rate : int
        Sample rate.
    target : float
        Target integrated loudness, LUFS.
    ceiling : float
        Highest allowed sample peak after gain, dBFS.

    Returns
    -------
    dict
        lufs (original), peak_dbfs (original), gain_db, capped (bool).
    """
    # Imported here, not at the top, because longform_qc.py imports this module for
    # its CAM++ helpers in its own uv env, which has no reason to carry pyloudnorm.
    import pyloudnorm

    lufs = pyloudnorm.Meter(rate).integrated_loudness(samples)
    peak = db(float(np.abs(samples).max()))
    if not np.isfinite(lufs):
        # Silent (or under 400 ms) clip: BS.1770 gating returns -inf. Leave it
        # untouched rather than divide by nothing; the index shows the -inf.
        return {"lufs": lufs, "peak_dbfs": peak, "gain_db": 0.0, "capped": False}
    gain = target - lufs
    capped = peak + gain > ceiling
    if capped:
        gain = ceiling - peak
    return {"lufs": lufs, "peak_dbfs": peak, "gain_db": gain, "capped": capped}


def load_campplus(model: Path | None, threads: int = 0):
    """Open the CAM++ ONNX session, downloading the sherpa-onnx export if needed.

    Parameters
    ----------
    model : Path | None
        Local ONNX file, or None to download the sherpa-onnx export from the Hub.
    threads : int
        onnxruntime intra-op threads; 0 keeps its default (one per physical core).
        Callers that run several sessions in parallel processes pass a small number,
        otherwise N processes x all cores oversubscribe the CPU: 12 default sessions
        used 35 cores for 7 min where a few threads each would do the same work.
    """
    import onnxruntime

    if model is None:
        from huggingface_hub import hf_hub_download

        model = Path(hf_hub_download(repo_id=CAMPPLUS_REPO, filename=CAMPPLUS_FILE))
    logger.info(f"CAM++ model: {model.name}")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def campplus_embedding(session, samples: np.ndarray, rate: int) -> np.ndarray:
    """Embed one clip with CAM++, front-end identical to sherpa-onnx.

    Parameters
    ----------
    session : onnxruntime.InferenceSession
        From `load_campplus`.
    samples : np.ndarray
        Mono float samples in [-1, 1].
    rate : int
        Their sample rate (resampled to 16 kHz here).

    Returns
    -------
    np.ndarray
        Unit-norm (192,) embedding.
    """
    import kaldi_native_fbank as knf

    if rate != CAMPPLUS_RATE:
        # Polyphase resampling: 24 kHz -> 16 kHz is up 2 / down 3.
        common = gcd(rate, CAMPPLUS_RATE)
        samples = resample_poly(samples, CAMPPLUS_RATE // common, rate // common)
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = CAMPPLUS_RATE
    opts.frame_opts.dither = 0.0
    opts.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(CAMPPLUS_RATE, samples.astype(np.float32).tolist())
    fbank.input_finished()
    feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
    feats = feats - feats.mean(axis=0, keepdims=True)
    (embedding,) = session.run(None, {"x": feats[None].astype(np.float32)})
    vector = embedding[0].astype(np.float64)
    return vector / np.linalg.norm(vector)


def voice_order(embeddings: np.ndarray, same_speaker: float) -> tuple[list[int], list[int]]:
    """Order clips so neighbours sound alike, and number the voice groups.

    Parameters
    ----------
    embeddings : np.ndarray
        (n, d) unit-norm embeddings.
    same_speaker : float
        Cosine similarity above which two clips count as one voice group.

    Returns
    -------
    (list of int, list of int)
        Play order (indices into `embeddings`) and, per play position, a group
        number counted from 1 in order of first appearance.
    """
    if len(embeddings) < 2:
        return list(range(len(embeddings))), [1] * len(embeddings)
    distance = np.clip(1.0 - embeddings @ embeddings.T, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    tree = optimal_leaf_ordering(linkage(condensed, method="average"), condensed)
    order = [int(i) for i in leaves_list(tree)]
    raw = fcluster(tree, t=1.0 - same_speaker, criterion="distance")
    # fcluster's labels are arbitrary; renumber them along the play order so
    # c01 is the first group heard, c02 the next, and so on.
    renumber: dict[int, int] = {}
    groups = [renumber.setdefault(int(raw[i]), len(renumber) + 1) for i in order]
    return order, groups


def write_index(*, rows: list[dict], dest: Path, columns: list[str], settings: dict) -> None:
    """Write index.csv and README.md describing every file in play order.

    The CSV also gets a `source` column (the original wav's absolute path), which
    tools like `rate_server.py` need to join a copy back to its transcript and its
    metadata. The README leaves it out: on a phone it is just noise.
    """
    with (dest / "index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*columns, "source"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:.2f}" if np.isfinite(value) else str(value)
        return "" if value is None else str(value)

    lines = [
        f"# {settings['title']}",
        "",
        "Generated with Claude Code by `voxtral/cloning/phone_drop.py`.",
        "",
        f"Every file is gain-matched to {settings['target_lufs']:.0f} LUFS (ITU-R BS.1770), "
        f"peak ceiling {settings['ceiling']:.0f} dBFS, no limiter. "
        "In each name, `lufs-31` is the ORIGINAL loudness and `g+11` the gain applied in dB: "
        "hiss or noise in a file with a big `g` may simply be amplified decoder noise, "
        "while the same artifact at `g+0` is in the render itself. "
        "`capped` means the full gain would have clipped, so that file stays quieter.",
        "",
        "Files are ordered by speaker similarity (CAM++ embeddings, average linkage, optimal leaf ordering), "
        "so similar voices play back to back. "
        f"`cNN` is the voice group: clips with CAM++ cosine above about {settings['same_speaker']:.2f} share a number. "
        "`sim_prev` is the CAM++ cosine with the previous file, a drop marks a voice change.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    lines += ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    (dest / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@click.command()
@click.argument("inputs", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dest", required=True, type=click.Path(file_okay=False, path_type=Path), help="Directory to create (must not exist, or pass --replace).")
@click.option("--meta", "meta_files", multiple=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Jsonl with a `wav` column; its other columns go to the index.")
@click.option("--meta-columns", default="", help="Comma list of meta columns to show (default: all).")
@click.option("--title", default="Audition", show_default=True, help="README heading.")
@click.option("--target-lufs", default=TARGET_LUFS, show_default=True, help="Integrated loudness every file is brought to.")
@click.option("--ceiling", default=PEAK_CEILING_DBFS, show_default=True, help="Sample-peak ceiling in dBFS; gain is capped below it.")
@click.option("--same-speaker", default=0.5, show_default=True, help="CAM++ cosine above which clips share a group number.")
@click.option("--model", default=None, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Local CAM++ ONNX (default: download the sherpa-onnx export from HF).")
@click.option("--replace", is_flag=True, help="Delete an existing --dest first.")
def main(
    *,
    inputs: tuple[Path, ...],
    dest: Path,
    meta_files: tuple[Path, ...],
    meta_columns: str,
    title: str,
    target_lufs: float,
    ceiling: float,
    same_speaker: float,
    model: Path | None,
    replace: bool,
) -> None:
    """Loudness-match INPUTS (wavs or directories) and copy them into DEST in voice order."""
    wavs = collect(inputs)
    meta = read_meta(meta_files)
    logger.info(f"{len(wavs)} wavs, {len(meta)} meta rows")
    if dest.exists():
        if not replace:
            raise click.ClickException(f"{dest} exists, pass --replace to overwrite it")
        shutil.rmtree(dest)

    session = load_campplus(model)
    clips: list[dict] = []
    embeddings = []
    for wav in wavs:
        samples, rate = mono(wav)
        plan = level_plan(samples, rate, target_lufs, ceiling)
        embeddings.append(campplus_embedding(session, samples, rate))
        clips.append({"wav": wav, "rate": rate, "samples": samples, **plan})
    embeddings = np.stack(embeddings)

    order, groups = voice_order(embeddings, same_speaker)
    shown = [c for c in meta_columns.split(",") if c] or sorted({k for row in meta.values() for k in row})
    dest.mkdir(parents=True)
    rows: list[dict] = []
    for rank, (index, group) in enumerate(zip(order, groups), start=1):
        clip = clips[index]
        role = clip["wav"].parent.name
        name = (
            f"{rank:03d}_c{group:02d}_{role}_{clip['wav'].stem}"
            f"__lufs{clip['lufs']:+.0f}_g{clip['gain_db']:+.0f}{'_capped' if clip['capped'] else ''}.wav"
        )
        gained = clip["samples"] * 10 ** (clip["gain_db"] / 20)
        # PCM_16 like the renders themselves; the gain plan keeps |x| under the
        # ceiling so the clip below only guards rounding.
        soundfile.write(str(dest / name), np.clip(gained, -1.0, 1.0), clip["rate"], subtype="PCM_16")
        previous = embeddings[order[rank - 2]] if rank > 1 else None
        rows.append(
            {
                "rank": rank,
                "group": group,
                "file": name,
                "source": str(clip["wav"]),
                "role": role,
                "lufs": clip["lufs"],
                "peak_dbfs": clip["peak_dbfs"],
                "gain_db": clip["gain_db"],
                "capped": clip["capped"],
                "sim_prev": float(embeddings[index] @ previous) if previous is not None else None,
                **{k: meta.get(clip["wav"], {}).get(k) for k in shown},
            }
        )
    columns = ["rank", "group", "file", "role", "lufs", "peak_dbfs", "gain_db", "capped", "sim_prev", *shown]
    write_index(
        rows=rows,
        dest=dest,
        columns=columns,
        settings={"title": title, "target_lufs": target_lufs, "ceiling": ceiling, "same_speaker": same_speaker},
    )
    gains = np.array([r["gain_db"] for r in rows])
    logger.success(
        f"{len(rows)} files in {max(groups)} voice groups -> {dest} "
        f"(gain min {gains.min():+.1f} median {np.median(gains):+.1f} max {gains.max():+.1f} dB, "
        f"{sum(r['capped'] for r in rows)} capped)"
    )


if __name__ == "__main__":
    main()
