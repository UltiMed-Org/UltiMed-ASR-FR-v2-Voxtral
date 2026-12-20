"""CAM++ speaker embeddings: the one front-end every script here judges voices with.

Home: this repo (`voxtral/cloning/`). Used by `phone_drop.py` (voice maps), by
`longform_qc.py` (the speaker-drift gate of the long-take QC), by
`release/build_release.py` (timbre dedup), and shipped by that same build into the
release's `server/` folder, where `client.py` uses it to reroll takes whose voice
drifted. One copy, so the client's drift check measures exactly what the QC measured.

The model is sherpa-onnx's export of the multilingual 3D-Speaker CAM++; parakeet_web
defaults to the same file (`app/ui/src/lib/diarizationModels.js`), so both projects
judge speakers with one model. It turns any clip into a unit-norm (192,) vector, and
the cosine of two vectors says how alike the two speakers sound: two takes of one
Voxtral voice score a median of about 0.92, two different shipped voices about 0.20.

Drift is that cosine between the first and the last `DRIFT_SECONDS` of one take. A
derived voice that wanders off mid-take (the failure that made them unreliable past
60 s) scores low, e.g. 0.30, where a stable take stays above 0.75.

Written with Claude Code.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from loguru import logger

CAMPPLUS_REPO = "csukuangfj/speaker-embedding-models"
CAMPPLUS_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
CAMPPLUS_RATE = 16000

# Seconds of audio at each end compared for speaker drift. 15 s rather than 20 so the
# two ends of a 60 s prefix stay 30 s apart, and still enough speech for CAM++.
DRIFT_SECONDS = 15.0
# Below this head-vs-tail cosine a take counts as drifted. The long-take QC gated every
# voice on it; every voice the release kept scored at least 0.75 on all 13 of its
# 60 s takes, so on those voices 0.45 only catches a real derailment.
DRIFT_GATE = 0.45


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

    Returns
    -------
    onnxruntime.InferenceSession
        CPU session, input "x" = (1, frames, 80) fbank features.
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
    # Heavy imports stay inside the functions that need them, so that importing this
    # module for its constants (longform_qc does at load time) needs numpy and loguru only.
    import kaldi_native_fbank as knf
    from scipy.signal import resample_poly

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


def head_tail_similarity(*, session, samples: np.ndarray, rate: int,
                         span_seconds: float = DRIFT_SECONDS) -> float:
    """CAM++ cosine between the first and the last `span_seconds` of one take.

    Parameters
    ----------
    session : onnxruntime.InferenceSession
        From `load_campplus`.
    samples : np.ndarray
        Mono float samples in [-1, 1] of the whole take (or of the prefix to judge).
    rate : int
        Their sample rate.
    span_seconds : float
        Length of each end. With the default 15 s, a 40 s take compares 0-15 s
        against 25-40 s.

    Returns
    -------
    float
        Cosine in [-1, 1], rounded to 4 decimals; NaN when the take is shorter than
        twice `span_seconds`, where the two ends would overlap and the number would
        say nothing about drift.
    """
    span = int(span_seconds * rate)
    if len(samples) < 2 * span:
        return float("nan")
    head = campplus_embedding(session, samples[:span], rate)
    tail = campplus_embedding(session, samples[-span:], rate)
    return round(float(head @ tail), 4)
