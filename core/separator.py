"""
Source separation using Meta's Demucs.

Splits a mixed audio file into stems (drums, bass, vocals, other) and
returns the path to the requested stem. For melody transcription, "other"
gives you the non-vocal, non-rhythmic instruments (e.g. guitar, piano).

Demucs downloads ~300MB of model weights on first run (cached afterward).
"""

import os
import tempfile
from pathlib import Path


def separate_stem(
    audio_path: str,
    stem: str = "other",
    out_dir: str = None,
    model: str = "htdemucs",
    verbose: bool = False,
) -> str:
    """
    Separate a single stem from a mixed audio file.

    stem options:
      'other'  — all instruments except drums, bass, vocals (best for guitar melody)
      'vocals' — singing voice (good for melodic vocal lines)
      'bass'   — bass guitar
      'drums'  — drum kit

    Returns path to the separated stem .wav file.
    """
    try:
        from demucs.api import Separator, save_audio
        import torch
    except ImportError:
        raise ImportError(
            "demucs not installed. Run: pip install demucs\n"
            "Note: this also requires PyTorch (~2GB download on first install)."
        )

    if out_dir is None:
        out_dir = tempfile.mkdtemp(prefix="tabmaker_sep_")

    if verbose:
        print(f"  Loading Demucs model '{model}' (downloads on first use)...")

    separator = Separator(model=model, progress=verbose)
    origin, separated = separator.separate_audio_file(Path(audio_path))

    if stem not in separated:
        available = list(separated.keys())
        raise ValueError(f"Stem '{stem}' not available. Options: {available}")

    stem_audio = separated[stem]

    # Demucs returns stereo — convert to the same sample rate as input
    out_path = os.path.join(out_dir, f"{Path(audio_path).stem}_{stem}.wav")
    save_audio(stem_audio, out_path, samplerate=separator.samplerate)

    if verbose:
        print(f"  Separated '{stem}' stem → {out_path}")

    return out_path
