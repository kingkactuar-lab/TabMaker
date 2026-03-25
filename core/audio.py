import os
import tempfile
from pathlib import Path
from typing import Tuple

import numpy as np
import librosa


def load_audio(path: str, sr: int = 22050, start: float = 0.0, end: float = None) -> Tuple[np.ndarray, int]:
    """Load an audio file, optionally trimmed to [start, end] seconds."""
    y, sr_out = librosa.load(path, sr=sr, mono=True, offset=start, duration=None if end is None else end - start)
    return y, sr_out


def get_tempo(y: np.ndarray, sr: int) -> float:
    """Estimate tempo in BPM from audio samples."""
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.atleast_1d(tempo)[0])


def download_youtube(url: str, out_dir: str = None) -> str:
    """
    Download audio from a YouTube URL.
    Returns path to the resulting .wav file.
    Requires ffmpeg installed on the system.
    """
    try:
        import yt_dlp
    except ImportError:
        raise ImportError("yt-dlp not installed. Run: pip install yt-dlp")

    if out_dir is None:
        out_dir = tempfile.mkdtemp()

    out_template = os.path.join(out_dir, "%(title)s.%(ext)s")

    opts = {
        "format": "bestaudio/best",
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
            "preferredquality": "192",
        }],
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    wavs = list(Path(out_dir).glob("*.wav"))
    if not wavs:
        raise RuntimeError("yt-dlp ran but no .wav file was produced. Is ffmpeg installed?")

    return str(wavs[0])
