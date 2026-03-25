# TabMaker — Manually Installed Packages

Packages installed globally (not via requirements.txt).
To uninstall TabMaker entirely, remove these.

## Core (from requirements.txt)
```
pip install librosa soundfile numpy yt-dlp google-generativeai python-dotenv
```

## Piano transcription engine
```
pip install piano_transcription_inference
pip install torch --index-url https://download.pytorch.org/whl/cpu
```
Installs: piano-transcription-inference, torchlibrosa, torch
Model weights (~100MB) download to cache on first run.

## Optional — source separation (not installed yet)
```
pip install demucs
```
Installs: demucs + torch (if not already present)

## To uninstall everything
```
pip uninstall piano-transcription-inference torchlibrosa torch
pip uninstall librosa soundfile numpy yt-dlp google-generativeai python-dotenv
```
