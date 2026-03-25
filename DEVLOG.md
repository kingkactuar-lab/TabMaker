# TabMaker Dev Log

## The Idea
We wanted an app that listens to music and writes out guitar/ukulele tabs you can actually play —
note for note, with fingering positions chosen to be as easy on your hands as possible.
Target: beginner to intermediate players. Input: YouTube videos or audio files.

---

## Brainstorm
- Audio goes in, tabs come out
- Needs to understand *where* to put your fingers, not just *what* note to play
- Same note can be played in 5 different spots on a guitar neck — pick the easiest one
- Piano visualization videos (keys lighting up) = ideal input since the audio is clean
- Ukulele and guitar have totally different string layouts, so both need their own maps
- Difficulty levels: beginner stays near the bottom of the neck, advanced can go anywhere

---

## The Plan
We broke the problem into a pipeline of steps:

```
YouTube URL / audio file
    → download audio (yt-dlp)
    → detect notes (transcription engine)
    → filter to melody line
    → map notes to fret positions (fretboard model)
    → pick the ergonomic fingering path (Viterbi optimizer)
    → draw the tab (ASCII renderer)
    → optional: Gemini AI coaching
```

Each step is its own file so pieces can be swapped out easily.

---

## Building It

### Fretboard model
Mapped out every note on guitar (EADGBE) and ukulele (GCEA) as a lookup table.
Any MIDI note number → list of (string, fret) pairs where you can play it.

### Ergonomic optimizer (the smart part)
Used the **Viterbi algorithm** — the same math that powers speech recognition.
For each note, there are several places to play it. Viterbi finds the sequence of positions
that costs the least physical effort across the whole piece:
- Jumping up the neck = expensive
- Staying near open strings = cheap
- Beginner mode: heavy penalty for leaving frets 0–4

### ASCII tab renderer
Converts notes + positions into readable tab format.
Uses the detected tempo to place notes on a 16th-note timing grid with bar lines.

### YouTube download
`yt-dlp` + `ffmpeg` downloads audio from any YouTube URL as a .wav file.

---

## Issues & Fixes

### ❌ Python 3.14 vs TensorFlow
**Problem:** The best transcription library (Spotify's Basic Pitch) requires TensorFlow,
which doesn't support Python 3.14 yet.
**Fix:** Switched to `librosa.pyin()` as a fallback — it detects pitch without TensorFlow.

### ❌ pyin produced bad tabs
**Problem:** pyin is monophonic (one note at a time). Piano recordings have many simultaneous
notes and it got confused, detecting wrong pitches and splitting one held note into many tiny notes.
**Fix attempt 1:** Added median smoothing — smoothed out the jitter so held notes stay as one note.
**Fix attempt 2:** Tried Gemini AI audio transcription via API — hit the free quota limit immediately.
**Fix attempt 3:** Installed `piano_transcription_inference` — a PyTorch model trained specifically
on piano recordings. The MIDI it produced sounded perfect.

### ❌ ffmpeg not found
**Problem:** yt-dlp needs ffmpeg to convert audio formats. Windows doesn't have it by default.
**Fix:** Install via `winget install ffmpeg`.

### ❌ wget not found (model download)
**Problem:** `piano_transcription_inference` downloads its model weights using `wget`,
which doesn't exist on Windows.
**Fix:** Downloaded the model manually using Python's built-in `urllib`.

### ❌ numpy array can't convert to scalar
**Problem:** Newer librosa returns tempo as a numpy array instead of a plain number.
**Fix:** Wrapped it in `np.atleast_1d(tempo)[0]` to always get a plain float.

### ❌ Unicode crash in PowerShell
**Problem:** The app used fancy `─` line characters that Windows terminal can't display.
**Fix:** Replaced with plain `-` dashes.

### ❌ Temp .wav files accumulating
**Problem:** Every YouTube download left a .wav file sitting in the system temp folder.
**Fix:** Pipeline now deletes the temp .wav after transcription is done.

### ❌ MIDI file disappeared
**Problem:** The transcription wrote a MIDI file to a temp path then deleted it,
so the user couldn't listen to it to check quality.
**Fix:** Added `--save-midi output.mid` flag to keep it at a named path.

### ❌ Spurious random notes in the tab
**Problem:** Piano MIDI has melody + chords + bass all mixed together.
The melody filter grabs the highest note per time window, but in gaps between
melody notes it grabs bass/chord notes instead, spraying random low notes into the tab.
**Fix:** Added `filter_outliers()` — looks at each note's neighbors and removes any note
that jumps too far away from the surrounding melody context.

### ❌ Rerunning the full pipeline just to tweak the tab
**Problem:** Every tab adjustment meant re-downloading YouTube and re-running the slow AI model.
**Fix:** Added direct MIDI input — pass a `.mid` file and it skips straight to tab generation.
Fast iteration: generate MIDI once, tune the tab output as many times as you want.

---

### ✅ Two-step workflow
**Problem:** The single-command pipeline re-downloaded and re-transcribed every time you
wanted to tweak the tab output. Slow, and you couldn't verify the transcription was good
before wasting time on tab generation.
**Fix:** Split into two explicit commands:
- `extract` — download + transcribe → saves a MIDI file. User listens, decides if it's good.
- `tab` — takes the verified MIDI → generates the tab. Fast, no re-downloading.

---

## Current State
- YouTube → MIDI works well (piano recordings)
- Melody extraction getting close — outlier filter cleaning up most junk notes
- Tab renderer outputs playable ASCII tab with timing grid
- Difficulty levels control how far up the neck the optimizer is allowed to go
- Gemini integration built but quota-limited on free tier

## What's Left
- Further tune the outlier filter for cleaner melody lines
- Possibly improve the tab renderer for readability
- Web UI + Cloudflare Tunnel for remote access (future)
