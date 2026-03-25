# TabMaker

Transcribes audio / YouTube videos into guitar or ukulele tabs.

## Setup

```powershell
pip install -r requirements.txt
pip install piano_transcription_inference
pip install torch --index-url https://download.pytorch.org/whl/cpu
winget install ffmpeg
```

---

## Workflow

### Step 1 — Extract MIDI

```powershell
python main.py extract <source> --out <file.mid> [options]
```

| Flag | Short | Default | Description |
|---|---|---|---|
| `--out` | `-o` | required | Path to save the MIDI file |
| `--engine` | | `piano` | Transcription engine: `piano`, `pyin`, `gemini` |
| `--start` | `-s` | `0` | Skip this many seconds of intro |
| `--end` | `-e` | end of file | Stop at this timestamp in seconds |

**Examples:**
```powershell
# YouTube, full song
python main.py extract "https://www.youtube.com/watch?v=VIDEO_ID" --out song.mid

# YouTube, trim intro and outro
python main.py extract "https://www.youtube.com/watch?v=VIDEO_ID" --start 5 --end 120 --out song.mid

# Local audio file
python main.py extract song.wav --out song.mid

# Use pyin engine instead of piano model
python main.py extract song.wav --engine pyin --out song.mid
```

**Listen to the `.mid` before continuing.**
Open it at https://midiplayer.ehubsoft.net — if it sounds right, move to Step 2.

---

### Step 2 — Generate Tab

```powershell
python main.py tab <file.mid> [options]
```

| Flag | Short | Default | Description |
|---|---|---|---|
| `--instrument` | `-i` | `ukulele` | `ukulele` or `guitar` |
| `--difficulty` | `-d` | `intermediate` | `beginner`, `intermediate`, `advanced` |
| `--out` | `-o` | stdout | Save tab to a text file instead of printing |
| `--debug-notes` | | off | Print every detected note after filtering (useful for diagnosing bad output) |

**Examples:**
```powershell
# Beginner ukulele
python main.py tab song.mid -i ukulele -d beginner

# Intermediate guitar, save to file
python main.py tab song.mid -i guitar -d intermediate --out tab.txt

# Advanced fingerstyle — melody + harmony on separate strings
python main.py tab song.mid -i ukulele -d advanced

# See what notes are being detected after filtering
python main.py tab song.mid --debug-notes | Select-Object -First 40
```

---

## Difficulty levels

| Level | Behaviour |
|---|---|
| `beginner` | Single melody line. Open position only (frets 0-4). Fast ornamental notes dropped — only the melodic skeleton. |
| `intermediate` | Single melody line. Full neck (frets 0-12). Every note at original rhythm. Standard ergonomic fingering. |
| `advanced` | Fingerstyle — two simultaneous voices. Melody on treble strings, harmony on bass strings. Dense arrangement requiring right-hand independence. |

## Engines (`extract` only)

| Engine | Notes |
|---|---|
| `piano` (default) | Best accuracy for piano. Requires PyTorch (~2GB, one-time install). Downloads ~165MB model on first run. |
| `pyin` | Monophonic pitch detection via librosa. No extra deps. Good for simple solo melodies. |
| `gemini` | Uses Gemini 2.0 Flash API. Requires `GEMINI_API_KEY` in `.env`. Free tier quota is very limited for audio. |
