"""
TabMaker — two-step workflow:

  Step 1: extract MIDI from audio/YouTube, listen to verify it sounds right
    python main.py extract "https://youtube.com/watch?v=..." --out song.mid
    python main.py extract song.wav --start 5 --end 120 --out song.mid

  Step 2: generate tab from the verified MIDI
    python main.py tab song.mid -i ukulele -d beginner
    python main.py tab song.mid -i guitar -d intermediate --out tab.txt
"""

import argparse
import sys
import os

import librosa
from core.pipeline import run_pipeline
from core.transcribe import transcribe, transcribe_midi, midi_tempo
from core.audio import download_youtube


def cmd_extract(args):
    """Download audio and transcribe to MIDI. No tab generation."""
    source = args.source
    out = args.out

    is_url = source.startswith("http") or "youtube.com" in source or "youtu.be" in source

    import tempfile
    tmp_wav = None

    if is_url:
        print("Downloading audio from YouTube...")
        tmpdir = tempfile.mkdtemp(prefix="tabmaker_yt_")
        audio_path = download_youtube(source, tmpdir)
        tmp_wav = audio_path
        print(f"  Downloaded: {os.path.basename(audio_path)}")
    elif source.lower().endswith(".mid"):
        print("Source is already a MIDI file — nothing to extract.")
        return
    else:
        audio_path = source
        if not os.path.exists(audio_path):
            print(f"Error: file not found: {audio_path}", file=sys.stderr)
            sys.exit(1)

    print(f"Transcribing with {args.engine}...")
    notes = transcribe(
        audio_path,
        engine=args.engine,
        start=args.start,
        end=args.end,
        midi_out=out,
        verbose=True,
    )

    if tmp_wav and os.path.exists(tmp_wav):
        os.unlink(tmp_wav)
        try:
            os.rmdir(os.path.dirname(tmp_wav))
        except OSError:
            pass

    print(f"\nDone. {len(notes)} notes transcribed.")
    print(f"MIDI saved to: {out}")
    print(f"\nListen to {out} and make sure it sounds right.")
    print(f"Then run:  python main.py tab {out} -i ukulele -d beginner")


def cmd_tab(args):
    """Generate a tab from a verified MIDI file."""
    if not os.path.exists(args.midi):
        print(f"Error: file not found: {args.midi}", file=sys.stderr)
        sys.exit(1)

    print(f"Generating tab from {args.midi}...")

    result = run_pipeline(
        source=args.midi,
        instrument_name=args.instrument,
        difficulty=args.difficulty,
        melody_only=True,
        verbose=True,
    )

    if args.debug_notes:
        print(f"\n{'-'*50}")
        print(f"  DETECTED NOTES ({len(result.notes)} total, after filtering)")
        print(f"{'-'*50}")
        for n in result.notes:
            name = librosa.midi_to_note(n.midi)
            print(f"  {name:4s} (midi {n.midi:3d})  start={n.start:6.3f}s  dur={n.end - n.start:.3f}s")
        print()

    header = "\n".join([
        "=" * 60,
        "  TabMaker",
        f"  Source    : {result.source}",
        f"  Instrument: {result.instrument.name}",
        f"  Difficulty: {result.difficulty}",
        f"  Tempo     : {result.tempo:.1f} BPM",
        f"  Notes     : {len(result.notes)}",
        "=" * 60,
        "",
    ])

    output = header + result.tab + "\n"

    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
        print(f"\nTab saved to: {args.out}")
    else:
        print(output)


def main():
    parser = argparse.ArgumentParser(
        description="TabMaker — transcribe audio to guitar/ukulele tabs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command")
    sub.required = True

    # ── extract ──────────────────────────────────────────────────
    ext = sub.add_parser("extract", help="Download audio and transcribe to MIDI")
    ext.add_argument("source", help="Audio file or YouTube URL")
    ext.add_argument("--out", "-o", required=True, metavar="FILE.mid",
                     help="Where to save the MIDI file")
    ext.add_argument("--engine", choices=["piano", "pyin", "gemini"], default="piano",
                     help="Transcription engine (default: piano)")
    ext.add_argument("--start", "-s", type=float, default=0.0, metavar="SECONDS",
                     help="Skip this many seconds of intro")
    ext.add_argument("--end", "-e", type=float, default=None, metavar="SECONDS",
                     help="Stop at this timestamp (cuts outro)")

    # ── tab ──────────────────────────────────────────────────────
    tab = sub.add_parser("tab", help="Generate a tab from a MIDI file")
    tab.add_argument("midi", help="Path to .mid file")
    tab.add_argument("--instrument", "-i", choices=["guitar", "ukulele"], default="ukulele")
    tab.add_argument("--difficulty", "-d",
                     choices=["beginner", "intermediate", "advanced"], default="intermediate")
    tab.add_argument("--out", "-o", default=None, metavar="FILE.txt",
                     help="Save tab to file instead of printing")
    tab.add_argument("--debug-notes", action="store_true",
                     help="Print every note after filtering")

    args = parser.parse_args()

    try:
        if args.command == "extract":
            cmd_extract(args)
        elif args.command == "tab":
            cmd_tab(args)
    except (FileNotFoundError, ValueError, ImportError, EnvironmentError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
