"""
TabMaker GUI — extract MIDI, generate tabs, play back with string synthesis.
Run: python gui.py
"""

import os
import re
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.pipeline import run_pipeline
from core.transcribe import transcribe
from core.audio import download_youtube
from core.playback import (
    Metronome, render_tab_audio, play_audio, stop_audio, is_playing,
    playback_time, HAS_SD,
)

TABMAKER_DIR = os.path.dirname(os.path.abspath(__file__))
MIDI_DIR = os.path.join(TABMAKER_DIR, "midi")

ENGINE_INFO = {
    "piano":  "Best accuracy for polyphonic audio (piano, complex mixes).\nRequires PyTorch (~2 GB one-time install).\nDownloads a ~165 MB model on first run.",
    "pyin":   "Monophonic pitch detection via librosa.\nNo extra dependencies. Fast and lightweight.\nBest for simple solo melodies or single-instrument recordings.",
    "gemini": "Uses Gemini 2.0 Flash API for transcription.\nRequires GEMINI_API_KEY in .env file.\nFree-tier quota is very limited for audio.",
}

DIFFICULTY_INFO = {
    "beginner":     "Single melody line. Open position only (frets 0-4).\nFast ornamental notes are dropped — only the melodic skeleton remains.\nIdeal for learning the song with minimal hand movement.",
    "intermediate": "Single melody line. Full neck access (frets 0-12).\nEvery note kept at the original rhythm and density.\nStandard ergonomic fingering via Viterbi.",
    "advanced":     "Fingerstyle — two simultaneous voices.\nMelody on treble strings, harmony on bass strings.\nRequires right-hand independence (thumb + fingers).\nDense arrangement closest to the original piano texture.",
}


class Tooltip:
    def __init__(self, widget, text: str):
        self._widget = widget
        self._text = text
        self._tip = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def _show(self, _event=None):
        x = self._widget.winfo_rootx() + self._widget.winfo_width() + 4
        y = self._widget.winfo_rooty()
        self._tip = tw = tk.Toplevel(self._widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(
            tw, text=self._text, justify="left",
            background="#ffffe0", relief="solid", borderwidth=1,
            font=("Segoe UI", 9), padx=6, pady=4,
        ).pack()

    def _hide(self, _event=None):
        if self._tip:
            self._tip.destroy()
            self._tip = None


def _sanitize_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    name = re.sub(r'\s+', '_', name.strip())
    return name[:80] or "untitled"


def _yt_video_id(url: str) -> str:
    m = re.search(r'(?:v=|youtu\.be/)([\w-]{11})', url)
    return m.group(1) if m else ""


class TabMakerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("TabMaker")
        self.root.minsize(960, 520)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)  # tab view gets all stretch

        self._last_tab = ""
        self._last_result = None
        self._metronome = Metronome()
        self._detected_tempo = 120.0
        self._playhead_after_id = None
        self._playhead_active = False
        self._tab_layout = None  # set after generation for playhead mapping

        # Top strip: all controls packed vertically in minimal space
        controls = ttk.Frame(self.root)
        controls.grid(row=0, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)

        self._build_extract_row(controls, 0)
        self._build_midi_row(controls, 1)
        self._build_options_row(controls, 2)

        self._build_tab_view()
        self._build_playback_bar()
        self._build_status_bar()

    # ── Single-row builders (all use pack side=left inside a LabelFrame) ──────

    def _build_extract_row(self, parent, row):
        frame = ttk.LabelFrame(parent, text="Extract MIDI")
        frame.grid(row=row, column=0, sticky="ew", padx=6, pady=(6, 0))

        inner = ttk.Frame(frame)
        inner.pack(fill="x", padx=4, pady=3)

        ttk.Label(inner, text="Source:").pack(side="left")
        self.source_var = tk.StringVar()
        src_entry = ttk.Entry(inner, textvariable=self.source_var)
        src_entry.pack(side="left", fill="x", expand=True, padx=(4, 2))
        ttk.Button(inner, text="Browse…", command=self._browse_audio, width=7).pack(side="left", padx=(0, 8))

        sep = ttk.Separator(inner, orient="vertical")
        sep.pack(side="left", fill="y", padx=4)

        ttk.Label(inner, text="Engine:").pack(side="left")
        self.engine_var = tk.StringVar(value="piano")
        ttk.Combobox(inner, textvariable=self.engine_var,
                      values=["piano", "pyin", "gemini"], state="readonly", width=6
                      ).pack(side="left", padx=(2, 2))
        engine_info = ttk.Label(inner, text="(?)", foreground="#0078d4", cursor="hand2")
        engine_info.pack(side="left", padx=(0, 8))
        self._engine_tooltip = Tooltip(engine_info, self._engine_tip())
        self.engine_var.trace_add("write", lambda *_: self._update_engine_tip())

        ttk.Label(inner, text="Start:").pack(side="left")
        self.start_var = tk.StringVar(value="0")
        ttk.Entry(inner, textvariable=self.start_var, width=5).pack(side="left", padx=(2, 4))
        ttk.Label(inner, text="End:").pack(side="left")
        self.end_var = tk.StringVar()
        ttk.Entry(inner, textvariable=self.end_var, width=5).pack(side="left", padx=(2, 8))

        self.extract_btn = ttk.Button(inner, text="Extract", command=self._extract, width=7)
        self.extract_btn.pack(side="left")

    def _build_midi_row(self, parent, row):
        frame = ttk.LabelFrame(parent, text="MIDI File")
        frame.grid(row=row, column=0, sticky="ew", padx=6, pady=0)

        inner = ttk.Frame(frame)
        inner.pack(fill="x", padx=4, pady=3)

        ttk.Label(inner, text="Path:").pack(side="left")
        self.midi_var = tk.StringVar()
        ttk.Entry(inner, textvariable=self.midi_var).pack(side="left", fill="x", expand=True, padx=(4, 2))
        ttk.Button(inner, text="Browse…", command=self._browse_midi, width=7).pack(side="left")

    def _build_options_row(self, parent, row):
        frame = ttk.LabelFrame(parent, text="Options")
        frame.grid(row=row, column=0, sticky="ew", padx=6, pady=(0, 2))

        inner = ttk.Frame(frame)
        inner.pack(fill="x", padx=4, pady=3)

        ttk.Label(inner, text="Instrument:").pack(side="left")
        self.instrument_var = tk.StringVar(value="ukulele")
        ttk.Combobox(inner, textvariable=self.instrument_var,
                      values=["ukulele", "guitar"], state="readonly", width=9
                      ).pack(side="left", padx=(2, 4))
        self.instrument_var.trace_add("write", lambda *_: self._on_instrument_change())

        self.high_g_var = tk.BooleanVar(value=True)
        self.high_g_check = ttk.Checkbutton(inner, text="High G", variable=self.high_g_var)
        self.high_g_check.pack(side="left", padx=(0, 8))
        Tooltip(self.high_g_check,
                "High G (re-entrant): G4 — bright, traditional ukulele sound.\n"
                "Unchecked = Low G: G3 — extends bass range by one octave.")

        sep1 = ttk.Separator(inner, orient="vertical")
        sep1.pack(side="left", fill="y", padx=4)

        ttk.Label(inner, text="Difficulty:").pack(side="left")
        self.difficulty_var = tk.StringVar(value="intermediate")
        ttk.Combobox(inner, textvariable=self.difficulty_var,
                      values=["beginner", "intermediate", "advanced"],
                      state="readonly", width=12
                      ).pack(side="left", padx=(2, 2))
        info_lbl = ttk.Label(inner, text="(?)", foreground="#0078d4", cursor="hand2")
        info_lbl.pack(side="left", padx=(0, 8))
        self._diff_tooltip = Tooltip(info_lbl, self._difficulty_tip())
        self.difficulty_var.trace_add("write", lambda *_: self._update_diff_tip())

        sep2 = ttk.Separator(inner, orient="vertical")
        sep2.pack(side="left", fill="y", padx=4)

        self.debug_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(inner, text="Debug", variable=self.debug_var).pack(side="left", padx=(0, 8))

        self.gen_btn = ttk.Button(inner, text="Generate Tab", command=self._generate)
        self.gen_btn.pack(side="left", padx=(0, 4))
        ttk.Button(inner, text="Save…", command=self._save, width=5).pack(side="left")

    # ── Tab view (gets all remaining vertical space) ──────────────────────────

    def _build_tab_view(self):
        frame = ttk.Frame(self.root)
        frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=2)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        self.tab_text = tk.Text(
            frame, wrap="none", font=("Courier New", 11), state="disabled",
            bg="#1e1e1e", fg="#d4d4d4", insertbackground="white",
            relief="flat", padx=8, pady=6,
        )
        self.tab_text.tag_configure("playhead", background="#3a5f3a", foreground="#ffffff")
        self.tab_text.grid(row=0, column=0, sticky="nsew")

        ttk.Scrollbar(frame, orient="vertical", command=self.tab_text.yview
                       ).grid(row=0, column=1, sticky="ns")
        ttk.Scrollbar(frame, orient="horizontal", command=self.tab_text.xview
                       ).grid(row=1, column=0, sticky="ew")
        self.tab_text.configure(
            yscrollcommand=lambda *a: None,  # replaced below
            xscrollcommand=lambda *a: None,
        )
        # wire scrollbars properly after grid
        vs = frame.grid_slaves(row=0, column=1)[0]
        hs = frame.grid_slaves(row=1, column=0)[0]
        self.tab_text.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)

    # ── Playback bar (thin strip under tab view) ─────────────────────────────

    def _build_playback_bar(self):
        bar = ttk.Frame(self.root)
        bar.grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 1))

        ttk.Label(bar, text="Tempo:").pack(side="left", padx=(2, 2))
        self.tempo_var = tk.StringVar(value="--")
        ttk.Spinbox(bar, textvariable=self.tempo_var, from_=20, to=300,
                     width=4, command=self._on_tempo_change
                     ).pack(side="left", padx=(0, 1))
        ttk.Label(bar, text="BPM").pack(side="left", padx=(0, 8))

        self.metro_btn = ttk.Button(bar, text="Metronome", command=self._toggle_metronome, width=12)
        self.metro_btn.pack(side="left", padx=(0, 8))

        self.play_btn = ttk.Button(bar, text="Play Tab", command=self._toggle_play, width=10)
        self.play_btn.pack(side="left", padx=(0, 4))

        ttk.Button(bar, text="Stop", command=self._stop_all, width=5).pack(side="left")

        if not HAS_SD:
            Tooltip(self.metro_btn, "Requires: pip install sounddevice")
            Tooltip(self.play_btn, "Requires: pip install sounddevice")

    def _build_status_bar(self):
        self.status_var = tk.StringVar(value="Ready — paste a YouTube URL or browse for audio, then Extract")
        ttk.Label(self.root, textvariable=self.status_var, anchor="w", relief="sunken"
                  ).grid(row=3, column=0, sticky="ew")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _engine_tip(self):
        return ENGINE_INFO.get(self.engine_var.get(), "")

    def _update_engine_tip(self):
        self._engine_tooltip._text = self._engine_tip()

    def _difficulty_tip(self):
        return DIFFICULTY_INFO.get(self.difficulty_var.get(), "")

    def _update_diff_tip(self):
        self._diff_tooltip._text = self._difficulty_tip()

    def _on_instrument_change(self):
        is_uke = self.instrument_var.get() == "ukulele"
        self.high_g_check.config(state="normal" if is_uke else "disabled")
        if not is_uke:
            self.high_g_var.set(True)

    def _on_tempo_change(self):
        try:
            tempo = float(self.tempo_var.get())
            self._detected_tempo = tempo
            if self._metronome.running:
                self._metronome.set_tempo(tempo)
        except ValueError:
            pass

    def _resolve_instrument_name(self):
        inst = self.instrument_var.get()
        if inst == "ukulele" and not self.high_g_var.get():
            return "ukulele_low_g"
        return inst

    def _set_tab_text(self, text: str):
        self.tab_text.config(state="normal")
        self.tab_text.delete("1.0", "end")
        self.tab_text.insert("1.0", text)
        self.tab_text.config(state="disabled")

    def _compute_tab_layout(self):
        """Precompute parameters needed to map playback time → text column."""
        r = self._last_result
        if r is None or not r.notes:
            self._tab_layout = None
            return
        inst = r.instrument
        n_strings = len(inst.string_names)
        tempo = r.tempo
        subdivisions = 4
        beats_per_measure = 4
        grids_per_measure = beats_per_measure * subdivisions   # 16
        measures_per_line = 4
        grids_per_line = grids_per_measure * measures_per_line  # 64
        beats_per_second = tempo / 60.0
        prefix_len = max(len(s) for s in inst.string_names) + 2  # "A |" → label + " |"

        # If debug mode prepended lines, count them so we offset text line numbers
        debug_offset = 0
        if self.debug_var.get():
            tab_text = self._last_tab
            marker = "─── Tab ───"
            idx = tab_text.find(marker)
            if idx >= 0:
                debug_offset = tab_text[:idx + len(marker)].count("\n") + 1

        self._tab_layout = {
            "n_strings": n_strings,
            "subdivisions": subdivisions,
            "beats_per_second": beats_per_second,
            "grids_per_measure": grids_per_measure,
            "grids_per_line": grids_per_line,
            "prefix_len": prefix_len,
            "debug_offset": debug_offset,
        }

    def _start_playhead(self):
        """Begin periodic playhead updates."""
        self._stop_playhead()
        self._playhead_active = True
        self._update_playhead()

    def _stop_playhead(self):
        """Cancel playhead timer and clear highlight."""
        self._playhead_active = False
        if self._playhead_after_id is not None:
            self.root.after_cancel(self._playhead_after_id)
            self._playhead_after_id = None
        self.tab_text.tag_remove("playhead", "1.0", "end")

    def _update_playhead(self):
        """Move the playhead highlight to match current playback position."""
        if not self._playhead_active or self._tab_layout is None:
            return

        t = playback_time()

        # Stream may not have started yet — keep polling
        if t < 0:
            if is_playing() or self._playhead_active:
                self._playhead_after_id = self.root.after(30, self._update_playhead)
            return

        lay = self._tab_layout
        grid_pos = int(round(t * lay["beats_per_second"] * lay["subdivisions"]))
        section = grid_pos // lay["grids_per_line"]
        pos_in_line = grid_pos % lay["grids_per_line"]

        # Character offset within the row content: each slot=2 chars, bar lines between measures
        bar_lines_before = pos_in_line // lay["grids_per_measure"]
        char_col = lay["prefix_len"] + pos_in_line * 2 + bar_lines_before

        n_str = lay["n_strings"]
        # Each section = n_strings lines of tab + 1 blank separator line
        section_start_line = lay["debug_offset"] + section * (n_str + 1) + 1  # tk lines are 1-indexed

        # Remove old highlight, apply new
        self.tab_text.tag_remove("playhead", "1.0", "end")
        for s in range(n_str):
            line_num = section_start_line + s
            idx_start = f"{line_num}.{char_col}"
            idx_end = f"{line_num}.{char_col + 2}"
            self.tab_text.tag_add("playhead", idx_start, idx_end)

        # Auto-scroll to keep playhead visible
        self.tab_text.see(f"{section_start_line}.{char_col}")

        self._playhead_after_id = self.root.after(50, self._update_playhead)

    # ── Browse ────────────────────────────────────────────────────────────────

    def _browse_audio(self):
        path = filedialog.askopenfilename(
            title="Select audio file", initialdir=TABMAKER_DIR,
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a"), ("All files", "*.*")],
        )
        if path:
            self.source_var.set(path)

    def _browse_midi(self):
        path = filedialog.askopenfilename(
            title="Select MIDI file",
            initialdir=MIDI_DIR if os.path.isdir(MIDI_DIR) else TABMAKER_DIR,
            filetypes=[("MIDI files", "*.mid *.midi"), ("All files", "*.*")],
        )
        if path:
            self.midi_var.set(path)

    # ── Extract MIDI ─────────────────────────────────────────────────────────

    def _extract(self):
        source = self.source_var.get().strip()
        if not source:
            messagebox.showwarning("No source", "Paste a YouTube URL or select an audio file.")
            return
        is_url = source.startswith("http") or "youtube.com" in source or "youtu.be" in source
        if not is_url and not os.path.exists(source):
            messagebox.showerror("Not found", f"File not found:\n{source}")
            return
        self.extract_btn.config(state="disabled")
        self.status_var.set("Extracting MIDI…")
        self._set_tab_text("Downloading and transcribing, please wait…")
        threading.Thread(target=self._run_extract, daemon=True).start()

    def _run_extract(self):
        source = self.source_var.get().strip()
        is_url = source.startswith("http") or "youtube.com" in source or "youtu.be" in source
        try:
            start = float(self.start_var.get() or 0)
            end_str = self.end_var.get().strip()
            end = float(end_str) if end_str else None
            os.makedirs(MIDI_DIR, exist_ok=True)

            if is_url:
                base = _yt_video_id(source) or "youtube"
            else:
                base = os.path.splitext(os.path.basename(source))[0]
            base = _sanitize_filename(base)
            midi_path = os.path.join(MIDI_DIR, f"{base}.mid")
            counter = 1
            while os.path.exists(midi_path):
                midi_path = os.path.join(MIDI_DIR, f"{base}_{counter}.mid")
                counter += 1

            tmp_wav = None
            if is_url:
                tmpdir = tempfile.mkdtemp(prefix="tabmaker_yt_")
                audio_path = download_youtube(source, tmpdir)
                tmp_wav = audio_path
            else:
                audio_path = source

            notes = transcribe(
                audio_path, engine=self.engine_var.get(),
                start=start, end=end, midi_out=midi_path, verbose=False,
            )

            if tmp_wav and os.path.exists(tmp_wav):
                os.unlink(tmp_wav)
                try:
                    os.rmdir(os.path.dirname(tmp_wav))
                except OSError:
                    pass

            n = len(notes)
            fname = os.path.basename(midi_path)
            self.root.after(0, lambda: self._on_extract_success(midi_path, n, fname))
        except Exception as exc:
            self.root.after(0, lambda: self._on_extract_error(str(exc)))

    def _on_extract_success(self, midi_path, note_count, fname):
        self.midi_var.set(midi_path)
        self._set_tab_text(
            f"MIDI extracted successfully!\n\n"
            f"  File:   {fname}\n"
            f"  Notes:  {note_count}\n"
            f"  Saved:  midi/{fname}\n\n"
            f"Listen to the MIDI to verify, then click Generate Tab."
        )
        self.status_var.set(f"Extracted {note_count} notes → midi/{fname}")
        self.extract_btn.config(state="normal")

    def _on_extract_error(self, msg):
        self._set_tab_text(f"Extraction Error:\n\n{msg}")
        self.status_var.set("Extraction error — see tab panel")
        self.extract_btn.config(state="normal")

    # ── Generate Tab ─────────────────────────────────────────────────────────

    def _generate(self):
        midi = self.midi_var.get().strip()
        if not midi:
            messagebox.showwarning("No file", "Select a MIDI file first.")
            return
        if not os.path.exists(midi):
            messagebox.showerror("Not found", f"File not found:\n{midi}")
            return
        self.gen_btn.config(state="disabled")
        self.status_var.set("Generating…")
        self._set_tab_text("Generating tab, please wait…")
        threading.Thread(target=self._run_pipeline, daemon=True).start()

    def _run_pipeline(self):
        midi = self.midi_var.get().strip()
        try:
            result = run_pipeline(
                source=midi,
                instrument_name=self._resolve_instrument_name(),
                difficulty=self.difficulty_var.get(),
                melody_only=True, verbose=False,
            )
            output = result.tab
            if self.debug_var.get():
                debug_parts = []
                if result.diagnostics:
                    debug_parts.append("─── Pipeline ───\n" + result.diagnostics)

                # Detect time gaps
                sorted_notes = sorted(result.notes, key=lambda n: n.start)
                gaps = []
                for i in range(1, len(sorted_notes)):
                    gap = sorted_notes[i].start - sorted_notes[i-1].end
                    if gap > 1.0:
                        gaps.append(f"  {sorted_notes[i-1].end:.1f}s - {sorted_notes[i].start:.1f}s  ({gap:.1f}s silent)")
                if gaps:
                    debug_parts.append("─── Gaps > 1s ───\n" + "\n".join(gaps))

                lines = [
                    f"  {n.start:7.2f}s  midi={n.midi:3d}  vel={n.velocity:3d}  dur={n.end - n.start:.3f}s"
                    for n in result.notes
                ]
                debug_parts.append(f"─── Notes ({len(result.notes)}) ───\n" + "\n".join(lines))
                output = "\n\n".join(debug_parts) + "\n\n─── Tab ───\n" + output
            self._last_tab = output
            self._last_result = result
            self.root.after(0, lambda: self._on_success(output, len(result.notes), result.tempo))
        except Exception as exc:
            self.root.after(0, lambda: self._on_error(str(exc)))

    def _on_success(self, tab, note_count, tempo):
        self._set_tab_text(tab)
        self._detected_tempo = tempo
        self.tempo_var.set(str(int(round(tempo))))
        self._compute_tab_layout()
        inst_label = self.instrument_var.get()
        if inst_label == "ukulele" and not self.high_g_var.get():
            inst_label = "ukulele (low G)"
        self.status_var.set(
            f"Done — {note_count} notes  |  {tempo:.0f} BPM  |  "
            f"{inst_label}  {self.difficulty_var.get()}"
        )
        self.gen_btn.config(state="normal")

    def _on_error(self, msg):
        self._set_tab_text(f"Error:\n\n{msg}")
        self.status_var.set("Error — see tab panel")
        self.gen_btn.config(state="normal")

    # ── Playback ─────────────────────────────────────────────────────────────

    def _toggle_metronome(self):
        if not HAS_SD:
            messagebox.showinfo("Missing package", "Install sounddevice:\n  pip install sounddevice")
            return
        if self._metronome.running:
            self._metronome.stop()
            self.metro_btn.config(text="Metronome")
            self.status_var.set("Metronome stopped")
        else:
            try:
                tempo = float(self.tempo_var.get())
            except ValueError:
                tempo = 120.0
            self._metronome.start(tempo)
            self.metro_btn.config(text="Metronome (ON)")
            self.status_var.set(f"Metronome: {tempo:.0f} BPM")

    def _toggle_play(self):
        if not HAS_SD:
            messagebox.showinfo("Missing package", "Install sounddevice:\n  pip install sounddevice")
            return
        if is_playing():
            stop_audio()
            self._stop_playhead()
            self.play_btn.config(text="Play Tab")
            self.status_var.set("Playback stopped")
            return
        if self._last_result is None:
            messagebox.showinfo("No tab", "Generate a tab first.")
            return
        self.play_btn.config(text="Rendering…", state="disabled")
        self.status_var.set("Rendering audio…")
        threading.Thread(target=self._render_and_play, daemon=True).start()

    def _render_and_play(self):
        r = self._last_result
        inst_name = self.instrument_var.get()
        try:
            audio = render_tab_audio(
                r.notes, r.positions, r.instrument, r.tempo,
                instrument_name=inst_name,
            )
            def on_done():
                self.root.after(0, self._stop_playhead)
                self.root.after(0, lambda: self.play_btn.config(text="Play Tab"))
                self.root.after(0, lambda: self.status_var.set("Playback finished"))
            play_audio(audio, on_done=on_done)
            self.root.after(0, lambda: self.play_btn.config(text="Playing…", state="normal"))
            self.root.after(0, lambda: self.status_var.set(
                f"Playing — {len(r.notes)} notes, {r.tempo:.0f} BPM"
            ))
            self.root.after(0, self._start_playhead)
        except Exception as exc:
            self.root.after(0, lambda: self.play_btn.config(text="Play Tab", state="normal"))
            self.root.after(0, lambda: self._on_error(str(exc)))

    def _stop_all(self):
        stop_audio()
        self._metronome.stop()
        self._stop_playhead()
        self.play_btn.config(text="Play Tab")
        self.metro_btn.config(text="Metronome")
        self.status_var.set("Stopped")

    # ── Save ─────────────────────────────────────────────────────────────────

    def _save(self):
        if not self._last_tab:
            messagebox.showinfo("Nothing to save", "Generate a tab first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save tab", initialdir=TABMAKER_DIR,
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._last_tab)
            self.status_var.set(f"Saved to {os.path.basename(path)}")


def main():
    root = tk.Tk()
    style = ttk.Style()
    for theme in ("vista", "clam", "alt"):
        if theme in style.theme_names():
            style.theme_use(theme)
            break
    TabMakerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
