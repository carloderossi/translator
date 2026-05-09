#!/usr/bin/env python3
"""
live_translate.py  —  Live Audio Transcription + Translation
=============================================================
Left panel  : streaming speech → text  (Nemotron 0.6B via Foundry Local)
Right panel : per-sentence translation  (Qwen 2.5 0.5B via LangChain)
Status bar  : startup progress  |  model aliases

Usage:
    python live_translate.py [LANGUAGE] [--synth]

    LANGUAGE  Target translation language (default: Italian)
    --synth   Use a synthetic 440 Hz sine wave instead of the microphone

Examples:
    python live_translate.py
    python live_translate.py German
    python live_translate.py French --synth
"""
from __future__ import annotations

import math
import queue
import struct
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont

# ─── CLI ─────────────────────────────────────────────────────────────────────
USE_SYNTH   = False # "--synth" in sys.argv
_pos        = [a for a in sys.argv[1:] if not a.startswith("--")]
TARGET_LANG = _pos[0] if _pos else "Portuguese"

# ─── Model IDs ───────────────────────────────────────────────────────────────
SPEECH_MODEL = "nemotron-speech-streaming-en-0.6b"
LLM_MODEL    = "qwen2.5-0.5b"

# ─── Audio ───────────────────────────────────────────────────────────────────
RATE  = 16_000
CHUNK = RATE // 10          # 100 ms per chunk = 1 600 PCM frames

# ─── Inter-thread queues ──────────────────────────────────────────────────────
q_transcript : queue.Queue[tuple[bool, str]]  = queue.Queue()  # (is_final, text)
q_to_trans   : queue.Queue[tuple[int, str]]   = queue.Queue()  # (idx, original)
q_translation: queue.Queue[tuple[int, str]]   = queue.Queue()  # (idx, translated)
q_status     : queue.Queue[str]               = queue.Queue()  # status bar text

stop_event = threading.Event()

# ─── Colour palette (Catppuccin-Mocha inspired) ───────────────────────────────
C = {
    "bg":        "#1e1e2e",   # base background
    "bg_panel":  "#181825",   # slightly darker panel background
    "bg_header": "#1e1e2e",
    "fg":        "#cdd6f4",   # default text
    "fg_dim":    "#585b70",   # muted labels / status
    "partial":   "#89b4fa",   # blue  – live partial transcription
    "final_fg":  "#cdd6f4",   # white – committed transcription line
    "pending":   "#45475a",   # grey  – pending translation slot
    "trans":     "#a6e3a1",   # green – completed translation
    "accent_l":  "#89b4fa",   # left panel accent  (blue)
    "accent_r":  "#a6e3a1",   # right panel accent (green)
    "status_bg": "#11111b",   # status bar bg
    "border":    "#313244",   # subtle borders
    "sep":       "#45475a",   # divider line
    "ready":     "#a6e3a1",   # green for "ready" status
    "warn":      "#f38ba8",   # red for errors
}


# ══════════════════════════════════════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Live Transcription + Translation")
        self.configure(bg=C["bg"])
        self.geometry("1200x740")
        self.minsize(860, 520)
        self.protocol("WM_DELETE_WINDOW", self._quit)

        # Pick the best available monospace font
        self._mono = self._best_font(
            ("JetBrains Mono", 11),
            ("Cascadia Code",  11),
            ("Consolas",       11),
            ("Menlo",          11),
            ("Courier New",    11),
        )
        self._mono_it = (*self._mono[:2], "italic")

        # State
        self._pending_idx: int = 0   # increments for each final transcription

        self._build_ui()
        self.bind("<Control-l>", self._clear_panels)
        self.bind("<Control-L>", self._clear_panels)
        self.after(80, self._poll)   # GUI polling loop

    # ── UI construction ────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        bg = C["bg"]

        # ── Header bar ─────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=bg)
        hdr.pack(fill=tk.X, padx=18, pady=(12, 8))

        tk.Label(
            hdr,
            text="🎙  Live Transcription  +  Translation",
            bg=bg, fg=C["fg"],
            font=("Segoe UI", 14, "bold"),
        ).pack(side=tk.LEFT)

        tk.Label(
            hdr,
            text=f"→  {TARGET_LANG}",
            bg=bg, fg=C["fg_dim"],
            font=("Segoe UI", 13),
        ).pack(side=tk.LEFT, padx=(10, 0))

        # Keyboard hint
        tk.Label(
            hdr,
            text="Ctrl+L  clear",
            bg=bg, fg=C["fg_dim"],
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        # ── Column layout ─────────────────────────────────────────────────────
        cols = tk.Frame(self, bg=bg)
        cols.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 4))
        cols.columnconfigure(0, weight=1)
        cols.columnconfigure(1, weight=0)   # divider
        cols.columnconfigure(2, weight=1)
        cols.rowconfigure(1, weight=1)

        # Panel headers
        self._panel_header(
            cols, row=0, col=0,
            label=f"Transcription  (EN)",
            accent=C["accent_l"],
        )
        self._panel_header(
            cols, row=0, col=2,
            label=f"Translation  ({TARGET_LANG})",
            accent=C["accent_r"],
        )

        # Vertical divider
        tk.Frame(cols, bg=C["border"], width=1).grid(
            row=0, column=1, rowspan=2, sticky="ns", padx=5,
        )

        # Text panels
        self.txt_l = self._make_text_panel(cols, row=1, col=0, side="left")
        self.txt_l.tag_configure("partial",
                                  foreground=C["partial"],
                                  font=self._mono_it)
        self.txt_l.tag_configure("final",
                                  foreground=C["final_fg"],
                                  font=self._mono)

        self.txt_r = self._make_text_panel(cols, row=1, col=2, side="right")
        self.txt_r.tag_configure("translation",
                                  foreground=C["trans"],
                                  font=self._mono)

        # ── Status bar ─────────────────────────────────────────────────────────
        sbar_wrap = tk.Frame(self, bg=C["status_bg"])
        sbar_wrap.pack(fill=tk.X, side=tk.BOTTOM)

        # Top border of status bar
        tk.Frame(sbar_wrap, bg=C["sep"], height=1).pack(fill=tk.X)

        sbar = tk.Frame(sbar_wrap, bg=C["status_bg"], pady=5)
        sbar.pack(fill=tk.X)

        # Left: dynamic status message
        self.lbl_status = tk.Label(
            sbar,
            text="⏳  Initializing…",
            bg=C["status_bg"], fg=C["fg_dim"],
            font=("Segoe UI", 9),
            anchor=tk.W, padx=14,
        )
        self.lbl_status.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Right: permanent model names
        tk.Label(
            sbar,
            text=f"🎙 {SPEECH_MODEL}    🌐 {LLM_MODEL}",
            bg=C["status_bg"], fg=C["fg_dim"],
            font=("Segoe UI", 9),
            anchor=tk.E, padx=14,
        ).pack(side=tk.RIGHT)

    def _panel_header(self, parent, *, row: int, col: int,
                      label: str, accent: str) -> None:
        """Render a coloured accent bar + label above a panel."""
        pl = 0 if col == 0 else 5
        pr = 5 if col == 0 else 0
        frame = tk.Frame(parent, bg=C["bg_header"])
        frame.grid(row=row, column=col, sticky="ew",
                   padx=(pl, pr), pady=(2, 6))
        # Coloured left-edge bar
        tk.Frame(frame, bg=accent, width=3, height=20).pack(
            side=tk.LEFT, padx=(0, 7))
        tk.Label(
            frame, text=label,
            bg=C["bg_header"], fg=accent,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)

    def _make_text_panel(self, parent, *, row: int, col: int,
                          side: str) -> tk.Text:
        pl = 0 if side == "left" else 5
        pr = 5 if side == "left" else 0
        txt = tk.Text(
            parent,
            bg=C["bg_panel"], fg=C["fg"],
            insertbackground=C["fg"],
            relief=tk.FLAT, bd=0,
            highlightthickness=1,
            highlightbackground=C["border"],
            highlightcolor=C["border"],
            wrap=tk.WORD,
            padx=14, pady=10,
            spacing1=2, spacing3=5,
        )
        txt.grid(row=row, column=col, sticky="nsew",
                 padx=(pl, pr), pady=(0, 6))
        txt.config(state=tk.DISABLED)
        return txt

    # ── Polling loop ──────────────────────────────────────────────────────────
    def _poll(self) -> None:
        """Drain queues and update the GUI every 80 ms."""
        # Status bar
        while not q_status.empty():
            msg = q_status.get_nowait()
            colour = (C["ready"] if msg.startswith("✅") else
                      C["warn"]  if msg.startswith("❌") else
                      C["fg_dim"])
            self.lbl_status.config(text=msg, fg=colour)

        # Transcription panel
        while not q_transcript.empty():
            is_final, text = q_transcript.get_nowait()
            self._on_transcript(is_final, text)

        # Translation panel
        while not q_translation.empty():
            idx, text = q_translation.get_nowait()
            self._on_translation(idx, text)

        self.after(80, self._poll)

    # ── Transcription updates ─────────────────────────────────────────────────
    def _on_transcript(self, is_final: bool, text: str) -> None:
        """
        Insert or replace transcription text.

        Partials appear in blue italic on the last line and are replaced in-place.
        Finals are committed in white, then a pending "…" slot is added to the
        right panel and the segment is queued for translation.

        The key is inserting at "end-1c" (before the implicit trailing newline),
        which keeps everything on the correct line without doubling newlines.
        """
        t = self.txt_l
        t.config(state=tk.NORMAL)

        # Remove any existing partial text (there is at most one at a time)
        ranges = t.tag_ranges("partial")
        if ranges:
            t.delete(ranges[0], ranges[1])

        if is_final:
            # Commit the sentence to the panel
            t.insert("end-1c", text + "\n", "final")
            # Queue non-empty sentences for translation
            if text.strip():
                idx = self._pending_idx
                self._pending_idx += 1
                self._add_pending_slot(idx)
                q_to_trans.put((idx, text))
        else:
            # Show live partial (no newline so it occupies the current last line)
            if text:
                t.insert("end-1c", text, "partial")

        t.see(tk.END)
        t.config(state=tk.DISABLED)

    # ── Translation updates ───────────────────────────────────────────────────
    def _add_pending_slot(self, idx: int) -> None:
        """
        Add a grey "…" placeholder to the right panel.
        Each slot carries a unique tag so it can be located and replaced
        when its translation arrives, even if later slots arrive out of order.
        """
        t = self.txt_r
        t.config(state=tk.NORMAL)
        tag = f"p{idx}"
        t.tag_configure(tag, foreground=C["pending"], font=self._mono_it)
        t.insert("end-1c", "…\n", tag)
        t.see(tk.END)
        t.config(state=tk.DISABLED)

    def _on_translation(self, idx: int, text: str) -> None:
        """
        Replace the pending "…" slot with the translated text.

        After t.delete(start, end), the string index `start` (e.g. "3.0")
        still points to the correct position because tkinter evaluates
        absolute indices at call-time against the current content.
        """
        t = self.txt_r
        t.config(state=tk.NORMAL)
        tag = f"p{idx}"
        ranges = t.tag_ranges(tag)
        if ranges:
            # Delete the "…\n" placeholder (including its newline)
            t.delete(ranges[0], ranges[1])
            # Insert translated text at the same position
            t.insert(ranges[0], text + "\n", "translation")
        else:
            # Slot not found (edge case) – just append
            t.insert("end-1c", text + "\n", "translation")
        t.see(tk.END)
        t.config(state=tk.DISABLED)

    # ── Utilities ─────────────────────────────────────────────────────────────
    def _clear_panels(self, _=None) -> None:
        """Ctrl+L: wipe both panels and reset the pending counter."""
        for txt in (self.txt_l, self.txt_r):
            txt.config(state=tk.NORMAL)
            txt.delete("1.0", tk.END)
            txt.config(state=tk.DISABLED)
        self._pending_idx = 0

    def _quit(self) -> None:
        stop_event.set()
        self.destroy()

    @staticmethod
    def _best_font(*candidates: tuple) -> tuple:
        """Return the first candidate whose family is installed."""
        available = set(tkfont.families())
        for c in candidates:
            if c[0] in available:
                return c
        return candidates[-1]   # always fall back to Courier New


# ══════════════════════════════════════════════════════════════════════════════
#  Backend (runs entirely in daemon threads)
# ══════════════════════════════════════════════════════════════════════════════
def backend() -> None:
    """
    Initialise both models, then launch:
      - Transcription reader thread  (session → q_transcript)
      - Audio feeder thread          (mic / synth → session)
      - Translation worker thread    (q_to_trans → q_translation)

    Status updates are sent to q_status for the GUI polling loop.
    """
    try:
        from foundry_local_sdk import Configuration, FoundryLocalManager
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
    except ImportError as exc:
        q_status.put(f"❌  Missing dependency: {exc}")
        return

    # ── Foundry Local SDK ──────────────────────────────────────────────────────
    q_status.put("⏳  Starting Foundry Local SDK…")
    cfg = Configuration(app_name="live_translate")
    FoundryLocalManager.initialize(cfg)
    mgr = FoundryLocalManager.instance

    # Execution provider download progress
    _cur_ep: list[str] = [""]
    def _ep_progress(name: str, pct: float) -> None:
        if name != _cur_ep[0]:
            _cur_ep[0] = name
        q_status.put(f"⏬  {name}  {pct:.0f}%")

    mgr.download_and_register_eps(progress_callback=_ep_progress)

    # ── Model helper ───────────────────────────────────────────────────────────
    def _load(model_id: str, label: str):
        model = mgr.catalog.get_model(model_id)
        if model is None:
            q_status.put(f"❌  Model not found in catalog: {model_id}")
            raise RuntimeError(f"Model not found: {model_id}")
        q_status.put(f"⏬  Downloading {label}…")
        model.download(lambda p: q_status.put(f"⏬  {label}  {p:.0f}%"))
        q_status.put(f"⏳  Loading {label}…")
        model.load()
        q_status.put(f"✔   {label} ready")
        return model

    speech_model = _load(SPEECH_MODEL, "Speech model")
    llm_model    = _load(LLM_MODEL,    "LLM")

    # ── LangChain translation chain ────────────────────────────────────────────
    q_status.put("⏳  Starting web service…")
    mgr.start_web_service()
    base_url = f"{mgr.urls[0]}/v1"

    llm = ChatOpenAI(
        base_url=base_url,
        api_key="none",         # local, no key needed
        model=llm_model.id,
    )
    translation_chain = (
        ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a real-time interpreter. "
                "Translate the following English speech segment to {language}. "
                "Output only the translation — no explanations, no quotes.",
            ),
            ("user", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

    q_status.put("✅  Ready — speak into your microphone  (Ctrl+L to clear)")

    # ── Transcription session ─────────────────────────────────────────────────
    audio_client = speech_model.get_audio_client()
    session      = audio_client.create_live_transcription_session()
    session.settings.sample_rate = RATE
    session.settings.channels    = 1
    session.settings.language    = "en"
    session.start()

    # ── Thread: stream transcription results → q_transcript ───────────────────
    def _reader() -> None:
        for result in session.get_stream():
            if stop_event.is_set():
                break
            text = result.content[0].text if result.content else ""
            if text or result.is_final:
                q_transcript.put((result.is_final, text))

    threading.Thread(target=_reader, daemon=True, name="transcript-reader").start()

    # ── Thread: audio feed ─────────────────────────────────────────────────────
    threading.Thread(
        target=_audio_feeder, args=(session,),
        daemon=True, name="audio-feeder",
    ).start()

    # ── Thread: translation worker ─────────────────────────────────────────────
    def _translator() -> None:
        while not stop_event.is_set():
            try:
                idx, text = q_to_trans.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                result = translation_chain.invoke({
                    "language": TARGET_LANG,
                    "text":     text,
                })
                q_translation.put((idx, result.strip()))
            except Exception as exc:
                q_translation.put((idx, f"[translation error: {exc}]"))

    threading.Thread(target=_translator, daemon=True, name="translator").start()

    # ── Wait for shutdown, then clean up ──────────────────────────────────────
    stop_event.wait()
    try:
        session.stop()
        speech_model.unload()
        llm_model.unload()
        mgr.stop_web_service()
    except Exception:
        pass   # best-effort on shutdown


def _audio_feeder(session) -> None:
    """
    Feed PCM audio to the transcription session.
    Tries the system microphone first; falls back to a synthetic 440 Hz
    sine wave if PyAudio is unavailable or --synth was passed.
    """
    if not USE_SYNTH:
        try:
            import pyaudio
            pa  = pyaudio.PyAudio()
            stm = pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK,
            )
            while not stop_event.is_set():
                try:
                    pcm = stm.read(CHUNK, exception_on_overflow=False)
                    if pcm:
                        session.append(pcm)
                except Exception as exc:
                    q_status.put(f"⚠️  Mic read error: {exc}")
                    break
            stm.stop_stream()
            stm.close()
            pa.terminate()
            return
        except Exception as exc:
            q_status.put(f"⚠️  Mic unavailable ({exc}), switching to synthetic tone")

    # Synthetic fallback: repeating 440 Hz sine, pushed in 100 ms chunks
    q_status.put("🔊  Synthetic audio active (440 Hz sine wave)")
    n_samples   = RATE * 2                 # 2 seconds per loop
    buf         = bytearray(n_samples * 2)
    for i in range(n_samples):
        s = int(32767 * 0.5 * math.sin(2 * math.pi * 440 * i / RATE))
        struct.pack_into("<h", buf, i * 2, s)
    chunk_bytes = CHUNK * 2
    while not stop_event.is_set():
        for offset in range(0, len(buf), chunk_bytes):
            if stop_event.is_set():
                break
            session.append(bytes(buf[offset: offset + chunk_bytes]))
            time.sleep(0.1)


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    # Backend runs in a daemon thread; the GUI owns the main thread (required by Tk)
    threading.Thread(target=backend, daemon=True, name="backend").start()
    app.mainloop()
    stop_event.set()   # signal all workers to exit if window was closed normally
