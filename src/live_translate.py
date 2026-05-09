#!/usr/bin/env python3
"""
live_translate.py  —  Live Audio Transcription + Translation
=============================================================
Left panel  : streaming speech → text  (Nemotron 0.6B via Foundry Local)
Right panel : per-sentence translation  (Qwen 2.5 0.5B via LangChain)
Status bar  : startup progress  |  model aliases

Usage:
    python live_translate.py [LANGUAGE]

    LANGUAGE  Target translation language (default: Portuguese)

Examples:
    python live_translate.py
    python live_translate.py German

── Two root bugs fixed in this version ─────────────────────────────────────────

  BUG 1  "overrides itself" / text not appending
  ───────────────────────────────────────────────
  The original code used  t.insert("end-1c", ...)  for every insertion.
  "end-1c" resolves to the position of the LAST CHARACTER on the last content
  line (e.g. after 'o' in "Hello") — it does NOT mean "start of a new line".
  So every new final was glued onto the previous one instead of going below it.

  Fix: use  t.insert(tk.END, ...)  for every true append.  For in-place partial
  replacement, track the 1-based line number in  self._partial_line  and address
  it directly as  f"{n}.0" / f"{n}.end".

  BUG 2  Right panel always empty / no translation
  ─────────────────────────────────────────────────
  The original code tagged the trailing "\\n" together with the content:
      t.insert("end-1c", "…\\n", tag)         # tag covers "…" AND "\\n"
      t.insert("end-1c", text + "\\n", "partial")
  On the next iteration  tag_ranges("partial")  found the stale tagged "\\n"
  still in the widget and deleted it, eating real content — so the branch that
  calls  q_to_trans.put(...)  was never reached.

  Fix: always insert content and "\\n" in two separate calls so the tag covers
  only the visible text, never the newline separator:
      t.insert(tk.END, text, "partial")   # tag on content only
      t.insert(tk.END, "\\n")             # untagged separator
  tag_ranges("partial") then reliably returns exactly one small range.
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

# ─── Defaults ────────────────────────────────────────────────────────────────
USE_SYNTH   = False
_pos        = [a for a in sys.argv[1:] if not a.startswith("--")]
TARGET_LANG = _pos[0] if _pos else "Portuguese"

# ─── Model IDs ───────────────────────────────────────────────────────────────
SPEECH_MODEL = "nemotron-speech-streaming-en-0.6b"
LLM_MODEL    = "qwen2.5-0.5b"

# ─── Audio ───────────────────────────────────────────────────────────────────
RATE  = 16_000
CHUNK = RATE // 10          # 100 ms = 1 600 PCM frames

# ─── Inter-thread queues ──────────────────────────────────────────────────────
q_transcript : queue.Queue[tuple[bool, str]]  = queue.Queue()   # (is_final, text)
q_to_trans   : queue.Queue[tuple[int, str]]   = queue.Queue()   # (idx, original)
q_translation: queue.Queue[tuple[int, str]]   = queue.Queue()   # (idx, translated)
q_status     : queue.Queue[str]               = queue.Queue()   # status bar text

stop_event = threading.Event()

# ─── Colour palette (Catppuccin-Mocha) ────────────────────────────────────────
C = {
    "bg":        "#1e1e2e",
    "bg_panel":  "#181825",
    "fg":        "#cdd6f4",
    "fg_dim":    "#585b70",
    "partial":   "#89b4fa",   # blue  – live partial
    "final_fg":  "#cdd6f4",   # white – committed line
    "pending":   "#45475a",   # grey  – awaiting translation
    "trans":     "#a6e3a1",   # green – completed translation
    "accent_l":  "#89b4fa",
    "accent_r":  "#a6e3a1",
    "status_bg": "#11111b",
    "border":    "#313244",
    "sep":       "#45475a",
    "ready":     "#a6e3a1",
    "warn":      "#f38ba8",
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

        self._mono = self._best_font(
            ("JetBrains Mono", 11), ("Cascadia Code", 11),
            ("Consolas", 11),       ("Menlo",         11),
            ("Courier New",  11),
        )
        self._mono_it = (*self._mono[:2], "italic")

        # ── State for partial-line tracking ───────────────────────────────────
        # Holds the 1-based tkinter line number where the current live partial
        # lives.  None means no partial is in-flight.
        self._partial_line: int | None = None

        # Monotonically-increasing index used to tag each pending translation
        # slot so out-of-order arrivals land in the right row.
        self._pending_idx: int = 0

        self._build_ui()
        self.bind("<Control-l>", self._clear_panels)
        self.bind("<Control-L>", self._clear_panels)
        self.after(80, self._poll)

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        bg = C["bg"]

        hdr = tk.Frame(self, bg=bg)
        hdr.pack(fill=tk.X, padx=18, pady=(12, 8))
        tk.Label(hdr,
                 text="🎙  Live Transcription  +  Translation",
                 bg=bg, fg=C["fg"],
                 font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT)
        tk.Label(hdr,
                 text=f"→  {TARGET_LANG}",
                 bg=bg, fg=C["fg_dim"],
                 font=("Segoe UI", 13)).pack(side=tk.LEFT, padx=(10, 0))
        tk.Label(hdr,
                 text="Ctrl+L  clear",
                 bg=bg, fg=C["fg_dim"],
                 font=("Segoe UI", 9)).pack(side=tk.RIGHT)

        cols = tk.Frame(self, bg=bg)
        cols.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 4))
        cols.columnconfigure(0, weight=1)
        cols.columnconfigure(1, weight=0)
        cols.columnconfigure(2, weight=1)
        cols.rowconfigure(1, weight=1)

        self._panel_header(cols, row=0, col=0,
                           label="Transcription  (EN)",
                           accent=C["accent_l"])
        self._panel_header(cols, row=0, col=2,
                           label=f"Translation  ({TARGET_LANG})",
                           accent=C["accent_r"])

        tk.Frame(cols, bg=C["border"], width=1).grid(
            row=0, column=1, rowspan=2, sticky="ns", padx=5)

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

        sbar_wrap = tk.Frame(self, bg=C["status_bg"])
        sbar_wrap.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Frame(sbar_wrap, bg=C["sep"], height=1).pack(fill=tk.X)
        sbar = tk.Frame(sbar_wrap, bg=C["status_bg"], pady=5)
        sbar.pack(fill=tk.X)

        self.lbl_status = tk.Label(
            sbar, text="⏳  Initializing…",
            bg=C["status_bg"], fg=C["fg_dim"],
            font=("Segoe UI", 9), anchor=tk.W, padx=14)
        self.lbl_status.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(sbar,
                 text=f"🎙 {SPEECH_MODEL}    🌐 {LLM_MODEL}",
                 bg=C["status_bg"], fg=C["fg_dim"],
                 font=("Segoe UI", 9), anchor=tk.E, padx=14
                 ).pack(side=tk.RIGHT)

    def _panel_header(self, parent, *, row, col, label, accent) -> None:
        pl, pr = (0, 5) if col == 0 else (5, 0)
        f = tk.Frame(parent, bg=C["bg"])
        f.grid(row=row, column=col, sticky="ew", padx=(pl, pr), pady=(2, 6))
        tk.Frame(f, bg=accent, width=3, height=20).pack(side=tk.LEFT, padx=(0, 7))
        tk.Label(f, text=label, bg=C["bg"], fg=accent,
                 font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

    def _make_text_panel(self, parent, *, row, col, side) -> tk.Text:
        pl, pr = (0, 5) if side == "left" else (5, 0)
        txt = tk.Text(
            parent,
            bg=C["bg_panel"], fg=C["fg"],
            insertbackground=C["fg"],
            relief=tk.FLAT, bd=0,
            highlightthickness=1,
            highlightbackground=C["border"],
            highlightcolor=C["border"],
            wrap=tk.WORD, padx=14, pady=10,
            spacing1=2, spacing3=5,
        )
        txt.grid(row=row, column=col, sticky="nsew",
                 padx=(pl, pr), pady=(0, 6))
        txt.config(state=tk.DISABLED)
        return txt

    # ── Polling ───────────────────────────────────────────────────────────────
    def _poll(self) -> None:
        while not q_status.empty():
            msg = q_status.get_nowait()
            fg  = (C["ready"] if msg.startswith("✅") else
                   C["warn"]  if msg.startswith("❌") else
                   C["fg_dim"])
            self.lbl_status.config(text=msg, fg=fg)

        while not q_transcript.empty():
            is_final, text = q_transcript.get_nowait()
            self._on_transcript(is_final, text)

        while not q_translation.empty():
            idx, text = q_translation.get_nowait()
            self._on_translation(idx, text)

        self.after(80, self._poll)

    # ── Transcription ─────────────────────────────────────────────────────────
    def _on_transcript(self, is_final: bool, text: str) -> None:
        """
        Streaming-safe panel update.

        State machine around  self._partial_line  (int | None):

          None  →  no partial in-flight
                   • partial arrives  → append text+NL via tk.END, record line N
                   • final arrives    → append text+NL via tk.END, queue translation

          N     →  line N holds the live partial text
                   • partial arrives  → overwrite line N content in place
                   • final arrives    → overwrite line N content in place,
                                        clear self._partial_line, queue translation

        KEY: content and "\\n" are ALWAYS inserted as two separate calls so the
        "partial" tag never touches the newline character.  This guarantees
        tag_ranges("partial") returns at most one clean range.
        """
        t = self.txt_l
        t.config(state=tk.NORMAL)
        try:
            if self._partial_line is not None:
                n = self._partial_line
                # Overwrite line n content (f"{n}.end" stops before the untagged \\n)
                t.delete(f"{n}.0", f"{n}.end")

                if is_final:
                    if text:
                        t.insert(f"{n}.0", text, "final")
                    self._partial_line = None
                    if text.strip():
                        self._enqueue_translation(text)
                else:
                    if text:
                        t.insert(f"{n}.0", text, "partial")
                    # else: empty partial → leave line blank, keep tracking

            else:   # no partial in-flight
                if is_final:
                    if text.strip():
                        # ── FIX: tk.END appends a proper new line ──────────────
                        t.insert(tk.END, text,  "final")   # content
                        t.insert(tk.END, "\n")              # untagged separator
                        self._enqueue_translation(text)
                else:
                    if text:
                        # ── FIX: two separate inserts, tag on content only ─────
                        t.insert(tk.END, text, "partial")   # content tagged
                        t.insert(tk.END, "\n")              # separator NOT tagged
                        # Locate the new line via the tag range we just created
                        pr = t.tag_ranges("partial")
                        if pr:
                            self._partial_line = int(str(pr[0]).split(".")[0])
        except Exception as exc:
            q_status.put(f"⚠️  Transcript render error: {exc}")
        finally:
            t.see(tk.END)
            t.config(state=tk.DISABLED)

    def _enqueue_translation(self, text: str) -> None:
        """Add a pending slot to the right panel and push the sentence to the worker."""
        idx = self._pending_idx
        self._pending_idx += 1
        self._add_pending_slot(idx)
        q_to_trans.put((idx, text))

    # ── Translation ───────────────────────────────────────────────────────────
    def _add_pending_slot(self, idx: int) -> None:
        """
        Append a grey "…" placeholder to the right panel.

        KEY: "…" and "\\n" are separate inserts — the unique tag  f"p{idx}"
        covers only "…", never the newline.  This lets  tag_ranges(f"p{idx}")
        find a clean single-character range even when other slots are present.
        """
        t = self.txt_r
        t.config(state=tk.NORMAL)
        tag = f"p{idx}"
        t.tag_configure(tag, foreground=C["pending"], font=self._mono_it)
        t.insert(tk.END, "…", tag)   # ← tag on "…" only
        t.insert(tk.END, "\n")        # ← untagged separator
        t.see(tk.END)
        t.config(state=tk.DISABLED)

    def _on_translation(self, idx: int, text: str) -> None:
        """
        Replace the pending "…" with the translated sentence in place.

        Because the tag covers only "…" (not "\\n"), deleting up to f"{n}.end"
        removes just the placeholder character and leaves the newline on that
        line intact so subsequent lines don't shift unexpectedly.
        """
        t = self.txt_r
        t.config(state=tk.NORMAL)
        try:
            tag = f"p{idx}"
            pr  = t.tag_ranges(tag)
            if pr:
                n = int(str(pr[0]).split(".")[0])   # line holding "…"
                t.delete(f"{n}.0", f"{n}.end")       # remove "…", keep \\n
                t.insert(f"{n}.0", text, "translation")
            else:
                # Slot already gone (e.g. panel was cleared) — just append
                t.insert(tk.END, text, "translation")
                t.insert(tk.END, "\n")
        except Exception as exc:
            q_status.put(f"⚠️  Translation render error: {exc}")
        finally:
            t.see(tk.END)
            t.config(state=tk.DISABLED)

    # ── Utilities ─────────────────────────────────────────────────────────────
    def _clear_panels(self, _=None) -> None:
        for txt in (self.txt_l, self.txt_r):
            txt.config(state=tk.NORMAL)
            txt.delete("1.0", tk.END)
            txt.config(state=tk.DISABLED)
        self._partial_line = None
        self._pending_idx  = 0

    def _quit(self) -> None:
        stop_event.set()
        self.destroy()

    @staticmethod
    def _best_font(*candidates: tuple) -> tuple:
        available = set(tkfont.families())
        for c in candidates:
            if c[0] in available:
                return c
        return candidates[-1]


# ══════════════════════════════════════════════════════════════════════════════
#  Backend  (daemon threads — GUI owns the main thread)
# ══════════════════════════════════════════════════════════════════════════════
def backend() -> None:
    """Load both models, start transcription session, launch all worker threads."""
    try:
        from foundry_local_sdk import Configuration, FoundryLocalManager
        from langchain_openai import ChatOpenAI
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
    except ImportError as exc:
        q_status.put(f"❌  Missing dependency: {exc}")
        return

    # ── SDK init ──────────────────────────────────────────────────────────────
    q_status.put("⏳  Starting Foundry Local…")
    cfg = Configuration(app_name="live_translate")
    FoundryLocalManager.initialize(cfg)
    mgr = FoundryLocalManager.instance

    _cur_ep: list[str] = [""]
    def _ep_prog(name: str, pct: float) -> None:
        if name != _cur_ep[0]:
            _cur_ep[0] = name
        q_status.put(f"⏬  {name}  {pct:.0f}%")

    mgr.download_and_register_eps(progress_callback=_ep_prog)

    # ── Model loader helper ───────────────────────────────────────────────────
    def _load(model_id: str, label: str):
        m = mgr.catalog.get_model(model_id)
        if m is None:
            q_status.put(f"❌  Model not found: {model_id}")
            raise RuntimeError(f"Model not found: {model_id}")
        q_status.put(f"⏬  Downloading {label}…")
        m.download(lambda p: q_status.put(f"⏬  {label}  {p:.0f}%"))
        q_status.put(f"⏳  Loading {label}…")
        m.load()
        q_status.put(f"✔   {label} loaded")
        return m

    speech_model = _load(SPEECH_MODEL, "Speech model")
    llm_model    = _load(LLM_MODEL,    "LLM")

    # ── LangChain translation chain ───────────────────────────────────────────
    q_status.put("⏳  Starting web service…")
    mgr.start_web_service()
    base_url = f"{mgr.urls[0]}/v1"

    llm = ChatOpenAI(base_url=base_url, api_key="none", model=llm_model.id)
    translation_chain = (
        ChatPromptTemplate.from_messages([
            ("system",
             "You are a real-time interpreter. "
             "Translate the following English speech segment to {language}. "
             "Output only the translation — no explanations, no quotes."),
            ("user", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

    q_status.put("✅  Ready — speak into your microphone  (Ctrl+L to clear)")

    # ── Transcription session ─────────────────────────────────────────────────
    client  = speech_model.get_audio_client()
    session = client.create_live_transcription_session()
    session.settings.sample_rate = RATE
    session.settings.channels    = 1
    session.settings.language    = "en"
    session.start()

    # ── Worker: transcription results → q_transcript ─────────────────────────
    def _reader() -> None:
        for result in session.get_stream():
            if stop_event.is_set():
                break
            text = result.content[0].text if result.content else ""
            if text or result.is_final:
                q_transcript.put((result.is_final, text))

    threading.Thread(target=_reader, daemon=True, name="reader").start()

    # ── Worker: audio feed (mic) ──────────────────────────────────────────────
    threading.Thread(target=_audio_feeder, args=(session,),
                     daemon=True, name="audio").start()

    # ── Worker: translation ───────────────────────────────────────────────────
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
                q_status.put(f"⚠️  Translation failed: {exc}")
                q_translation.put((idx, f"[{exc}]"))

    threading.Thread(target=_translator, daemon=True, name="translator").start()

    # ── Wait for shutdown ─────────────────────────────────────────────────────
    stop_event.wait()
    try:
        session.stop()
        speech_model.unload()
        llm_model.unload()
        mgr.stop_web_service()
    except Exception:
        pass


def _audio_feeder(session) -> None:
    """Feed microphone PCM to the transcription session via PyAudio."""
    try:
        import pyaudio
        pa  = pyaudio.PyAudio()
        stm = pa.open(
            format=pyaudio.paInt16, channels=1,
            rate=RATE, input=True, frames_per_buffer=CHUNK,
        )
        q_status.put("🎙  Microphone active")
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
    except Exception as exc:
        q_status.put(f"❌  Microphone unavailable: {exc}")
        q_status.put("💡  Install PyAudio or check mic permissions")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    threading.Thread(target=backend, daemon=True, name="backend").start()
    app.mainloop()
    stop_event.set()