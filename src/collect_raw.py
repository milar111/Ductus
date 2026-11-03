"""collect_raw.py -- record handwriting with NOTHING done to the strokes.

Why this exists
---------------
`collect_data.py` modifies what you write, in four places, all of them
well-intentioned and all of them now suspect after the corpus review showed
sample quality is the dominant lever on legibility (TRAINING_LOG, "Human
accept/decline pass": 176 hand-picked samples beat 176 random ones 31% to 0%,
p = 0.0004):

  1. JUMP GUARD. A pen step over 3 x-heights was silently converted into a pen
     LIFT -- one stroke became two, with no ink between them. Meant to catch a
     tablet driver losing proximity. It cannot distinguish that from a fast
     genuine stroke, and every false positive fabricates a stroke break in the
     middle of a letter.
  2. SHORT-STROKE DELETION. Any stroke of fewer than 2 points was discarded
     outright. A period or an i-dot tapped quickly IS one point. Note that `i`
     is deleted by the judge 15.9% of the time in the retrained model and `.`
     errors at 22.2% -- consistent with dots simply not being in the data.
  3. GUIDES at a fixed x-height. Writing to a ruled line at a size the app
     chose is not how the hand actually moves.

     REVISED 2026-09-12: guides are back ON by default, at HIS OWN measured
     x-height rather than a constant. They only ever drew lines on the canvas
     -- unlike (1), (2) and (4) they never touched a recorded point -- so the
     objection was the imposed SIZE, and `_measure_hand()` removes it: the
     spacing is the median of his own last 80 samples (42 px; the old constant
     was 86, i.e. 2.1x too big). `--no-guides` restores the bare canvas.
  4. `clean_dropouts.py` afterwards dropped the FIRST SAMPLE of every stroke,
     2.94% of all points, to remove a measured digitiser latency artefact.

This records every pen event exactly as it arrives and saves it. No jump
guard, no minimum stroke length, no guides, no fixed size, no post-processing.
If the tablet drops out, that lands in the file as a straight slash -- press
Ctrl+Z and write the sentence again. The app tells you when it thinks it saw
one, but it does not act on it.

WHAT IS KEPT, because none of it touches a stroke: atomic writes, a rolling
backup, per-stroke crash recovery, the duplicate guard, undo, and the
prompt/progress flow from `collect_data.py`.

WHAT IS ADDED: saving with a label that differs from the prompt now needs an
explicit confirmation. The last corpus shipped 16 samples whose label did not
match what was written -- four of them a dropped `u` after `q` -- and they
survived a full human review because a cleanly written wrong word looks fine.

Output: `handwriting_raw.json`, one record per sample, the project's standard
format:

    {"text": "<the string>", "points": [[x, y, dt, eos], ...]}

    x, y : raw canvas pixel coordinates, unmodified
    dt   : seconds since the previous point (recorded, not used by the model)
    eos  : 1 on the LAST point of a pen-down stroke, else 0. A one-point
           stroke is a single point with eos=1, and is KEPT.

The filename is deliberately NOT `handwriting_dataset.json`: the previous
corpus is frozen in `archive/corpus_2026-09-05/` and nothing here can reach it.

    python3 collect_raw.py                 # write sentences (guides on)
    python3 collect_raw.py --no-guides     # bare canvas
    python3 collect_raw.py --xheight 50    # force the guide size
    python3 collect_raw.py --out other.json   # e.g. ANOTHER WRITER: keeps its own place + crash recovery
    python3 collect_raw.py --stats         # what you have so far

When training on it, keep `--max-seq-len 2600`: with no filtering and no
dropout-cleaning these samples are DENSER than the old ones, and the default
1200-point cap silently discards long lines.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# ^ src/ so the pipeline modules find each other, then the repo root so
#   relative data paths still resolve when run as "python3 src/x.py".
try:
    import _paths; _paths.install()
except ImportError:
    pass
import argparse
import json
import threading
import os
import time
import tkinter as tk
from tkinter import font as tkfont, messagebox

from prompts import PROMPTS

DEFAULT_OUT = "data/handwriting_raw.json"
RECOVERY_PATH = ".collect_raw_recovery.json"
PROGRESS_PATH = ".collect_raw_progress.json"
JOURNAL_SUFFIX = ".journal.jsonl"

PEN_WIDTH = 4          # ON SCREEN ONLY -- the file stores raw cursor coords
PEN_COLOR = "#111111"
GUIDE_COLOR = "#9fc0e0"
BG = "#f7f7f4"
WRAP_CHARS = 60        # a prompt longer than this is written over several
#                        rows; see segments() for why each row is its own record
MIN_CANVAS_W = 900
CANVAS_H = 460
# Only used with --guides. Measured from iam_dataset.json (4,000 lines).
XHEIGHT_PER_ADVANCE = 1.09
FULL_PER_XHEIGHT = 2.81
# Informational only. Nothing is done when a step exceeds this -- it is
# reported so you can decide to redo the sentence yourself.
REPORT_JUMP_PX = 120


def segments(text, cap=WRAP_CHARS):
    """Split an over-long prompt into rows that fit the canvas.

    Each row is saved as its OWN record, with its own label. That is the whole
    trick: the pipeline's unit is one LINE of handwriting -- `compute_offset_stats`,
    the recogniser and `exemplar_synth`'s per-character cutting all assume a
    single baseline -- so storing two rows in one record would put a large
    negative x step and a row-height y step in the middle of a stroke sequence
    and corrupt the advance table that layout is built on. Two records keep
    every downstream assumption intact, and cost only the n-grams that span
    the break.

    Splits on WHITESPACE ONLY, so no word is ever cut in half: a row may run
    over `cap` if a single word does, because half a word is not a label. The
    joined rows reproduce the prompt exactly.
    """
    text = " ".join(text.split())
    if len(text) <= cap:
        return [text]
    out, line = [], ""
    for w in text.split(" "):
        if line and len(line) + 1 + len(w) > cap:
            out.append(line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    if line:
        out.append(line)
    return out


def split_into(text, n):
    """Split `text` into exactly `n` rows, minimising the WIDEST row.

    Different job from `segments()`: that one packs rows up to a character
    cap, this one is what the "+ row" button needs -- he has run out of canvas
    and wants the sentence divided evenly, not packed. Binary-searches the
    smallest width that still fits in n greedy rows, which is the standard
    word-wrap balance and beats a running-average greedy (that produced a
    30/60 split of a 90-character sentence).
    """
    words = " ".join(text.split()).split(" ")
    n = max(1, min(n, len(words)))
    if n == 1:
        return [" ".join(words)]

    def pack(width):
        rows, cur = [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > width:
                rows.append(cur); cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        if cur:
            rows.append(cur)
        return rows

    lo, hi = max(len(w) for w in words), len(" ".join(words))
    best = pack(hi)
    while lo <= hi:
        mid = (lo + hi) // 2
        rows = pack(mid)
        if len(rows) <= n:
            best, hi = rows, mid - 1
        else:
            lo = mid + 1
    while len(best) < n:
        # Subdivide the widest row that CAN be split -- the widest row overall
        # may be one long word, and stopping there returns fewer rows than
        # asked for while other rows still hold several words.
        cands = [k for k in range(len(best)) if len(best[k].split(" ")) > 1]
        if not cands:
            break
        i = max(cands, key=lambda k: len(best[k]))
        w = best[i].split(" ")
        h = len(w) // 2
        best[i:i + 1] = [" ".join(w[:h]), " ".join(w[h:])]
    return best


def atomic_write_json(path, data):
    """Write JSON so a crash can never leave a half-written/corrupt file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class RawCollector:
    def __init__(self, root, out_path, show_guides, wrap=WRAP_CHARS,
                 xheight=None):
        self.root = root
        self.out_path = out_path
        self.backup_path = out_path.replace(".json", ".backup.json")
        self.show_guides = show_guides
        self.prompts = list(PROMPTS)
        self.wrap = wrap if wrap and wrap > 0 else 10**9
        self.prompt_index, self.segment_index = self._load_progress()
        self.segments = [""]
        self.xheight_override = xheight
        self.bands = 1          # how many ruled rows are on the canvas at once
        self.xheight = 86.0      # replaced by _measure_hand() once there is data

        self.points = []                # [x, y, dt, eos]
        self.stroke_starts = []         # index in self.points where each begins
        self.stroke_items = []          # canvas item ids, per stroke
        self.current_items = []
        self.last_time = None
        self.last_xy = None
        self.jump_count = 0
        self.pen_down = False
        self.guide_base = None

        self.data = []
        self.write_cv = threading.Condition()
        self.write_pending = False
        self.write_stop = False
        self.journal_replayed = 0
        self._build_ui()
        self.data = self._load_or_recover_dataset()
        self.writer = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer.start()
        self.root.protocol("WM_DELETE_WINDOW", self._shutdown)
        self._measure_hand()
        self._load_prompt(self.prompt_index, self.segment_index)
        self._maybe_recover()

    # ------------------------------------------------------------------- ui
    def _build_ui(self):
        self.root.title(f"VBSM raw collection — {self.out_path}")
        self.root.configure(bg=BG)
        big = tkfont.Font(family="Helvetica", size=24)
        small = tkfont.Font(family="Helvetica", size=12)

        top = tk.Frame(self.root, bg=BG)
        top.pack(fill=tk.X, padx=18, pady=(16, 2))
        self.count_label = tk.Label(top, text="", bg=BG, fg="#666", font=small)
        self.count_label.pack(side=tk.LEFT)
        tk.Label(top, text="RAW — no jump guard, no stroke deletion, "
                           "no guides, no cleaning",
                 bg=BG, fg="#1f8b4c", font=small).pack(side=tk.RIGHT)

        tk.Label(self.root, text="write this:", bg=BG, fg="#888",
                 font=small, anchor="w").pack(fill=tk.X, padx=18)
        self.prompt_var = tk.StringVar()
        tk.Label(self.root, textvariable=self.prompt_var, bg=BG, fg="#111",
                 font=big, anchor="w", justify=tk.LEFT, wraplength=1500
                 ).pack(fill=tk.X, padx=18)

        lab = tk.Frame(self.root, bg=BG)
        lab.pack(fill=tk.X, padx=18, pady=(6, 0))
        tk.Label(lab, text="label saved with these strokes:", bg=BG, fg="#888",
                 font=small).pack(side=tk.LEFT)
        self.text_var = tk.StringVar()
        self.text_var.trace_add("write", self._check_label)
        tk.Entry(lab, textvariable=self.text_var, font=small, width=70
                 ).pack(side=tk.LEFT, padx=(8, 0))
        self.mismatch = tk.Label(self.root, text="", bg=BG, fg="#c0392b",
                                 font=small, anchor="w")
        self.mismatch.pack(fill=tk.X, padx=18)

        self.rows = tk.Label(self.root, text="", bg=BG, fg="#8a6d1f",
                             font=small, anchor="w", justify=tk.LEFT)
        self.rows.pack(fill=tk.X, padx=18)

        self.fit = tk.Label(self.root, text="", bg=BG, fg="#c0392b",
                            font=small, anchor="w")
        self.fit.pack(fill=tk.X, padx=18)

        self.canvas = tk.Canvas(self.root, height=CANVAS_H, bg="white",
                                highlightthickness=1,
                                highlightbackground="#dcdcd6", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=18, pady=(8, 6))
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Leave>", self.on_leave)
        self.canvas.bind("<Configure>", self.on_resize)

        btns = tk.Frame(self.root, bg=BG)
        btns.pack(fill=tk.X, padx=18)
        tk.Button(btns, text="Save & Next   (Enter)", command=self.save_and_next,
                  font=tkfont.Font(family="Helvetica", size=14, weight="bold"),
                  fg="white", bg="#1f8b4c", activebackground="#1f8b4c",
                  highlightbackground="#1f8b4c", width=20).pack(side=tk.LEFT)
        tk.Button(btns, text="Undo stroke (Ctrl+Z)", command=self.undo_stroke
                  ).pack(side=tk.LEFT, padx=(10, 0))
        tk.Button(btns, text="Clear (Esc)", command=self.clear_canvas
                  ).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(btns, text="+ row (Ctrl+L)",
                  command=lambda: self.toggle_band(1)
                  ).pack(side=tk.LEFT, padx=(18, 0))
        tk.Button(btns, text="− row",
                  command=lambda: self.toggle_band(-1)
                  ).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(btns, text="Next →", command=lambda: self._advance(1)
                  ).pack(side=tk.RIGHT)
        tk.Button(btns, text="← Back", command=lambda: self._advance(-1)
                  ).pack(side=tk.RIGHT, padx=(0, 6))

        self.status = tk.Label(self.root, text="", bg=BG, fg="#444", anchor="w",
                               font=small)
        self.status.pack(fill=tk.X, padx=18, pady=(4, 14))

        self.root.bind("<Return>", lambda e: self.save_and_next())
        self.root.bind("<Escape>", lambda e: self.clear_canvas())
        self.root.bind("<Control-l>", lambda e: self.toggle_band(1))
        self.root.bind("<Command-l>", lambda e: self.toggle_band(1))
        self.root.bind("<Control-z>", lambda e: self.undo_stroke())
        self.root.bind("<Command-z>", lambda e: self.undo_stroke())
        self.root.bind("<Control-Right>", lambda e: self._advance(1))
        self.root.bind("<Control-Left>", lambda e: self._advance(-1))
        self.root.bind("<Command-Right>", lambda e: self._advance(1))
        self.root.bind("<Command-Left>", lambda e: self._advance(-1))

    # ------------------------------------------------------- pen events (RAW)
    def on_press(self, event):
        self.last_time = time.perf_counter()
        self.last_xy = (event.x, event.y)
        self.pen_down = True
        self.stroke_starts.append(len(self.points))
        self.current_items = []
        self.points.append([float(event.x), float(event.y), 0.0, 0])

    def on_move(self, event):
        """Record the event. That is the whole function.

        No jump test. If the digitiser drops proximity and re-acquires, the
        straight slash it produces is recorded, drawn, and visible -- which is
        the point: you can see it and press Ctrl+Z, instead of the app quietly
        deciding on your behalf that you lifted the pen.
        """
        if not self.pen_down or self.last_time is None:
            return
        now = time.perf_counter()
        dt = now - self.last_time
        x, y = event.x, event.y
        lx, ly = self.last_xy

        d2 = (x - lx) ** 2 + (y - ly) ** 2
        if d2 > REPORT_JUMP_PX ** 2:
            # Reported, NOT acted on.
            self.jump_count += 1
            self._set_status(
                f"⚠ {int(d2 ** 0.5)}px jump recorded as drawn ink "
                f"({self.jump_count} this sentence). If that was the tablet and "
                f"not you, press Ctrl+Z and rewrite — nothing was filtered.")

        self.last_time = now
        self.points.append([float(x), float(y), float(dt), 0])
        self.current_items.append(
            self.canvas.create_line(lx, ly, x, y, width=PEN_WIDTH,
                                    fill=PEN_COLOR, capstyle=tk.ROUND,
                                    smooth=True))
        self.last_xy = (x, y)

    def on_release(self, _event):
        self._end_stroke()

    def on_leave(self, _event):
        """Pen left the canvas while down. Close the stroke; keep every point."""
        if self.pen_down:
            self._end_stroke()

    def _end_stroke(self):
        """Mark end-of-stroke. NOTHING is discarded.

        `collect_data.py` deleted strokes shorter than 2 points here. A tapped
        period or i-dot is exactly that, so it never reached the dataset. A
        one-point stroke is a legitimate record: a single point with eos=1.
        """
        if not self.pen_down:
            return
        self.pen_down = False
        self.last_time = None
        self.last_xy = None
        if self.points:
            self.points[-1][3] = 1
            self.stroke_items.append(self.current_items)
        self.current_items = []
        n = len(self.points) - (self.stroke_starts[-1] if self.stroke_starts else 0)
        if n == 1:
            # Draw a visible mark so a kept dot is not an invisible record.
            x, y = self.points[-1][0], self.points[-1][1]
            r = PEN_WIDTH / 2
            self.stroke_items[-1].append(
                self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                        fill=PEN_COLOR, outline=PEN_COLOR))
            self._set_status("One-point stroke kept (a dot). The old collector "
                             "deleted these.")
        self._write_recovery()
        self._refresh_count()

    # -------------------------------------------------------------- editing
    def undo_stroke(self, _event=None):
        if self.pen_down:
            self._end_stroke()
        if not self.stroke_starts:
            self._set_status("Nothing to undo.")
            return "break"
        start = self.stroke_starts.pop()
        self.points = self.points[:start]
        if self.stroke_items:
            for item in self.stroke_items.pop():
                self.canvas.delete(item)
        self._write_recovery()
        self._refresh_count()
        self._set_status(f"Undid a stroke. {len(self.stroke_starts)} left.")
        return "break"

    def clear_canvas(self, _event=None):
        self.points = []
        self.stroke_starts = []
        self.stroke_items = []
        self.current_items = []
        self.pen_down = False
        self.last_time = None
        self.last_xy = None
        self.jump_count = 0
        self.canvas.delete("all")
        self.guide_base = None          # empty canvas: re-centre the guides
        self._draw_guides()
        self._clear_recovery()
        self._refresh_count()
        self._set_status("Cleared.")

    def _measure_hand(self):
        """Guide size. 86.0 is NOT a placeholder -- it is the size he writes
        to and has asked for by name, so it is the default and nothing infers
        it away.

        An earlier version here derived it from the median ink height of his
        last 80 samples (giving 42 px) and was WRONG: ink height measures how
        big the letters came out, not the band he wants to write between, and
        his samples span sessions at different sizes. `--xheight PX` is the
        only thing that changes it.
        """
        if self.xheight_override:
            self.xheight = float(self.xheight_override)
        # The GUIDE size is his choice (86). How wide a row actually comes out
        # is a separate, measured quantity -- his ink runs 41.6 px per
        # character, not 86 * XHEIGHT_PER_ADVANCE = 94 -- so the fit warning
        # must use the measurement or it fires on every row.
        self.px_per_char = 41.6
        try:
            w = []
            for r in self.data[-80:]:
                pts = r.get("points") or []
                t = r.get("text") or ""
                if len(pts) < 20 or len(t) < 10:
                    continue
                xs = [q[0] for q in pts]
                w.append((max(xs) - min(xs)) / len(t))
            if len(w) >= 5:
                w.sort()
                self.px_per_char = w[len(w) // 2]
        except Exception:
            pass

    def _band_of(self, ys):
        """Band index for a stroke, from its MEDIAN y -- a descender or an
        ascender alone must not tip a stroke into its neighbour's row."""
        pitch = self.xheight * FULL_PER_XHEIGHT
        m = sorted(ys)[len(ys) // 2]
        b = int(round((m - self.guide_base) / pitch))
        return max(0, min(self.bands - 1, b))

    def _split_by_band(self):
        """Cut `self.points` into one point-list per band, preserving the eos
        flags. Each band becomes its own single-line record, which is what the
        rest of the pipeline expects -- see `segments()`."""
        out = [[] for _ in range(self.bands)]
        starts = self.stroke_starts + [len(self.points)]
        for k in range(len(self.stroke_starts)):
            stroke = self.points[starts[k]:starts[k + 1]]
            if not stroke:
                continue
            out[self._band_of([q[1] for q in stroke])].extend(
                [list(q) for q in stroke])
        return out

    def toggle_band(self, delta=1):
        """Add or remove a ruled row, and re-split the sentence to match.

        The rows are written TOGETHER and saved as separate records, so the
        number of ruled rows and the number of label rows are the same thing.
        """
        if self.points:
            if not messagebox.askyesno(
                    "There is ink on the canvas",
                    "Changing the number of rows clears what you have "
                    "written. Continue?"):
                return
        n = max(1, min(4, self.bands + delta))
        if n == self.bands:
            return
        self.bands = n
        whole = self.prompts[self.prompt_index]
        self.segments = split_into(whole, n)
        self.segment_index = 0
        self.guide_base = None                # re-centre for the new count
        self.prompt_var.set(whole)
        self.text_var.set(self.segments[0])
        self._show_rows()
        self.clear_canvas()
        self._refresh_fit()

    def _fit_warning(self):
        """Will this row fit the canvas at the size he actually writes?

        This is the failure he hit: a 91-character prompt needs ~3,785 px of
        his hand and his widest sample ever is 3,143.
        """
        w = self.canvas.winfo_width()
        if w <= 1:
            return ""
        need = len(self._current()) * self.px_per_char
        if need > w * 0.98:
            return (f"  ⚠ this row needs about {need:.0f} px at your usual size "
                    f"and the canvas is {w} px — widen the window, or write smaller")
        return ""

    # -------------------------------------------------------------- prompts
    def _load_prompt(self, index, seg=0):
        self.prompt_index = max(0, min(len(self.prompts) - 1, index))
        self.segments = segments(self.prompts[self.prompt_index], self.wrap)
        self.segment_index = max(0, min(len(self.segments) - 1, seg))
        self.prompt_var.set(self._current())
        self.text_var.set(self._current())
        self._show_rows()
        self.clear_canvas()
        self._save_progress()
        self.root.after(60, self._refresh_fit)

    def _current(self):
        return self.segments[self.segment_index]

    def _refresh_fit(self):
        self.fit.config(text=self._fit_warning())

    def _show_rows(self):
        """Say which row of a wrapped sentence this is, and show the rest of
        it greyed out -- writing 'if the UN was not their bulwark.' with no
        idea what preceded it is how a label ends up on the wrong strokes."""
        if len(self.segments) == 1:
            self.rows.config(text="")
            return
        parts = []
        for i, seg in enumerate(self.segments):
            parts.append(("> " if i == self.segment_index else "  ") + seg)
        if self.bands > 1:
            head = (f"{len(self.segments)} ruled rows on the canvas — write "
                    f"each line on its own row; each is saved separately")
            parts = [f"  row {i+1}: {seg}" for i, seg in enumerate(self.segments)]
        else:
            head = (f"row {self.segment_index + 1} of {len(self.segments)} "
                    f"— each row is saved separately")
        self.rows.config(text=head + "\n" + "\n".join(parts))

    def _advance(self, step):
        """Step by ROW, so Back/Next walk a wrapped sentence one row at a
        time rather than jumping over the rest of it."""
        nxt = self.segment_index + step
        if 0 <= nxt < len(self.segments):
            self._load_prompt(self.prompt_index, nxt)
        elif step > 0:
            self._load_prompt(self.prompt_index + 1, 0)
        else:
            prev = max(0, self.prompt_index - 1)
            self._load_prompt(prev, len(segments(self.prompts[prev],
                                                 self.wrap)) - 1)

    def save_and_next(self):
        if self._save_current():
            if self.bands > 1:
                self._advance_to_unwritten()
            elif self.segment_index + 1 < len(self.segments):
                self._load_prompt(self.prompt_index, self.segment_index + 1)
            else:
                self._advance_to_unwritten()
        return "break"

    def _advance_to_unwritten(self):
        have = {r["text"] for r in self._load_dataset()}
        for i in range(self.prompt_index + 1, len(self.prompts)):
            segs = segments(self.prompts[i], self.wrap)
            for j, seg in enumerate(segs):
                if seg not in have:
                    self._load_prompt(i, j)
                    return
        self._advance(1)

    def _check_label(self, *_):
        typed = self.text_var.get().strip()
        prompt = self._current()
        self.mismatch.config(
            text=("⚠ label differs from the prompt — saving will ask "
                  f"you to confirm “{typed[:50]}”" if typed and typed != prompt
                  else ""))

    # ----------------------------------------------------------------- save
    def _load_dataset(self):
        """The in-memory dataset. Read ONCE at startup, never re-parsed.

        This used to re-read and re-parse the whole corpus from disk on every
        call, and it was called after EVERY STROKE (via `_refresh_count`) as
        well as four times per save. Measured at 23.8 MB / 402 records:
        209 ms per parse, so a 36-stroke sentence spent **7.5 seconds** frozen
        before the save even started, and the save itself cost 3.2 s. That is
        the spinning wheel. Cost is now zero; the file is authoritative only at
        load and at write.
        """
        return self.data

    def _read_dataset_from_disk(self):
        if os.path.exists(self.out_path):
            try:
                with open(self.out_path) as f:
                    return json.load(f)
            except (OSError, ValueError) as e:
                messagebox.showerror("Cannot read dataset",
                                     f"{self.out_path}: {e}\nNot saving.")
                raise
        return []

    def _load_or_recover_dataset(self):
        """Load the corpus, replaying anything the journal holds.

        The journal is the durability guarantee: a save appends ONE record to
        it and fsyncs (a few ms) instead of rewriting the whole 23.8 MB file
        (2.4 s for the file plus its backup). The full file is then rewritten
        in the background. If the app dies between the two, the record is in
        the journal and is replayed here, so nothing a save reported as saved
        can be lost.
        """
        data = self._read_dataset_from_disk()
        jp = self.out_path + JOURNAL_SUFFIX
        replayed = 0
        if os.path.exists(jp):
            have = {r.get("text") for r in data}
            try:
                with open(jp) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue          # torn last line: ignore it
                        if not rec.get("points"):
                            continue
                        idx = [i for i, r in enumerate(data)
                               if r["text"] == rec["text"]]
                        if idx:
                            data[idx[-1]] = rec
                        else:
                            data.append(rec)
                            have.add(rec["text"])
                        replayed += 1
            except OSError:
                pass
        if replayed:
            atomic_write_json(self.out_path, data)
            atomic_write_json(self.backup_path, data)
            try:
                os.remove(jp)
            except OSError:
                pass
        self.journal_replayed = replayed
        return data

    def _journal(self, records):
        """Append saved records and fsync. Small and fast: a sentence is ~60 KB
        against the 23.8 MB full file."""
        try:
            with open(self.out_path + JOURNAL_SUFFIX, "a") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass                        # the background full write still runs

    def _writer_loop(self):
        while True:
            with self.write_cv:
                while not self.write_pending and not self.write_stop:
                    self.write_cv.wait()
                if self.write_stop and not self.write_pending:
                    return
                self.write_pending = False
                snapshot = [r for r in self.data]
            try:
                atomic_write_json(self.out_path, snapshot)
                atomic_write_json(self.backup_path, snapshot)
                try:
                    os.remove(self.out_path + JOURNAL_SUFFIX)
                except OSError:
                    pass
            except OSError:
                pass

    def _flush_async(self):
        with self.write_cv:
            self.write_pending = True
            self.write_cv.notify()

    def _shutdown(self):
        """Finish the pending full write before the window closes."""
        with self.write_cv:
            self.write_stop = True
            self.write_cv.notify()
        if self.writer.is_alive():
            self.writer.join(timeout=20)
        self.root.destroy()

    def _save_current(self):
        if self.bands > 1:
            return self._save_bands()
        text = self.text_var.get().strip()
        if not text:
            messagebox.showwarning("No label", "Type what you wrote.")
            return False
        if not self.points:
            messagebox.showwarning("No strokes", "Write something first.")
            return False

        # The last corpus shipped 16 samples whose label did not match what was
        # written. A clean-looking wrong word survives even a full human review,
        # so the only place to catch it is here, while the strokes are on screen.
        prompt = self._current()
        if text != prompt:
            if not messagebox.askyesno(
                    "Label differs from the prompt",
                    f"Prompt:\n  {prompt}\n\nYou are saving these strokes as:\n"
                    f"  {text}\n\nIs that really what you wrote?\n\n"
                    f"(If you misspelled it while writing, the honest options "
                    f"are to fix the label to match the ink, or press No and "
                    f"rewrite the sentence.)"):
                self._set_status("Not saved. Fix the label or rewrite.")
                return False

        data = self.data
        existing = [i for i, s in enumerate(data) if s["text"] == text]
        replaced = False
        if existing:
            choice = messagebox.askyesnocancel(
                "Already written",
                f'You already have {len(existing)} sample(s) of:\n\n"{text}"\n\n'
                f"YES  -- replace it (redo)\n"
                f"NO   -- keep both (a second variation)\n"
                f"CANCEL -- do not save")
            if choice is None:
                self._set_status("Not saved.")
                return False
            if choice:
                data[existing[-1]] = {"text": text, "points": self.points}
                replaced = True
        if not replaced:
            data.append({"text": text, "points": self.points})

        self._journal([{"text": text, "points": self.points}])
        self._flush_async()
        self._clear_recovery()
        strokes = len(self.stroke_starts)
        self._set_status(
            f'{"Replaced" if replaced else "Saved"} "{text[:32]}" '
            f"— {len(self.points)} points, {strokes} strokes, "
            f"nothing filtered. Total samples: {len(data)}.")
        return True

    def _save_bands(self):
        """Save one record PER RULED ROW.

        Two rows in one record would put a large negative x step and a
        row-height y step in the middle of a stroke sequence, which corrupts
        the advance table `exemplar_synth` builds its layout from. Splitting
        here keeps every downstream assumption intact.
        """
        if not self.points:
            messagebox.showwarning("No strokes", "Write something first.")
            return False
        groups = self._split_by_band()
        empty = [i + 1 for i, g in enumerate(groups) if not g]
        if empty:
            messagebox.showwarning(
                "A row is empty",
                f"Row(s) {', '.join(map(str, empty))} have no ink. Write every "
                f"row, or remove the extra row with the − button.")
            return False
        rows = list(self.segments)
        if not messagebox.askyesno(
                "Save these rows",
                "Each ruled row is saved as its own sample:\n\n"
                + "\n".join(f"  row {i+1}: {t}   ({len(g)} points)"
                             for i, (t, g) in enumerate(zip(rows, groups)))
                + "\n\nIs that what you wrote, row for row?"):
            self._set_status("Not saved.")
            return False

        data = self.data
        for t, pts in zip(rows, groups):
            existing = [i for i, r in enumerate(data) if r["text"] == t]
            if existing:
                data[existing[-1]] = {"text": t, "points": pts}
            else:
                data.append({"text": t, "points": pts})
        self._journal([{"text": t, "points": p} for t, p in zip(rows, groups)])
        self._flush_async()
        self._clear_recovery()
        self._set_status(
            f"Saved {len(rows)} rows as {len(rows)} samples "
            f"({sum(len(g) for g in groups)} points). Total: {len(data)}.")
        return True

    # ------------------------------------------------------------- recovery
    def _write_recovery(self):
        if self.points:
            atomic_write_json(RECOVERY_PATH,
                              {"text": self.text_var.get(), "points": self.points})

    def _clear_recovery(self):
        if os.path.exists(RECOVERY_PATH):
            try:
                os.remove(RECOVERY_PATH)
            except OSError:
                pass

    def _maybe_recover(self):
        if not os.path.exists(RECOVERY_PATH):
            return
        try:
            with open(RECOVERY_PATH) as f:
                rec = json.load(f)
        except (OSError, ValueError):
            self._clear_recovery()
            return
        pts = rec.get("points") or []
        if not pts:
            self._clear_recovery()
            return
        rec_text = rec.get("text", "")
        if messagebox.askyesno(
                "Recover unsaved work",
                f"Found an unsaved sentence from a previous session "
                f"({len(pts)} points):\n\n“{rec_text}”\n\nRestore it?"):
            if rec_text in self.prompts:
                self.prompt_index = self.prompts.index(rec_text)
                self.prompt_var.set(rec_text)
                self._save_progress()
            self.text_var.set(rec_text)
            self._redraw(pts)
            self._set_status("Recovered. Continue or Save & Next.")
        else:
            self._clear_recovery()

    def _redraw(self, points):
        self.canvas.delete("all")
        self._draw_guides()
        self.points = [list(p) for p in points]
        self.stroke_starts = []
        self.stroke_items = []
        items, prev, in_stroke = [], None, False
        for i, p in enumerate(self.points):
            x, y = p[0], p[1]
            if not in_stroke:
                self.stroke_starts.append(i)
                items = []
                in_stroke = True
            elif prev is not None:
                items.append(self.canvas.create_line(prev[0], prev[1], x, y,
                                                     width=PEN_WIDTH,
                                                     fill=PEN_COLOR,
                                                     capstyle=tk.ROUND,
                                                     smooth=True))
            prev = (x, y)
            if p[3] == 1:
                if not items:                      # a kept one-point stroke
                    r = PEN_WIDTH / 2
                    items.append(self.canvas.create_oval(x - r, y - r, x + r,
                                                         y + r, fill=PEN_COLOR,
                                                         outline=PEN_COLOR))
                self.stroke_items.append(items)
                in_stroke = False
        self._refresh_count()

    # -------------------------------------------------------------- chrome
    def _draw_guides(self, width=None, height=None):
        """Draw the guides across the FULL canvas width, at any window size.

        Two things were wrong before. The lines were drawn once, at whatever
        width the canvas happened to have when the widget was first mapped
        (which is 1px before layout, so they fell back to MIN_CANVAS_W and
        stopped short of the real edge); and the resize handler refused to
        redraw them once anything was written, because it redrew by wiping the
        whole canvas. Guides now carry their own tag, so they can be replaced
        without touching a single point of ink.
        """
        self.canvas.delete("guide")
        if not self.show_guides:
            return
        w = width if width else self.canvas.winfo_width()
        h = height if height else self.canvas.winfo_height()
        if w <= 1:                      # not laid out yet; try again after idle
            self.root.after(50, self._draw_guides)
            return
        # The baseline is pinned as soon as there is ink on the canvas. Moving
        # it under strokes already drawn would put the writing off its own line
        # after a vertical resize.
        pitch = self.xheight * FULL_PER_XHEIGHT
        if self.guide_base is None or not self.points:
            centre = max(h, 200) / 2 - (self.bands - 1) * pitch / 2
            self.guide_base = centre + pitch / 4
        for b in range(self.bands):
            base = self.guide_base + b * pitch
            for y in (base, base - self.xheight):
                self.canvas.create_line(0, y, w, y, fill=GUIDE_COLOR,
                                        dash=(4, 4), tags="guide")
        self.canvas.tag_lower("guide")   # never on top of the writing
        need = self.bands * pitch
        if self.bands > 1 and need > h:
            self._set_status(f"{self.bands} rows need about {need:.0f} px of "
                             f"canvas and there are {h} — make the window "
                             f"taller, the bottom row is off screen.")

    def on_resize(self, event):
        """Re-extend the guides to the new width. Ink is never touched."""
        self._draw_guides(event.width, event.height)
        self.fit.config(text=self._fit_warning())

    def _refresh_count(self):
        try:
            n = len(self._load_dataset())
        except Exception:
            n = 0
        self.count_label.config(
            text=f"prompt {self.prompt_index + 1}/{len(self.prompts)}   "
                 f"•   {n} samples in {self.out_path}   •   "
                 f"this sentence: {len(self.points)} points, "
                 f"{len(self.stroke_starts)} strokes")

    def _set_status(self, msg):
        self.status.config(text=msg)

    def _load_progress(self):
        """(prompt, row). A file written before wrapping existed has no row
        key and resumes at row 0, which is the same sentence it always was."""
        if os.path.exists(PROGRESS_PATH):
            try:
                with open(PROGRESS_PATH) as f:
                    d = json.load(f)
                return int(d.get("prompt_index", 0)), int(d.get("segment_index", 0))
            except (OSError, ValueError, TypeError):
                pass
        return 0, 0

    def _save_progress(self):
        try:
            atomic_write_json(PROGRESS_PATH,
                              {"prompt_index": self.prompt_index,
                               "segment_index": self.segment_index})
        except OSError:
            pass


def state_paths(out):
    """(recovery, progress) files for a non-default --out: next to it, named after it."""
    base = os.path.splitext(out)[0]
    return base + ".collect_recovery.json", base + ".collect_progress.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--xheight", type=float, default=None, metavar="PX",
                    help="guide x-height in pixels (default 86, the size "
                         "Daniel writes to)")
    ap.add_argument("--wrap", type=int, default=WRAP_CHARS, metavar="N",
                    help="a prompt longer than N characters is written over "
                         "several rows, each saved as its own sample "
                         f"(default {WRAP_CHARS}; 0 disables wrapping)")
    ap.add_argument("--no-guides", dest="guides", action="store_false",
                    help="hide the ruled baseline/x-height lines")
    ap.set_defaults(guides=True)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    if os.path.abspath(a.out) != os.path.abspath(DEFAULT_OUT):
        # Another file (another writer, tools/new_writer.py) keeps its OWN place in the prompt list and its own
        # in-progress sentence, next to it; Daniel's default file keeps the shared ones it always had. Before
        # 2026-10-01 every --out shared them: a new writer started at his prompt 611 and moved his place.
        global RECOVERY_PATH, PROGRESS_PATH
        RECOVERY_PATH, PROGRESS_PATH = state_paths(a.out)

    if a.stats:
        if not os.path.exists(a.out):
            print(f"{a.out}: nothing recorded yet")
            return
        data = json.load(open(a.out))
        pts = sum(len(r["points"]) for r in data)
        st = sum(sum(1 for p in r["points"] if p[3] == 1) for r in data)
        dots = 0
        for r in data:
            start = 0
            for i, p in enumerate(r["points"]):
                if p[3] == 1:
                    if i - start == 0:
                        dots += 1
                    start = i + 1
        chars = sum(len(r["text"]) for r in data)
        print(f"{a.out}: {len(data)} samples")
        print(f"  {pts} points, {st} strokes, {chars} characters")
        print(f"  {pts/max(chars,1):.1f} points/character "
              f"(IAM is 21.5; the old corpus was 28.1)")
        print(f"  {dots} one-point strokes kept "
              f"(the old collector deleted every one of these)")
        have = {r["text"] for r in data}
        # DISTINCT prompts, not list positions: prompts.py has 203 entries but
        # only 189 distinct strings (14 all-caps pangrams appear twice), so
        # counting positions credited a written sentence once per duplicate and
        # could report more prompts done than samples recorded.
        uniq = set(PROMPTS)
        done = len(uniq & have)
        print(f"  {done}/{len(uniq)} distinct prompts written"
              f"{f' ({len(PROMPTS) - len(uniq)} duplicate entries in prompts.py ignored)' if len(PROMPTS) != len(uniq) else ''}")
        return

    root = tk.Tk()
    root.geometry("1500x820")
    RawCollector(root, a.out, a.guides, a.wrap, a.xheight)
    root.mainloop()


if __name__ == "__main__":
    main()
