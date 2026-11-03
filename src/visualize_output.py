"""
visualize_output.py
--------------------
Debug the generated pen trajectory BEFORE sending it to your plotter.

Loads handwriting_model.pth, generates strokes for a CLI text string, and plots
them with Matplotlib, clearly distinguishing:

    * Pen DOWN  (drawing)   -> solid navy lines   (this is the ink on paper)
    * Pen UP    (travel)    -> dashed red arrows  (pen lifted, moving to next stroke)
    * Pen lands (touch down) -> green dots
    * Pen lifts (raise)      -> red X's

The view uses the SAME coordinate transform as export_vectors.py (scaled mm,
Y-up for the plotter), so what you see is what the machine will draw.

Usage:
    python visualize_output.py "Hello World"
    python visualize_output.py "Hello World" --bias 1.0 --save preview.png
    python visualize_output.py "Hello World" --contact-sheet          # 9 seeds, pick one
    python visualize_output.py --from-file machine_instructions.txt   # view an export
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
import sys

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("Matplotlib is required: pip install matplotlib")

from export_vectors import (load_model, encode_text, generate, to_absolute,
                            resolve_model_path, warn_if_not_personal)
from train_model import MODEL_PATH, get_device


def split_strokes(pts, eos):
    """Group points into pen-down strokes; eos==1 ends a stroke."""
    strokes, cur = [], []
    for p, e in zip(pts, eos):
        cur.append(p)
        if e == 1:
            strokes.append(cur)
            cur = []
    if cur:
        strokes.append(cur)
    return strokes


def load_from_file(path):
    """Read an exported machine_instructions.txt back into points + eos."""
    pts, pen = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a = line.split(",")
            if len(a) < 3:
                continue
            pts.append((float(a[0]), float(a[1])))
            pen.append(int(float(a[2])))
    n = len(pts)
    # In the file, pen[i] describes the segment INTO point i (1=draw, 0=travel),
    # so a stroke ends at i when the next segment is a travel (or it's the last).
    eos = [1 if (i == n - 1 or pen[i + 1] == 0) else 0 for i in range(n)]
    return pts, eos


def generate_points(args):
    device = get_device()
    print(f"Using device: {device}")
    model_path = resolve_model_path(args.model)
    model, ckpt = load_model(model_path, device)
    warn_if_not_personal(model_path, ckpt)
    M = ckpt["config"]["mixtures"]
    idxs, kept = encode_text(args.text, ckpt["char_to_idx"])
    max_steps = args.max_steps if args.max_steps > 0 else 40 * len(idxs) + 100
    offsets = generate(model, idxs, M, args.bias, max_steps, device,
                       style=ckpt.get("style_tensor"))
    if not offsets:
        raise SystemExit("Model produced no output.")
    abs_xy, eos = to_absolute(offsets, ckpt["mean"], ckpt["std"],
                              args.height, args.margin, flip_y=not args.no_flip,
                              ref_height=ckpt.get("ref_height"))
    pts = [(float(x), float(y)) for x, y in abs_xy]
    return pts, [int(e) for e in eos], kept


def plot(strokes, title, numbers=False):
    fig, ax = plt.subplots(figsize=(14, 4))
    for k, s in enumerate(strokes):
        xs = [p[0] for p in s]
        ys = [p[1] for p in s]
        ax.plot(xs, ys, "-", color="#11227a", lw=2.0, solid_capstyle="round",
                label="Pen DOWN (draw)" if k == 0 else None)
        ax.scatter([xs[0]], [ys[0]], c="green", s=28, zorder=5,
                   label="Pen lands" if k == 0 else None)
        ax.scatter([xs[-1]], [ys[-1]], c="red", s=34, marker="x", zorder=5,
                   label="Pen lifts" if k == 0 else None)
        if numbers:
            ax.annotate(str(k + 1), (xs[0], ys[0]), color="#888",
                        fontsize=8, xytext=(0, 6), textcoords="offset points")

    # Pen-up travel between consecutive strokes.
    for k in range(len(strokes) - 1):
        x0, y0 = strokes[k][-1]
        x1, y1 = strokes[k + 1][0]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="red",
                                    linestyle="dashed", alpha=0.55, lw=1.0))
    # Proxy handle so "Pen UP (travel)" appears in the legend.
    if len(strokes) > 1:
        ax.plot([], [], "--", color="red", alpha=0.6, label="Pen UP (travel)")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.grid(True, color="#f0f0f0")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def contact_sheet(args, n):
    """Draw the same text n times with different seeds, as one labelled grid.

    Which seed produces good handwriting is luck, and `degeneracy()` only
    detects the pen getting STUCK -- it cannot tell that "World" came out as
    "Woru". So the automatic retry in export_vectors.py cannot pick on
    legibility, and a human has to look. This is that look: generate the
    candidates once, label each with the seed that made it, and pick by eye.
    Re-run export_vectors.py with `--seed N` to get that exact result back;
    generation is deterministic given (seed, bias, model).
    """
    import numpy as np
    import torch

    from export_vectors import degeneracy

    device = get_device()
    print(f"Using device: {device}")
    model_path = resolve_model_path(args.model)
    model, ckpt = load_model(model_path, device)
    warn_if_not_personal(model_path, ckpt)
    M = ckpt["config"]["mixtures"]
    idxs, kept = encode_text(args.text, ckpt["char_to_idx"])
    if not idxs:
        raise SystemExit("Nothing to generate.")
    max_steps = args.max_steps if args.max_steps > 0 else 40 * len(idxs) + 100

    base = args.seed if args.seed is not None else 1
    cands = []
    for i in range(n):
        seed = base + i
        np.random.seed(seed)
        torch.manual_seed(seed)
        offs = generate(model, idxs, M, args.bias, max_steps, device,
                        style=ckpt.get("style_tensor"))
        if not offs:
            cands.append((seed, None, None, 1.0, False))
            continue
        capped = len(offs) >= max_steps
        pts, eos = to_absolute(offs, ckpt["mean"], ckpt["std"], args.height,
                               margin=args.margin, flip_y=not args.no_flip,
                               ref_height=ckpt.get("ref_height"))
        cands.append((seed, pts, eos, degeneracy(pts, eos, args.height), capped))
        print(".", end="", flush=True)
    print()

    cols = 3 if n > 4 else min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.0, rows * 1.9),
                             squeeze=False)
    clean = 0
    for i, (seed, pts, eos, blob, capped) in enumerate(cands):
        ax = axes[i // cols][i % cols]
        ok = pts is not None and blob == 0.0 and not capped
        clean += ok
        colour = "#1B4FD8" if ok else "#C0392B"
        if pts is not None:
            for stroke in split_strokes(pts, eos):
                ax.plot([p[0] for p in stroke], [p[1] for p in stroke],
                        color=colour, lw=1.6, solid_capstyle="round")
            ax.set_aspect("equal")
        if not ok:
            why = ("no output" if pts is None else
                   "never terminated" if capped else
                   f"pen stalled - {round(blob * 100)}% lost")
            ax.text(.99, .04, why, ha="right", va="bottom", fontsize=7.5,
                    color="#C0392B", weight="bold", transform=ax.transAxes)
        ax.set_title(f"--seed {seed}", fontsize=9, loc="left",
                     color="#444", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#DDE2E9")
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f'"{kept}"  -  {n} seeds, bias {args.bias}   '
                 f'({clean}/{n} clean)', fontsize=12, weight="bold",
                 x=.01, ha="left")
    fig.tight_layout(rect=[0, .01, 1, .94], h_pad=1.8)

    out = args.save or "contact_sheet.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print(f"\n{clean}/{n} clean. Saved contact sheet to {out}")
    print(f"Pick one, then: python3 export_vectors.py {args.text!r} "
          f"--seed <N> --bias {args.bias} --height {args.height:g}")
    if not args.no_show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize generated handwriting strokes")
    parser.add_argument("text", nargs="?", default=None, help="Text to render")
    parser.add_argument("--from-file", dest="from_file", default=None,
                        help="Visualize an existing machine_instructions.txt instead")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--bias", type=float, default=0.75,
                        help="Sampling bias; higher = cleaner (try 0.5-2.0)")
    parser.add_argument("--height", type=float, default=40.0)
    parser.add_argument("--margin", type=float, default=5.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-flip", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--numbers", action="store_true",
                        help="Number the strokes in drawing order")
    parser.add_argument("--save", default=None, help="Save the figure to this path")
    parser.add_argument("--no-show", action="store_true",
                        help="Don't open a window (use with --save)")
    parser.add_argument("--contact-sheet", type=int, nargs="?", const=9,
                        default=0, metavar="N",
                        help="Draw the text N times (default 9) with "
                             "consecutive seeds starting at --seed, as one "
                             "labelled grid, so you can pick a good one by "
                             "eye. The automatic retry in export_vectors.py "
                             "only rejects a STALLED pen -- it cannot see that "
                             "a word ended in the wrong letter, so this is how "
                             "you choose on legibility.")
    args = parser.parse_args()

    if args.contact_sheet:
        if not args.text:
            raise SystemExit("Provide a text string to make a contact sheet.")
        if args.from_file:
            raise SystemExit("--contact-sheet generates; it cannot read --from-file.")
        contact_sheet(args, args.contact_sheet)
        return

    if args.seed is not None:
        import numpy as np
        import torch
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    if args.from_file:
        pts, eos = load_from_file(args.from_file)
        title = f"{args.from_file}"
    else:
        if not args.text:
            raise SystemExit("Provide a text string, or use --from-file FILE.")
        pts, eos, kept = generate_points(args)
        title = f'"{kept}"'

    if not pts:
        raise SystemExit("Nothing to plot.")
    strokes = split_strokes(pts, eos)
    travels = max(0, len(strokes) - 1)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    print(f"{len(pts)} points | {len(strokes)} pen-down strokes | "
          f"{travels} pen-up travels")
    print(f"bounding box: x[{min(xs):.1f}, {max(xs):.1f}]  "
          f"y[{min(ys):.1f}, {max(ys):.1f}] (mm)")

    fig = plot(strokes, f"{title}  —  {len(strokes)} strokes, {len(pts)} points",
               numbers=args.numbers)
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"Saved figure to {args.save}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
