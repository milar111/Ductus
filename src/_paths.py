"""Resolve bare filenames after the 2026-09-06 restructure.

The repo root had reached 475 entries, so datasets moved to data/, checkpoints
to checkpoints/, generated line corpora to runs/lines/. But every command in
docs/TRAINING_LOG.md, every launcher in runs/scripts/, and every note in this
project names those files BARE -- "data/handwriting_clean.json", "checkpoints/recognizer2.pth",
"lad_REV.json". Rewriting all of that was the larger risk, so reads resolve
here instead.

Deliberately READ-ONLY and existence-gated:

  * a path containing a separator is never touched
  * a name that exists in the current directory is never touched
  * WRITES are never redirected -- a new output lands where the caller asked,
    which keeps `--out foo.json` behaving exactly as it always has

so the only behaviour that changes is a read that would otherwise have raised
FileNotFoundError.
"""
import builtins
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIRS = ("data", "data/derived", "data/snapshots", "checkpoints",
         "checkpoints/superseded", "runs/lines", "runs/logs", ".")
_installed = False


def resolve(path):
    p = os.fspath(path)
    if os.path.dirname(p) or os.path.exists(p):
        return path
    for d in _DIRS:
        cand = os.path.join(_ROOT, d, p)
        if os.path.exists(cand):
            return cand
    return path


def install():
    """Wrap builtins.open and torch.load so bare READS resolve. Idempotent."""
    global _installed
    if _installed:
        return
    _installed = True

    _open = builtins.open

    def open_(file, mode="r", *a, **kw):
        if isinstance(file, (str, bytes, os.PathLike)) and "r" in mode \
                and "w" not in mode and "a" not in mode and "x" not in mode:
            file = resolve(file)
        return _open(file, mode, *a, **kw)

    builtins.open = open_

    try:
        import torch
    except ImportError:
        return
    _load = torch.load

    def load_(f, *a, **kw):
        if isinstance(f, (str, bytes, os.PathLike)):
            f = resolve(f)
        return _load(f, *a, **kw)

    torch.load = load_
