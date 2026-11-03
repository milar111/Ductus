"""
export_vectors.py
-----------------
Load a trained handwriting synthesis model, generate the pen trajectory for a
CLI-supplied string, and write machine_instructions.txt: a clean, parseable
list of absolute coordinates + pen up/down commands for your embedded plotter.

Usage:
    python export_vectors.py "Hello World"
    python export_vectors.py "Hello World" --bias 1.0 --height 40 --out out.txt

Sampling bias (Graves eq. 61-63):
    Higher --bias  -> tighter distributions -> cleaner, more legible, less
    natural. For a physical plotter you usually want bias in [0.5, 2.0].
    0.0 = raw sampling (most natural, messiest).

Output format (machine_instructions.txt):
    Comment lines start with '#'. Data lines are:  x,y,pen
        x, y : absolute coordinates (millimetres after scaling)
        pen  : 1 = pen DOWN, draw a line to (x,y) from the previous point
               0 = pen UP, lift and travel to (x,y) (start of a new stroke)
    So in C/C++: split each non-'#' line on ',' -> [float x, float y, int pen].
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
import os
import sys

import numpy as np
import torch

from train_model import (HandwritingSynthesisModel, MODEL_PATH,
                         PRETRAINED_PATH, get_device)


def resolve_model_path(path):
    """Pick which checkpoint to export from, falling back to the pretrain base.

    handwriting_model.pth only exists once you have fine-tuned. Before that,
    silently exporting from a missing/stale file is worse than saying so.
    """
    if os.path.exists(path):
        return path
    # Checkpoints were filed into checkpoints/ (and checkpoints/superseded/)
    # on 2026-09-06 when the root hit 475 entries. A bare "REV_a050.pth" is
    # still what every log, script and note in this project writes, so resolve
    # it there rather than reprinting every command that has ever been run.
    if os.path.dirname(path) == "":
        for d in ("checkpoints", os.path.join("checkpoints", "superseded")):
            cand = os.path.join(d, path)
            if os.path.exists(cand):
                return cand
    if os.path.abspath(path) == os.path.abspath(MODEL_PATH) \
            and os.path.exists(PRETRAINED_PATH):
        print(f"NOTE: no {MODEL_PATH} yet (nothing fine-tuned), using "
              f"{PRETRAINED_PATH} instead.", file=sys.stderr)
        return PRETRAINED_PATH
    raise SystemExit(f"No model at {path}. Pretrain one first: "
                     f"python3 train_model.py")


def warn_if_not_personal(path, ckpt):
    """Flag a pretrain base being used where a fine-tuned model is expected."""
    if ckpt.get("mode") == "finetune":
        return
    if os.path.abspath(path) == os.path.abspath(MODEL_PATH):
        what = ("has no training-mode tag (saved by an older version)"
                if "mode" not in ckpt else "is a PRETRAIN checkpoint")
        print(f"WARNING: {path} {what}, so it writes generic IAM cursive, not "
              f"your handwriting. Re-run: python3 train_model.py --fine-tune "
              f"{PRETRAINED_PATH}", file=sys.stderr)


def load_model(path, device, kappa_rate=1.0):
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    if cfg.get("plan"):
        # per-character join plan through the soft window (src/plan_model.py)
        from plan_model import PlanSynthesisModel
        model = PlanSynthesisModel(cfg["vocab_size"], cfg["hidden"], cfg["mixtures"],
                                   cfg["attn"], layers=cfg.get("layers", 2)).to(device)
    elif cfg.get("context"):
        from context_model import ContextSynthesisModel
        model = ContextSynthesisModel(cfg["vocab_size"], cfg["hidden"], cfg["mixtures"],
                                      cfg["attn"], layers=cfg.get("layers", 2)).to(device)
    elif cfg.get("pointer"):
        # hard letter pointer instead of the soft window (src/pointer_model.py)
        from pointer_model import PointerSynthesisModel
        model = PointerSynthesisModel(cfg["vocab_size"], cfg["hidden"], cfg["mixtures"],
                                      cfg["attn"], layers=cfg.get("layers", 2)).to(device)
    else:
        model = HandwritingSynthesisModel(
            cfg["vocab_size"], hidden=cfg["hidden"],
            n_mix=cfg["mixtures"], n_attn=cfg["attn"],
            layers=cfg.get("layers", 2),
            style_dim=cfg.get("style_dim", 0),
            film=bool(cfg.get("film"))).to(device)
    model.load_state_dict(ckpt["model_state"])
    # Decoding-time attention speed; 1.0 reproduces every seed on record.
    model.kappa_rate = float(kappa_rate)
    model.eval()
    # A style-conditioned checkpoint carries the writer's style vector with it
    # (see interpolate.py --style-ref), so export needs no personal dataset on
    # disk -- which is what lets the public repo ship a usable model.
    if cfg.get("style_dim"):
        sv = ckpt.get("style_vec")
        if sv is None:
            print("WARNING: style-conditioned checkpoint has no baked "
                  "'style_vec'; generation will use the zero style vector "
                  "(a neutral, average hand). Re-bake it with interpolate.py "
                  "--style-ref.", file=sys.stderr)
            sv = torch.zeros(1, cfg["style_dim"])
        ckpt["style_tensor"] = torch.as_tensor(
            sv, dtype=torch.float32, device=device).reshape(1, -1)
    return model, ckpt


def encode_text(text, char_to_idx):
    idxs, kept = [], []
    for c in text:
        if c in char_to_idx:
            idxs.append(char_to_idx[c])
            kept.append(c)
        else:
            print(f"WARNING: character {c!r} not in training vocab; skipping.",
                  file=sys.stderr)
    if not idxs:
        raise SystemExit("None of the input characters are in the model vocab.")
    return idxs, "".join(kept)


def sample_bivariate(mu1, mu2, s1, s2, rho):
    """Draw one (dx, dy) from a single bivariate Gaussian component."""
    z1, z2 = np.random.randn(2)
    dx = mu1 + s1 * z1
    dy = mu2 + s2 * (rho * z1 + math_sqrt(1.0 - rho * rho) * z2)
    return dx, dy


def math_sqrt(v):
    return float(np.sqrt(max(v, 0.0)))


@torch.no_grad()
def prime_inputs(prime_points, mean, std, auto_scale=True):
    """Normalized (dx, dy, eos) rows for a real handwriting sample, for priming.

    Returned rows are fed to the network as if it had just written them itself
    (teacher forcing), which is what loads the writer's style into the LSTM
    state. See `generate(..., prime=...)`.

    `auto_scale` rescales the raw offsets so their spread matches what the
    CHECKPOINT was trained on, before normalising -- the same correction
    `recognizer.to_offsets` needs and for the same reason. Without it, priming a
    model trained on IAM (raw offset std ~41.8) with tablet-captured strokes
    (std ~7.2) feeds it offsets **6.6x too small**: the network watches a pen
    that barely moves for the whole priming sequence, which both attenuates the
    style signal and leaves the LSTM in a state it never saw in training.

    Measured, priming pretrained_long on this writer's hand, 12 texts x 3 seeds:

        without auto_scale   lean +0.015, 21/26 glyphs p=0.0025, acceptance 0/36
        (unprimed control)   lean -0.301,  5/26 glyphs,          acceptance 32/36

    -- the style transfer was already significant through a 6.6x attenuation,
    while legibility was destroyed. This is the same trap CLAUDE.md documents
    for the judge (CER 0.978 -> 0.084) and for rehearsal data. Note that the
    conclusion in TRAINING_LOG that priming "degrades the first word" and is
    "not currently useful" was reached with this bug present.
    """
    pts = np.asarray(prime_points, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    off = np.zeros((pts.shape[0], 2), dtype=np.float32)
    off[1:] = np.diff(pts[:, :2], axis=0)
    if auto_scale:
        sd = off[1:].std(axis=0)
        sd[sd < 1e-6] = 1.0
        off *= std / sd
    off = (off - mean) / std
    off[0] = 0.0
    return np.concatenate([off, pts[:, 3:4]], axis=1).astype(np.float32)


# HOW A DRAW ENDS. "graves" is the shipped rule and the default: stop once the
# attention window has passed the end of the text (phi[U] > max(phi[:U]) for 3
# consecutive steps) and roll back the confirmation points. It fires on the
# READING position, not on the pen, and the pen is usually still finishing the
# last letter: measured 2026-09-27, 701 of the 704 LSTM draws in the word click
# pool ended pen-DOWN, and 48.4% of read3_dq_self_e020's word-final letters are
# unfinished against 11.4% of his own (inner letters 8.1% vs his 8.0%).
#
# "lift": the same draw, ended at the model's OWN pen lift instead. Let s be
# the last point the graves cut keeps (s = past_mark - 1) and f = s + 2 the
# step the rule fires on. The draw ends at the FIRST u >= s with eos[u] == 1
# (point u kept, so it ends pen-up), provided u - s <= lift_cap; otherwise it
# falls back to exactly the graves cut. The graves output is therefore always
# a prefix of the lift output, and `lift_cap` is in EXTRA POINTS beyond the
# graves cut (extra = u - s).
#
# The look-back to s matters. The pilot (runs/scripts/letters_0927/
# stop_pilot.py) only looked for a lift from f + 1 on, so a lift during the
# three confirmation steps was ignored and the pen went on to draw a whole new
# stroke: that is where "turn" -> "turnr", "crowd" -> "crowdr", "shut" ->
# "shutr" and a stray bar after "borrowed" came from (4/192 pool draws, 3 of
# the 4 pilot draws over 24 extra points). The plan's cap of 16 was sized
# against those strays; with them fixed, the remaining long continuations on
# the 64 pool words (dev data, 768 draws at bias 0.75 and 0.9, runs/
# scratch_0927/fix/dev_tail*.py) are the last letter being FINISHED -- the s of
# rains/stairs/seats (17-22), the d of flickered (20), the e of phone/price/
# picture (29-31) -- and the first stray extra letter is at 41 ("covered" +
# "o"). Hence 32. Pilot, cap 40 steps: word-final unfinished 48.4% -> 6.8%,
# inner 8.1% -> 8.4%, 81 letters fixed against 1 broken, median 8 extra points.
STOP_MODES = ("graves", "lift")
LIFT_CAP = 32
# Noise for steps PAST max_steps comes from a second stream, seeded seed + 7,
# drawn in blocks of this many rows. Blocks keep the continuation independent of
# the cap (a smaller cap samples exactly the first rows of a larger one), and
# one block of 40 is the pilot's own draw, which it reproduces bit for bit.
LIFT_NOISE_BLOCK = 40
# generate(..., info=[]) / generate_batch(..., info=[]) append one of these per
# candidate: the rule never fired (ran to max_steps), the graves cut, the pen's
# own lift, or the lift fallback to the graves cut.
END_KINDS = ("never", "graves", "lift", "cap")

# generate_batch(..., join_force=...) keeps the pen DOWN across chosen letter
# boundaries (src/join_force.py decides which, from a writer profile; default
# None = off, bit-identical). Boundary k-1 -> k is "being crossed" while the
# soft window straddles it: the window's argmax has sat on k-1 for at least
# JF_PRE_INK steps (so k-1's own lead-in lift is never touched) and k already
# holds >= JF_THETA of the mass, or the argmax is on k and k-1 still holds
# >= JF_THETA. On those steps a sampled pen lift is set to pen-down, from the
# SAME uniform, so a forced draw and its unforced twin share every random
# number. Never once the end-of-text rule sees the window past the text, so
# both stop rules end exactly as before. The rule and both constants are the
# 2026-09-27 probe's (runs/scripts/letters_0927/joins_force.py): on `shed` the
# argmax moves onto h 2-5 steps BEFORE the s -> h lift with phi[s] 0.35-0.70
# still, so an argmax-only window misses the lift; forced boundaries came out
# joined 90% of the time (n 3331) by the join call of joins_lib.
JF_PRE_INK = 5
JF_THETA = 0.2


def _join_force_masks(join_force, B, U, device):
    """(next, prev) (B, U + 1) bool masks from a (U,) or (B, U) join_force
    array: next[b, c] = force c -> c+1, prev[b, c] = force c-1 -> c."""
    jf = torch.as_tensor(np.asarray(join_force, dtype=bool), device=device)
    if jf.dim() == 1:
        jf = jf.unsqueeze(0).expand(B, -1)
    if tuple(jf.shape) != (B, U):
        raise ValueError(f"join_force must have shape ({U},) or ({B}, {U}), got {tuple(jf.shape)}")
    nxt = torch.zeros(B, U + 1, dtype=torch.bool, device=device)
    prv = torch.zeros(B, U + 1, dtype=torch.bool, device=device)
    if U > 1:
        nxt[:, :U - 1] = jf[:, 1:]
    prv[:, :U] = jf
    return nxt, prv


# START_GUARD (generate_batch(end_min_per_char=...), whose default stays 0 = off;
# tools/write.py --start-guard, ON (K = 2) by default since his blind sheet 9,
# 2026-10-01; --start-guard 0 turns it off). Measured 2026-09-27 (runs/scratch_0928/diag_window.py, diag_for.log):
# on the FIRST step the soft window of every word briefly puts more mass past the
# end of the text than on any letter ("for": phi[U] 1.43 vs 1.13), and Graves' test
# fires if that holds for PAST_END_STEPS steps in a row. For the join-plan model it
# does on "for" (16/16 draws with the f joined, cut after 2 points: a slash), "was"
# 13/16, "fowl" 8/16; over the 342 words of the 60 held-out texts 1.04% of its draws
# end that early, read3_dq_self_e020 0.29% ("and" 11/16). Not letting the test count
# before 2 steps per character took both to 0/5472 draws (guard2_*.log). A letter
# takes ~39 points in his ink, so 2 per character never cuts a real ending.
START_GUARD = 2


def _check_stop(stop, lift_cap):
    if stop not in STOP_MODES:
        raise ValueError(f"stop must be one of {STOP_MODES}, got {stop!r}")
    if stop == "lift" and int(lift_cap) < 0:
        raise ValueError(f"lift_cap must be >= 0, got {lift_cap!r}")


def _lift_rows(stop, lift_cap):
    """Steps past max_steps a lift continuation may need: the rule fires at
    f <= max_steps - 1, so s <= max_steps - 3 and u <= s + lift_cap."""
    return max(0, int(lift_cap) - 2) if stop == "lift" else 0


def _lift_noise(seed, n):
    """(n, 4) noise rows for batched steps max_steps.. under stop='lift'.

    From a SECOND stream so the first max_steps rows of every candidate -- the
    whole of a graves draw -- are untouched by the flag."""
    rng = np.random.RandomState((int(seed) + 7) & 0x7FFFFFFF)
    blocks = []
    for _ in range(-(-int(n) // LIFT_NOISE_BLOCK)):
        blk = np.empty((LIFT_NOISE_BLOCK, 4), dtype=np.float32)
        blk[:, 0] = rng.rand(LIFT_NOISE_BLOCK)
        blk[:, 1:3] = rng.randn(LIFT_NOISE_BLOCK, 2)
        blk[:, 3] = rng.rand(LIFT_NOISE_BLOCK)
        blocks.append(blk)
    return np.concatenate(blocks)[:n]


def _warn_zero_plan(model, plan):
    """A plan checkpoint (src/plan_model.py) called without plan= generates with an ALL-ZERO
    plan, which training only ever showed it on spaces. Say so (once per call site) instead
    of scoring it silently; nothing changes for any other model."""
    if plan is None and getattr(model, "plan", False):
        import warnings
        warnings.warn("a join-plan checkpoint is generating WITHOUT plan=, i.e. with an all-zero plan it "
                      "never saw in training; pass plan= (plan_model.plan_from_joins)", RuntimeWarning, stacklevel=3)


@torch.no_grad()
def generate_batch(model, idxs, M, bias, max_steps, device, seeds,
                   style=None, chunk=None, bias_y=None, eos_scale=1.0,
                   stop="graves", lift_cap=LIFT_CAP, info=None, plan=None,
                   join_force=None, suppressed=None, end_min_per_char=0,
                   travel_steer=None, steered=None):
    """Generate len(seeds) INDEPENDENT candidates simultaneously.

    `travel_steer` (default None = off, the sampler exactly as before): a plan
    from src/stroke_steer.StrokeRule.plan -- per candidate, a target stroke
    count per character and the writer's start point of each later stroke. When
    a stroke of a steered letter ends and its target has more strokes, the next
    point (the pen-up travel) is set to that start point; the end-of-text test
    is held while a steered letter is incomplete, and a steered LAST letter ends
    the draw once it has its strokes (see stroke_steer.Steer). The model draws
    every stroke itself. `steered`, if a list, receives the number of steered
    travels per candidate. One host exchange per step, only for such texts.

    `end_min_per_char` (default 0 = off, the sampler exactly as before): the
    end-of-text test may not start counting before step end_min_per_char x
    len(idxs). See START_GUARD below for why (the plan model drew "for" as a
    2-point slash in 32/32 draws).

    `plan` (plan models only, src/plan_model.py): a (len(idxs), 6) join plan
    shared by every candidate, or (len(seeds), len(idxs), 6), one plan per
    candidate (sliced per chunk like join_force; tools/write.py gives every
    draw of a word its own sampled plan); None (default) calls the model
    exactly as before, which for a plan model means an all-zero plan.

    `join_force` (any model): a (len(idxs),) bool array shared by every
    candidate, or (len(seeds), len(idxs)) per candidate; entry k True keeps
    the pen down across the boundary k-1 -> k (see JF_PRE_INK above;
    src/join_force.py builds it from a writer profile). None (default) is the
    sampler exactly as before. `suppressed`, if a list, receives the number
    of pen lifts suppressed per candidate.

    The retry loop in export_vectors is embarrassingly parallel -- every
    candidate is the same text under a different seed -- but it has always run
    one at a time. That is the wrong shape for this model: generation is
    synchronization-bound, not compute-bound (2647 us/step of which only 208 us
    is model.step()), and the training loop measured batch size as nearly free
    (0.866 s/batch at 128 vs 0.863 at 384). So N candidates cost close to what
    one costs, and a 200-attempt line becomes ~7 batched rounds.

    REPRODUCIBILITY, and how it differs from generate().
    This CANNOT be bit-identical to the sequential path. generate() runs one
    candidate's RNG stream to completion; batching interleaves them, so the
    draws land in a different order. Rather than pretend otherwise, each
    candidate's noise is pre-drawn from ITS OWN seed:

        u_pi, z1, z2, u_eos   per candidate, per step

    which makes a candidate's output depend only on its seed and the batch
    SIZE -- not on its position in the batch, not on which other seeds
    accompany it. Component selection uses an explicit inverse-CDF on u_pi
    instead of torch.multinomial for the same reason: multinomial consumes the
    global RNG in a batch-dependent way.

    Batch SIZE is the exception, and it depends on the checkpoint: a different
    size can take a different matmul kernel path and change the float rounding.
    Measured 2026-09-27 on CPU ("quiet vex", seeds 100-115, each chunk size
    against one batch of 16; runs/scratch_0927/fix/verify_batchsize.py):
    batch 1 differs on every model tested (read3_dq_self_e020,
    pretrained_model, V2_R0_a050); batch 2 also differs on the hidden-400
    V2_R0_a050, and so does the 2-seed tail of chunk=7 there; batches 4 and 8
    were bit-identical on all three. The differences were rounding only (same
    length and pen lifts, 16/16 in every case). So a draw is bit-exact across
    batch position and batch-mates; to reproduce one, use the same batch size
    (and the same `chunk`).

    So: batched results are reproducible among themselves, but DIFFERENT from
    generate() for the same nominal seed. Every
    seed recorded in TRAINING_LOG belongs to the sequential path, which is
    unchanged and remains the reference. Use this for new work, not for
    reproducing old results.

    Returns a list of offset lists, same format and semantics as generate(),
    in the order of `seeds`.

    `stop` is "graves" (default, unchanged) or "lift" (see STOP_MODES above).
    Under "lift" the first max_steps noise rows are the same as under
    "graves", so the lift draw is the graves draw plus a continuation; a
    candidate whose rule never fires stops at max_steps exactly as before.
    `info`, if a list, receives one END_KINDS entry per candidate.
    """
    _check_stop(stop, lift_cap)
    if plan is not None and not getattr(model, "plan", False):
        raise ValueError("plan= needs a plan model (a --plan checkpoint, src/plan_model.py)")
    _warn_zero_plan(model, plan)
    if getattr(model, "pointer", False):
        if stop != "graves":
            raise ValueError("stop='lift' is not implemented for pointer models; "
                             "their line ends when the pointer passes the last letter")
        if join_force is not None:
            raise ValueError("join_force is not implemented for pointer models")
        if travel_steer is not None:
            raise ValueError("travel_steer is not implemented for pointer models")
        from pointer_model import generate_batch_pointer
        res = generate_batch_pointer(model, idxs, M, bias, max_steps, device, seeds,
                                     chunk=chunk, bias_y=bias_y, eos_scale=eos_scale)
        if info is not None:
            info.extend("never" if len(o) >= max_steps else "graves" for o in res)
        return res
    if chunk is not None and len(seeds) > chunk:
        out = []
        jf_all = None if join_force is None else np.asarray(join_force, dtype=bool)
        # a per-candidate (len(seeds), U, 6) plan is sliced like join_force; a
        # shared (U, 6) plan is passed on as the same object, as before
        pl_all = None if plan is None else np.asarray(plan, dtype=np.float32)
        for i in range(0, len(seeds), chunk):
            jf = jf_all if (jf_all is None or jf_all.ndim == 1) else jf_all[i:i + chunk]
            pl = plan if (pl_all is None or pl_all.ndim != 3) else pl_all[i:i + chunk]
            ts_kw = {}
            if travel_steer is not None:    # per-candidate arrays, sliced like join_force
                from stroke_steer import slice_plan
                ts_kw = {"travel_steer": (travel_steer if np.asarray(travel_steer["n"]).ndim == 1
                                          else slice_plan(travel_steer, i, i + chunk)), "steered": steered}
            out.extend(generate_batch(model, idxs, M, bias, max_steps, device,
                                      seeds[i:i + chunk], style=style,
                                      bias_y=bias_y, eos_scale=eos_scale,
                                      stop=stop, lift_cap=lift_cap, info=info,
                                      plan=pl, join_force=jf, suppressed=suppressed,
                                      end_min_per_char=end_min_per_char, **ts_kw))
        return out

    B = len(seeds)
    V, U = model.vocab_size, len(idxs)
    lift = stop == "lift"
    cap = int(lift_cap)
    # Rows past max_steps exist only for a lift continuation; graves has none.
    n_rows = max_steps + _lift_rows(stop, lift_cap)

    # Same all-zero padding row as generate(): contributes nothing to
    # w = phi @ onehot, exists so phi[U] can be read for the termination test.
    onehot = torch.zeros(B, U + 1, V, device=device)
    for j, idx in enumerate(idxs):
        onehot[:, j, idx] = 1.0
    tmask = torch.ones(B, U + 1, device=device)

    # Pre-draw every candidate's noise from its own seed, on CPU with numpy so
    # the stream is identical regardless of device or torch version.
    noise = np.empty((B, n_rows, 4), dtype=np.float32)
    for k, sd in enumerate(seeds):
        rng = np.random.RandomState(int(sd) & 0x7FFFFFFF)
        noise[k, :max_steps, 0] = rng.rand(max_steps)          # component choice
        noise[k, :max_steps, 1:3] = rng.randn(max_steps, 2)    # bivariate
        noise[k, :max_steps, 3] = rng.rand(max_steps)          # eos
        if n_rows > max_steps:
            noise[k, max_steps:] = _lift_noise(sd, n_rows - max_steps)
    noise_t = torch.from_numpy(noise).to(device)

    state = model.init_states(B, device)
    x = torch.zeros(B, 3, device=device)
    sty = None if style is None else (style.expand(B, -1) if style.dim() == 2
                                      else style.unsqueeze(0).expand(B, -1))
    step_kw = {}
    if plan is not None:
        from plan_model import plan_tensor
        step_kw["plan"] = plan_tensor(plan, B, U, device)

    # Everything stays on the device and comes back in ONE transfer at the end.
    #
    # The first version synced (B, 5) floats to the host EVERY timestep and ran
    # a B-iteration Python loop to append offsets and update termination
    # counters -- ~18,600 Python iterations for a 37-character line at batch 16,
    # which dominated once the model work itself was batched. (torch.compile on
    # step() measured 0.95x, i.e. no help, precisely because the remaining cost
    # was this bookkeeping rather than the kernels.) The termination test is now
    # vectorised and the only per-step sync is a cheap any() for the early exit.
    PAST_END_STEPS = 3
    buf = torch.zeros(B, n_rows, 3, device=device)
    alive = torch.ones(B, dtype=torch.bool, device=device)
    past_run = torch.zeros(B, dtype=torch.int32, device=device)
    past_mark = torch.full((B,), -1, dtype=torch.long, device=device)
    end_at = torch.full((B,), max_steps, dtype=torch.long, device=device)
    # stop="lift" only. `fired`: the rule has fired and the candidate now waits
    # for its own pen lift (never set under "graves"). `first_lift`: the first
    # step of the CURRENT beyond-run whose point lifted the pen, -1 if none;
    # the run starts at s = past_mark - 1, so at firing it is the look-back.
    # `kind`: index into END_KINDS.
    fired = torch.zeros(B, dtype=torch.bool, device=device)
    first_lift = torch.full((B,), -1, dtype=torch.long, device=device)
    kind = torch.zeros(B, dtype=torch.long, device=device)
    # join_force only (see JF_PRE_INK): the window's current argmax letter,
    # how many steps it has sat there, and lifts suppressed per candidate.
    jf_on = join_force is not None
    if jf_on:
        jf_next, jf_prev = _join_force_masks(join_force, B, U, device)
        jf_cur = torch.zeros(B, dtype=torch.long, device=device)
        jf_run = torch.zeros(B, dtype=torch.long, device=device)
        jf_n = torch.zeros(B, dtype=torch.long, device=device)
        jf_ar = torch.arange(B, device=device)
    # travel_steer only (src/stroke_steer.py): per-candidate stroke bookkeeping on the
    # host in float64; `ts_hold` holds the end-of-text test, `ts_done` ends the draw.
    ts_on = travel_steer is not None
    if ts_on:
        from stroke_steer import Steer
        ts = Steer(travel_steer, B, U)

    for t in range(n_rows):
        out, state, phi = model.step(x, onehot, tmask, state, sty, **step_kw)
        eos_hat, rest = out[:, 0], out[:, 1:]
        pi_hat, mu1, mu2, s1_hat, s2_hat, rho_hat = torch.split(rest, M, dim=1)

        # see generate() for why sigma2 gets its own bias
        by = bias if bias_y is None else bias_y
        pi = torch.softmax(pi_hat * (1.0 + bias), dim=-1)
        s1 = torch.exp(s1_hat - bias)
        s2 = torch.exp(s2_hat - by)
        rho = torch.tanh(rho_hat)
        eos_p = torch.sigmoid(eos_hat)

        n = noise_t[:, t]
        # inverse CDF on a per-candidate uniform -- deterministic and
        # batch-independent, unlike torch.multinomial
        cdf = torch.cumsum(pi, dim=1)
        m = torch.searchsorted(cdf, n[:, :1].clamp(max=1.0 - 1e-6)).clamp(max=M - 1)

        g = lambda v: v.gather(1, m).squeeze(1)
        mu1_m, mu2_m, s1_m, s2_m, rho_m = g(mu1), g(mu2), g(s1), g(s2), g(rho)
        z1, z2 = n[:, 1], n[:, 2]
        dx = mu1_m + s1_m * z1
        dy = mu2_m + s2_m * (rho_m * z1 + torch.sqrt((1 - rho_m ** 2).clamp(min=0)) * z2)
        # `eos_scale` multiplies the pen-LIFT probability. At 1.0 this is
        # exactly the trained sampler and the output is bit-identical. Below
        # 1.0 the pen stays down longer.
        #
        # Why the knob exists: measured over 45 words he has written, the model
        # draws the SAME ink per character as he does (path length 5.363
        # x-heights against his 5.361, ratio 1.00) but uses 1.36x as many
        # STROKES (0.815 per character against 0.598). It is not leaving
        # letters unfinished -- it is breaking them into more pieces, which is
        # what Daniel sees as "mid letter the pen lifts off and then continues".
        eos = (n[:, 3] < eos_p * eos_scale).float()
        if jf_on:
            ph = phi[:, :U]
            c_now = ph.argmax(dim=1)
            jf_run = torch.where(c_now != jf_cur, torch.zeros_like(jf_run), jf_run + 1)
            jf_cur = c_now
            m_prev = ph.gather(1, (jf_cur - 1).clamp(min=0).unsqueeze(1)).squeeze(1) * (jf_cur > 0)
            m_next = ph.gather(1, (jf_cur + 1).clamp(max=U - 1).unsqueeze(1)).squeeze(1) * (jf_cur < U - 1)
            supp = ((jf_next[jf_ar, jf_cur] & (jf_run >= JF_PRE_INK) & (m_next >= JF_THETA))
                    | (jf_prev[jf_ar, jf_cur] & (m_prev >= JF_THETA)))
            supp = supp & ~(phi[:, U] > ph.max(dim=1).values) & ~fired
            jf_n += (supp & (eos > 0.5) & alive).long()
            eos = torch.where(supp, torch.zeros_like(eos), eos)
        if ts_on:
            h = torch.stack([dx, dy, eos, phi[:, :U].argmax(dim=1).to(dx.dtype), alive.to(dx.dtype)],
                            dim=1).cpu().numpy()
            ndx, ndy, neos, hold, comp = ts.step(h[:, 0], h[:, 1], h[:, 2], h[:, 3].astype(np.int64),
                                                 h[:, 4] > 0.5)
            back_t = torch.from_numpy(np.column_stack([ndx, ndy, neos, hold, comp]).astype(np.float32)).to(device)
            dx, dy, eos = back_t[:, 0], back_t[:, 1], back_t[:, 2]
            ts_hold, ts_done = back_t[:, 3] > 0.5, back_t[:, 4] > 0.5

        buf[:, t, 0] = dx
        buf[:, t, 1] = dy
        buf[:, t, 2] = eos

        # Graves' termination test, vectorised over the batch. Same logic as
        # the sequential path: the condition must HOLD for PAST_END_STEPS
        # consecutive steps, and the points drawn during those confirmation
        # steps are rolled back -- they land past the end of the text as a
        # floating speck, which is the artefact the test exists to remove.
        beyond = phi[:, U] > phi[:, :U].max(dim=1).values
        if end_min_per_char and t < end_min_per_char * U:
            beyond = torch.zeros_like(beyond)     # START_GUARD: no end test yet
        if ts_on:
            beyond = beyond & ~ts_hold            # a steered letter is still incomplete
        # `~fired` freezes past_mark once a lift candidate has fired, so its
        # fallback is exactly the graves cut. Always true under "graves".
        starting = beyond & (past_run == 0) & alive & ~fired
        # t + 1, not t: the host version recorded len(offsets) AFTER appending
        # the current point, so the slice kept indices 0..t inclusive. Using t
        # here dropped one point from every line -- visible as the mean length
        # falling by exactly 1.0.
        past_mark = torch.where(starting, torch.full_like(past_mark, t + 1), past_mark)
        past_run = torch.where(beyond, past_run + 1, torch.zeros_like(past_run))
        done = alive & ~fired & beyond & (past_run >= PAST_END_STEPS)
        if lift:
            # Look-back bookkeeping: remember the first lift inside the current
            # run (the run began at s, the last point graves keeps); forget it
            # when the run breaks. A run starts only after a non-beyond step,
            # which has already reset it to -1.
            first_lift = torch.where(beyond & ~fired & (first_lift < 0) & (eos > 0.5),
                                     torch.full_like(first_lift, t), first_lift)
            first_lift = torch.where(beyond | fired, first_lift,
                                     torch.full_like(first_lift, -1))
            s_last = past_mark - 1
            # Candidates that fired on an EARLIER step: end at this point if it
            # lifts the pen, else give up once u - s would exceed the cap.
            waiting = alive & fired
            lifted = waiting & (eos > 0.5)
            if ts_on:
                lifted = lifted & ~ts_hold        # a held letter's own lifts are not the end
            gave_up = waiting & ~lifted & (t - s_last >= cap)
            if ts_on:
                gave_up = gave_up & ~ts_hold
            # Candidates firing NOW: the pen may already have lifted at s..f.
            back = done & (first_lift >= 0) & (first_lift - s_last <= cap)
            now_up = done & ~back & (t - s_last >= cap)   # only when cap <= 2
            end_at = torch.where(lifted, torch.full_like(end_at, t + 1), end_at)
            end_at = torch.where(back, first_lift + 1, end_at)
            end_at = torch.where(gave_up | now_up, past_mark, end_at)
            kind = torch.where(lifted | back, torch.full_like(kind, 2), kind)
            kind = torch.where(gave_up | now_up, torch.full_like(kind, 3), kind)
            alive = alive & ~lifted & ~gave_up & ~back & ~now_up
            fired = fired | (done & ~back & ~now_up)
            if t == max_steps - 1:
                alive = alive & fired       # never fired: max_steps, as graves
        else:
            end_at = torch.where(done, past_mark, end_at)
            alive = alive & ~done
        if ts_on:
            # the text's last letter is steered and has all its target strokes: end here
            fin = ts_done & alive
            end_at = torch.where(fin, torch.full_like(end_at, t + 1), end_at)
            kind = torch.where(fin, torch.full_like(kind, 2), kind)
            alive = alive & ~fin
        if not bool(alive.any()):
            break
        x = torch.stack([dx, dy, eos], dim=1)

    # ONE transfer for the whole batch, after the loop.
    host = buf[:, :t + 1].cpu().numpy()
    ends = end_at.clamp(max=t + 1).cpu().numpy()
    if suppressed is not None:
        suppressed.extend(jf_n.cpu().tolist() if jf_on else [0] * B)
    if steered is not None:
        steered.extend(ts.travels.tolist() if ts_on else [0] * B)
    if info is not None:
        if lift:
            info.extend(END_KINDS[k_] for k_ in kind.cpu().tolist())
        else:
            # graves: a fired draw ends at s + 1 <= max_steps - 2
            info.extend("never" if int(e_) >= max_steps else "graves" for e_ in ends)
    return [[(float(a), float(b), int(c)) for a, b, c in host[k, :int(ends[k])]]
            for k in range(B)]


@torch.no_grad()
def generate(model, idxs, M, bias, max_steps, device, prime=None, style=None,
             bias_y=None, stop="graves", lift_cap=LIFT_CAP,
             prime_travel_fix=False, info=None, plan=None):
    """One candidate from the global RNG stream. `stop` / `lift_cap`: see
    STOP_MODES; under "lift" the continuation keeps drawing from the same
    stream, so every step before the old stop is unchanged. `prime_travel_fix`:
    see the end of this function; it only affects primed samples. `info`, if a
    list, receives this candidate's END_KINDS entry. `plan` (plan models only):
    a (len(idxs), 6) join plan -- when priming, the prime's characters get an
    all-zero plan -- or a plan for prime + text together; None (default)
    calls the model exactly as before."""
    _check_stop(stop, lift_cap)
    if plan is not None and not getattr(model, "plan", False):
        raise ValueError("plan= needs a plan model (a --plan checkpoint, src/plan_model.py)")
    _warn_zero_plan(model, plan)
    if getattr(model, "pointer", False):
        # The pointer model has no soft window to prime and one batched sampler;
        # one candidate, seeded from the global numpy stream like this path.
        if prime is not None:
            raise SystemExit("priming is not implemented for pointer models")
        if stop != "graves":
            raise ValueError("stop='lift' is not implemented for pointer models; "
                             "their line ends when the pointer passes the last letter")
        from pointer_model import generate_batch_pointer
        res = generate_batch_pointer(model, idxs, M, bias, max_steps, device,
                                     [int(np.random.randint(0, 2 ** 31 - 1))],
                                     bias_y=bias_y)[0]
        if info is not None:
            info.append("never" if len(res) >= max_steps else "graves")
        return res
    vocab_size = model.vocab_size

    # PRIMED SAMPLING (Graves 2013 section 5.5).
    #
    # The character sequence handed to the window is the priming text
    # CONCATENATED with the text to write -- exactly as the reference
    # implementation does it (`c_p = str(c_p) + " " + cs`). The pen inputs are
    # then clamped to the real strokes for the priming portion, so by the time
    # free running starts the LSTM state holds the writer's slant, descender
    # shape, letter width and spacing rhythm, and the attention window sits
    # naturally at the join between the two texts.
    #
    # An earlier version of this reset kappa to zero and swapped the window
    # onto the new text alone. That is wrong and measurably damaged legibility:
    # the LSTM was mid-flow in the writer's hand while attention was yanked
    # back to position 0 of a different string, so the two disagreed about
    # which character was being drawn. Attention must run CONTINUOUSLY through
    # the concatenated sequence.
    prime_off = None
    if prime is not None:
        prime_off, prime_idxs = prime
        full_idxs = list(prime_idxs) + list(idxs)
    else:
        full_idxs = list(idxs)
    U = len(full_idxs)

    # One EXTRA all-zero row past the text (index U). The window vector is
    # w = phi @ onehot, so an all-zero row contributes exactly nothing -- the
    # generated strokes are bit-identical to an unpadded run. What it buys is
    # phi[U]: the attention weight at the position just past the last
    # character, which is precisely what Graves' termination test needs.
    onehot = torch.zeros(1, U + 1, vocab_size, device=device)
    for j, idx in enumerate(full_idxs):
        onehot[0, j, idx] = 1.0
    tmask = torch.ones(1, U + 1, device=device)

    state = model.init_states(1, device)
    x = torch.zeros(1, 3, device=device)        # start token
    step_kw = {}
    if plan is not None:
        from plan_model import plan_tensor, PLAN_DIM
        plan = np.asarray(plan, dtype=np.float32)
        if prime_off is not None and len(plan) == len(idxs):
            plan = np.concatenate([np.zeros((U - len(idxs), PLAN_DIM), np.float32), plan])
        step_kw["plan"] = plan_tensor(plan, 1, U, device)

    if prime_off is not None:
        for t in range(prime_off.shape[0]):
            _, state, _ = model.step(x, onehot, tmask, state, style, **step_kw)
            x = torch.tensor(prime_off[t:t+1], dtype=torch.float32, device=device)

    offsets = []                                # (dx, dy, eos) in normalized space
    past_end_run = 0                            # consecutive steps past the end
    past_end_mark = None                        # len(offsets) when the run began
    PAST_END_STEPS = 3                          # ...required before we believe it
    lift = stop == "lift"
    cap = int(lift_cap)
    fired_at = None                             # stop="lift": step the rule fired
    end_kind = "never"

    for t in range(max_steps + _lift_rows(stop, lift_cap)):
        out, state, phi = model.step(x, onehot, tmask, state, style, **step_kw)
        out = out[0]                            # (1 + 6M,)

        eos_hat = out[0]
        rest = out[1:]
        pi_hat, mu1, mu2, s1_hat, s2_hat, rho_hat = torch.split(rest, M)

        # Apply sampling bias. `bias_y`, when given, biases sigma2 (the
        # ACROSS-line axis) separately from sigma1 (along the line).
        #
        # Why the split exists. Measured on the same sentence and seed, a
        # fine-tune inverts the base model's pen anisotropy: sigma1 falls 43%
        # (0.0328 -> 0.0188) while sigma2 RISES 82% (0.0220 -> 0.0400), so the
        # x:y ratio flips from 1.49 to 0.47 and the pen crawls forward while
        # wobbling across the line. Graves' single bias multiplies BOTH sigmas
        # by exp(-bias), so it cannot correct a ratio -- and a uniform sweep on
        # a fine-tune measured 30% / 30% / 10% / 10% at bias 0.75 / 1.25 / 1.75
        # / 2.25, i.e. the shared knob is already at its optimum and only
        # hurts from there. This one is not shared.
        by = bias if bias_y is None else bias_y
        pi = torch.softmax(pi_hat * (1.0 + bias), dim=-1)
        s1 = torch.exp(s1_hat - bias)
        s2 = torch.exp(s2_hat - by)
        rho = torch.tanh(rho_hat)
        eos_p = torch.sigmoid(eos_hat)

        # ONE device->host transfer per step, not nine.
        #
        # This loop was measured (decoding-composition study) at 2647 us/step,
        # of which model.step() is only 208 us (8%). The rest was
        # SYNCHRONIZATION: `multinomial().item()`, five `float(param[m])`, the
        # `float(eos_p)`, and the two `float()` calls in the termination test
        # below -- nine separate stalls waiting on the GPU per timestep. So
        # generation is synchronization-bound, NOT dispatch-bound like the
        # training loop (see CLAUDE.md); the fix is to pack every scalar the
        # Python side needs into one tensor and fetch it once.
        #
        # The component index stays on the device and is applied with gather,
        # so `m` never has to come back just to index five more tensors.
        #
        # RNG ORDER IS LOAD-BEARING and unchanged: torch.multinomial, then
        # np.random.randn(2) inside sample_bivariate, then np.random.rand() for
        # eos. Every seed recorded anywhere in this project reproduces only if
        # those three keep firing in that order, so the transfer is inserted
        # BETWEEN the torch draw and the numpy draws, never around them.
        m_t = torch.multinomial(pi, 1)
        packed = torch.cat([
            mu1.gather(0, m_t), mu2.gather(0, m_t), s1.gather(0, m_t),
            s2.gather(0, m_t), rho.gather(0, m_t),
            eos_p.reshape(1),
            phi[0][U].reshape(1), phi[0][:U].max().reshape(1),
        ]).cpu().numpy()
        mu1_m, mu2_m, s1_m, s2_m, rho_m, eos_prob, beyond, inside = \
            (float(v) for v in packed)

        dx, dy = sample_bivariate(mu1_m, mu2_m, s1_m, s2_m, rho_m)
        eos = 1 if np.random.rand() < eos_prob else 0
        offsets.append((dx, dy, eos))

        x = torch.tensor([[dx, dy, float(eos)]], dtype=torch.float32, device=device)

        # Graves' termination test: the network has finished when the attention
        # window has swept PAST the text, i.e. when the weight at the position
        # just beyond the last character exceeds the weight on every real
        # character.
        #
        # The previous test was `kappa.min() > U + 1` -- requiring ALL K
        # Gaussian components to individually clear the end. kappa is strictly
        # monotonic (kappa_prev + exp(k_hat), always > 0) but a component with
        # negligible weight in phi crawls forward by almost nothing, so one
        # barely-used component could block termination for hundreds of steps
        # after the model had genuinely finished writing. The pen kept sampling
        # with nothing left to say, producing a jittery near-zero-movement tail
        # (a stray loop after the last letter, or floating dots over an earlier
        # one).
        #
        # An attention-weighted MEAN character position does not work as a
        # replacement: it is a weighted average over indices 0..U-1, so it
        # saturates just below U-1 and can never signal "past the end". Worse,
        # once the window does move past the text, phi's total mass collapses
        # (measured: ~1-4 while writing, ~0.01 after) and the mean becomes
        # noise divided by ~zero -- which is what made an earlier attempt at
        # this look like "attention instability" when it was really just a
        # degenerate ratio. Tested on "Hello World": that mean-based test fired
        # at step 279, mid-'d', truncating the final letter; this one fires at
        # step 318, after the 'd' is complete.
        # Require the condition to HOLD for a few consecutive steps. During the
        # first few steps the window has not locked onto the text yet and the
        # whole phi vector is tiny, so the comparison can flip on noise: the
        # old corrupt-corpus checkpoint spuriously satisfies it at step 3
        # (beyond=0.391 vs inside=0.375, both ~10x smaller than the ~2-4 seen
        # once writing is underway) and then un-satisfies it at step 4. A real
        # termination does not blink -- it grows monotonically (measured on
        # "Hello World": 1.12, 1.38, 1.70, 2.02 over steps 318-321). Three in a
        # row separates the two at a cost of ~2 extra points.
        # The confirmation steps are for DECIDING, not for drawing: the points
        # sampled during them are already past the end of the text, and if kept
        # they land as a floating speck a few mm past the last letter -- the
        # very artefact this stop condition exists to remove. So remember how
        # much output existed when the run started and roll back to it.
        # NOTE on very short text: a ONE-character string is out of
        # distribution (IAM lines average 29 chars) and the model races the
        # window straight past it -- measured on "L", kappa goes 1.1, 3.8,
        # 8.8, 14.7 over four steps, so this test correctly fires almost
        # immediately and ~nothing is drawn. That is the model being asked for
        # something it never saw, NOT a bug in the stop condition; guarding the
        # test on kappa having "arrived" changes nothing, because kappa is
        # already past 1 after a single step. Export whole words.
        # `beyond` and `inside` came back in the packed transfer above, so this
        # test costs no additional sync.
        if fired_at is not None:
            # stop="lift": the rule fired on an earlier step, so the text is
            # read but the pen may still be on the last letter. Keep this point
            # and stop at the pen's own lift, or take the graves cut once the
            # continuation would pass lift_cap extra points (see STOP_MODES).
            # offsets[past_end_mark - 1] is s, the last point graves keeps.
            if eos == 1:
                end_kind = "lift"
                break
            if t - (past_end_mark - 1) >= cap:
                del offsets[past_end_mark:]
                end_kind = "cap"
                break
            continue
        if beyond > inside:
            if past_end_run == 0:
                past_end_mark = len(offsets)
            past_end_run += 1
            if past_end_run >= PAST_END_STEPS:
                if not lift:
                    del offsets[past_end_mark:]
                    end_kind = "graves"
                    break
                # Look back first: the pen may already have lifted on s..t
                # (the last kept point or a confirmation step). End there.
                s_last = past_end_mark - 1
                u = next((i for i in range(s_last, len(offsets))
                          if offsets[i][2] == 1), None)
                if u is not None and u - s_last <= cap:
                    del offsets[u + 1:]
                    end_kind = "lift"
                    break
                if t - s_last >= cap:           # only when cap <= 2
                    del offsets[past_end_mark:]
                    end_kind = "cap"
                    break
                fired_at = t
        else:
            past_end_run = 0
            past_end_mark = None
        if lift and fired_at is None and t + 1 >= max_steps:
            break                               # never fired: max_steps, as graves

    if offsets and prime is not None:
        # Drop the LEADING TRAVEL after priming.
        #
        # Priming leaves the pen wherever the real sample finished, so the first
        # thing the network does is move across to where the new text starts.
        # That move lands inside the first stroke, and the renderer draws it as
        # a long line running into the first letter -- which read as "priming
        # mangles the first word" until it was measured. On a primed sample it
        # is unmistakable: median step 1.71 px, and the travel step 65.89 px,
        # 38x larger, terminated by an eos one or two points in.
        #
        # So: if the first stroke is short AND contains a step far above the
        # sample's typical one, it is travel rather than ink, and pen-up travel
        # between strokes is implicit in this format -- it must not be drawn.
        first_eos = next((i for i, o in enumerate(offsets) if o[2] == 1), None)
        if first_eos is not None and first_eos <= 3 and len(offsets) > first_eos + 2:
            steps = np.hypot([o[0] for o in offsets], [o[1] for o in offsets])
            med = float(np.median(steps[first_eos + 1:]))
            if med > 0 and steps[:first_eos + 1].max() > 5.0 * med:
                offsets = offsets[first_eos + 1:]

    if offsets:
        # Training sequences begin with a ZERO offset -- the point at which the
        # pen first lands. Emit it here too, or the first stroke silently loses
        # its starting sample and begins one point late.
        #
        # EXCEPT after priming (`prime_travel_fix`, off by default so recorded
        # primed outputs reproduce). There the pen has already landed: the
        # prime ends on a lift, so the first generated point is itself a stroke
        # START and its offset is the pen-UP travel from where the prime ended.
        # A pen-DOWN zero point in front of it draws that travel as ink --
        # measured 2026-09-27, 59 of the 64 "+prime" drawings in the word click
        # pool began with that stray line, and it is what his clicks on that
        # arm were judging. Unprimed output is identical either way.
        if not (prime_travel_fix and prime is not None):
            offsets.insert(0, (0.0, 0.0, 0))
        dx, dy, _ = offsets[-1]
        offsets[-1] = (dx, dy, 1)               # force final pen-up
    if info is not None:
        info.append(end_kind)
    return offsets


def to_absolute(offsets, mean, std, target_height, margin, flip_y,
                ref_height=None, deskew=True):
    """Denormalize offsets, integrate to absolute coords, scale & translate.

    `ref_height` is the checkpoint's median training-line height, in the same
    raw units the offsets denormalize back into. Using it makes --height mean a
    FIXED physical letter size: scaling by the generated line's own bounding box
    instead would stretch a string with no ascenders or descenders ("arm") to
    roughly 3x the size of one that has them ("Hello World").
    """
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    off = np.array([[o[0], o[1]] for o in offsets], dtype=np.float32)
    eos = np.array([o[2] for o in offsets], dtype=np.int32)

    off = off * std + mean                      # back to pixel-space offsets
    abs_xy = np.cumsum(off, axis=0)

    if flip_y:
        abs_xy[:, 1] = -abs_xy[:, 1]            # screen y-down -> plotter y-up

    if ref_height and ref_height > 1e-6:
        height = float(ref_height)              # content-independent (preferred)
    else:                                       # pre-ref_height checkpoint
        span = abs_xy.max(axis=0) - abs_xy.min(axis=0)
        height = float(span[1]) if span[1] > 1e-6 else 1.0
    scale = target_height / height
    abs_xy *= scale

    # Trim degenerate trailing marks, now that coordinates are in millimetres.
    # Even with a correct stop test, a sample can end with the pen travelling
    # somewhere and then drawing essentially nothing. Two shapes of this were
    # measured: a stroke of a single point (pen travels there and never draws --
    # no ink at all, but it still shows up in a preview as a stray pen-land
    # marker, which is what reads as a "floating dot"), and a 2-3 point stroke
    # spanning 0.00-0.03 mm, which at 102.4 steps/mm is a 0-3 step twitch that
    # leaves a blot on paper.
    #
    # A real full stop or i-dot is an order of magnitude larger -- measured
    # 0.23-0.39 mm at --height 40 -- so a threshold of 0.2% of the line height
    # (0.08 mm there) sits in the gap with ~3x margin below a genuine dot and
    # ~3x above the noise. Scaling it to target_height keeps that separation at
    # any output size. Loop, because a sample can end with several of these.
    min_ink = 0.002 * target_height
    while len(abs_xy) >= 2:
        j = len(abs_xy) - 1                     # start of the final stroke:
        while j > 0 and eos[j - 1] != 1:        # the point after the last eos
            j -= 1
        if j == 0:                              # only one stroke -- never drop it
            break
        seg = abs_xy[j:]
        drawn = (float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
                 if len(seg) > 1 else 0.0)
        if drawn >= min_ink:
            break
        abs_xy = abs_xy[:j]
        eos = eos[:j]

    if deskew:
        # LEVEL THE BASELINE.
        #
        # Generated lines drift uphill: measured over 60 samples, this writer's
        # own hand tilts 0.34 deg, the pretrained base 0.99, and fine-tunes
        # 1.1-2.6. The drift is an accumulation of a tiny bias in dy over ~1000
        # integrated steps, so it grows with line length and is the single most
        # visible way generated text stops looking handwritten.
        #
        # Correct it with a rigid rotation about the centroid -- letter shapes,
        # slant and spacing are all preserved exactly; only the line's overall
        # inclination changes. The angle is fitted through the LOWEST ink in each
        # vertical slice (the baseline), not through all points, so descenders
        # and ascenders do not drag the fit.
        x, y = abs_xy[:, 0], abs_xy[:, 1]
        if x.max() - x.min() > 1e-6:
            bins = np.linspace(x.min(), x.max(), 24)
            idx = np.digitize(x, bins)
            lo = [(x[idx == b].mean(), np.percentile(y[idx == b], 5))
                  for b in range(1, len(bins)) if (idx == b).sum() > 3]
            if len(lo) >= 6:
                lo = np.asarray(lo)
                slope = float(np.polyfit(lo[:, 0], lo[:, 1], 1)[0])
                theta = -np.arctan(slope)
                if abs(np.degrees(theta)) > 0.2:      # leave already-level lines alone
                    c, s_ = np.cos(theta), np.sin(theta)
                    ctr = abs_xy.mean(axis=0)
                    r = abs_xy - ctr
                    abs_xy = np.stack([r[:, 0] * c - r[:, 1] * s_,
                                       r[:, 0] * s_ + r[:, 1] * c], axis=1) + ctr

    abs_xy -= abs_xy.min(axis=0)                # move into positive quadrant
    abs_xy += margin
    return abs_xy, eos


def degeneracy(abs_xy, eos, height):
    """Fraction of points burned in "jitter blobs" -- 0.0 is clean.

    The model's characteristic failure is not a wrong letter, it is getting
    stuck: a stroke that spends dozens of points inside a sub-millimetre box,
    scribbling in place while the attention stalls. Measured over 48 samples
    this happens in ~17% of generations, and crucially it is a property of the
    SEED, not of the text -- every text tested has clean seeds and degenerate
    seeds. That is what makes retrying worthwhile (see --attempts).

    A blob is a stroke with >=20 points whose bounding-box diagonal is under
    7.5% of the line height (3 mm at the default --height 40). Real letters are
    nowhere near that dense: they cover a good fraction of the line height.
    """
    n = len(abs_xy)
    if n == 0:
        return 1.0
    starts = [0] + [i for i in range(1, n) if eos[i - 1] == 1]
    limit = 0.075 * height
    blob_pts = 0
    for a, b in zip(starts, starts[1:] + [n]):
        seg = abs_xy[a:b]
        if len(seg) < 20:
            continue
        span = seg.max(axis=0) - seg.min(axis=0)
        if float(np.hypot(span[0], span[1])) < limit:
            blob_pts += len(seg)
    return blob_pts / n


def wrap_text(text, width):
    """Split into lines: honour explicit newlines, then greedy word-wrap.

    Wrapping is by CHARACTER COUNT, not measured millimetres -- the width of a
    line is only known after generating it, so a mm-based wrap would mean
    generating, measuring, discarding and regenerating. Character wrapping is
    predictable and good enough; tune --wrap to taste.
    """
    text = text.replace("\\n", "\n")
    lines = []
    for para in text.split("\n"):
        if not width:
            lines.append(para)
            continue
        cur = ""
        for word in para.split():
            trial = word if not cur else cur + " " + word
            if len(trial) <= width:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = word
        lines.append(cur)
    lines = [ln for ln in lines if ln.strip()]
    return lines or [text]


def layout_page(blocks, line_gap, margin):
    """Stack per-line coordinate blocks top-to-bottom into one page.

    Each block arrives scaled and zeroed to its own origin. Y is already flipped
    to plotter convention (up = larger), so line 0 must sit at the LARGEST y.
    """
    n = len(blocks)
    out = []
    for i, xy in enumerate(blocks):
        b = xy.copy()
        b[:, 0] += margin
        b[:, 1] += margin + (n - 1 - i) * line_gap
        out.append(b)
    return out


def write_instructions(path, text, abs_xy, eos):
    # Comment EVERY line of the text: a multi-line job would otherwise spill
    # raw prose into the file, where a parser has to guess it is not a point.
    lines = ["# handwriting machine instructions"]
    lines += [f"# text: {t}" for t in str(text).split("\n")]
    lines += [
        "# format: x,y,pen   (pen 1=DOWN/draw-to-point, 0=UP/travel-to-point)",
        f"# points: {len(abs_xy)}",
    ]
    for i in range(len(abs_xy)):
        # First point of a stroke is a pen-up travel; otherwise draw.
        pen = 0 if (i == 0 or eos[i - 1] == 1) else 1
        x, y = abs_xy[i]
        lines.append(f"{x:.2f},{y:.2f},{pen}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate plotter vectors from text")
    parser.add_argument("text", help="Text string to render")
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--out", default="machine_instructions.txt")
    parser.add_argument("--bias", type=float, default=0.75,
                        help="Sampling bias; higher = cleaner (try 0.5-2.0)")
    parser.add_argument("--bias-y", type=float, default=None,
                        help="Separate bias for sigma2, the ACROSS-line axis. "
                             "Defaults to --bias (Graves' single-bias behaviour, "
                             "so every recorded seed reproduces unchanged). A "
                             "fine-tune's sigma2 measures 1.82x the base "
                             "model's while its sigma1 measures 0.57x, and the "
                             "shared bias cannot correct a ratio.")
    parser.add_argument("--kappa-rate", type=float, default=1.0,
                        help="scale the attention window's advance per step; "
                             ">1 marches attention faster, cutting steps/char. "
                             "1.0 = the learned rate (bit-identical to before).")
    parser.add_argument("--height", type=float, default=40.0,
                        help="Height in mm of a TYPICAL written line "
                             "(ascender-to-descender). Held constant across "
                             "strings, so letters are the same physical size "
                             "whatever you write.")
    parser.add_argument("--margin", type=float, default=5.0,
                        help="Margin in mm added to all coordinates")
    parser.add_argument("--wrap", type=int, default=0,
                        help="Word-wrap at N characters per line (0 = only "
                             "break on explicit newlines)")
    parser.add_argument("--line-spacing", type=float, default=1.6,
                        help="Distance between line baselines, as a multiple of "
                             "--height (default 1.6)")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Safety cap on generated points (0 = auto)")
    parser.add_argument("--no-flip", action="store_true",
                        help="Do NOT flip Y (keep screen y-down orientation)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--judge", default="checkpoints/recognizer.pth",
                        help="independent BiLSTM+CTC recogniser used to score "
                             "candidates against the target text. This is what "
                             "catches letter errors, which degeneracy() cannot "
                             "see. Comma-separate several for an "
                             "ENSEMBLE (scored worst-case). Pass '' to disable.")
    parser.add_argument("--ctc-accept", type=float, default=0.15,
                        help="accept a candidate immediately once the judge's "
                             "CTC score is at or below this (default 0.15). "
                             "Measured: clean lines score 0.00-0.16, visibly "
                             "broken ones 0.85-1.55.")
    # SECOND GATE. The CTC score alone is not enough: the judge is
    # bidirectional, so it reads a crossbar-less `t` from context and scores the
    # line 0.00. The substitution margin instead asks how confidently EVERY
    # character is drawn -- measured, it flags that exact `t` at 0.016 while a
    # clean line scores 0.253.
    # PRIMED SAMPLING (Graves 2013 section 5.5). Feed a REAL sample of the
    # writer's strokes through the network first, so it is mid-flow in that hand
    # when the requested text begins. This is a different mechanism from the
    # style vector and from the WiSE-FT blend: those change the WEIGHTS, and on
    # this project style and legibility trade off against each other there
    # (see TRAINING_LOG.md, the rehearsal curve). Priming changes only the
    # initial LSTM state, so it can sit on top of the most RELIABLE checkpoint
    # instead of replacing it.
    parser.add_argument("--prime", default=None, metavar="DATASET.json",
                        help="prime generation with a real handwriting sample "
                             "from this dataset (Graves 5.5). Loads the "
                             "writer's hand into the LSTM state without "
                             "changing the weights.")
    parser.add_argument("--prime-index", type=int, default=None,
                        help="which sample to prime with (default: the longest "
                             "in-vocab line, which carries the most style).")
    parser.add_argument("--margin-accept", type=float, default=0.15,
                        help="minimum per-character substitution margin to "
                             "accept a candidate (default 0.15). Catches "
                             "letters the CTC gate reads from context.")
    parser.add_argument("--margin-sample", type=int, default=14,
                        help="how many characters to test when computing the "
                             "substitution margin (default 14). The full check "
                             "costs one judge pass per character.")
    parser.add_argument("--batch", type=int, default=16,
                        help="generate this many candidates SIMULTANEOUSLY per "
                             "round instead of one at a time (default 16, "
                             "measured 17.7x faster). The retry loop is "
                             "embarrassingly parallel and this model is "
                             "synchronization-bound, so N candidates cost "
                             "little more than one. Use --batch 0 for the "
                             "sequential path, which is what every seed "
                             "recorded in TRAINING_LOG reproduces -- batched "
                             "draws are reproducible per seed at a given batch "
                             "size (a different size can change float rounding "
                             "on some checkpoints), and differ from the "
                             "sequential stream. Priming always uses the "
                             "sequential path.")
    parser.add_argument("--attempts", type=int, default=12,
                        help="Generate up to N candidates per line and keep the "
                             "first clean one (default 12; 1 disables). ~17%% of "
                             "generations collapse into a jitter blob, and it "
                             "depends on the seed rather than the text, so a "
                             "few cheap retries make that failure rare. Raised "
                             "from 4 once the judge made rejection reliable: "
                             "measured 3/9 clean lines at 4 attempts with stall "
                             "detection alone, 9/9 with the ensemble.")
    # Flag names are chosen so that no abbreviation that used to be unique
    # (argparse accepts any unique prefix: --s for --seed, --li for
    # --line-spacing, --prime- for --prime-index) becomes ambiguous.
    parser.add_argument("--end", choices=STOP_MODES, default="graves",
                        help="how a draw ends. graves (default, every recorded "
                             "seed): when attention passes the end of the text, "
                             "which cuts the last letter mid-stroke. lift: end "
                             "at the model's own pen lift (capped by "
                             "--end-cap); pilot: word-final unfinished letters "
                             "48.4%% -> 6.8%% (his 11.4%%).")
    parser.add_argument("--end-cap", type=int, default=LIFT_CAP,
                        help="--end lift: most EXTRA POINTS drawn past the "
                             "graves cut while waiting for the pen lift; with "
                             "no lift by then, fall back to the graves cut "
                             f"(default {LIFT_CAP})")
    parser.add_argument("--travel-fix", action="store_true",
                        help="with --prime, do not prepend the pen-down landing "
                             "point, which draws the travel from the prime into "
                             "the first letter as a stray line (59/64 primed "
                             "pool words). No effect without --prime.")
    parser.add_argument("--glue-joins", default=None, metavar="RULE.json",
                        help="keep the pen DOWN across the boundaries a join rule "
                             "picks (src/join_force.py calibrate: the writer's "
                             "high-rate joins into letters whose lifted form is "
                             "foreign, out of exit letters measured harmless). "
                             "Off by default. Batched path only (no --prime, "
                             "no --batch 0).")
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = get_device()
    print(f"Using device: {device}")

    model_path = resolve_model_path(args.model)
    model, ckpt = load_model(model_path, device,
                             kappa_rate=getattr(args, 'kappa_rate', 1.0))
    warn_if_not_personal(model_path, ckpt)
    M = ckpt["config"]["mixtures"]

    # Build the priming tuple once: (normalized offsets, encoded priming text).
    # generate() concatenates the priming text with the requested text and runs
    # attention CONTINUOUSLY through both, so the window is already mid-sequence
    # when free running starts.
    prime = None
    if args.prime:
        import json as _json
        with open(args.prime) as _f:
            _samples = _json.load(_f)
        _ok = [smp for smp in _samples
               if all(c in ckpt["char_to_idx"] for c in smp["text"])]
        if not _ok:
            raise SystemExit(f"no sample in {args.prime} is fully in-vocab")
        if args.prime_index is not None:
            _smp = _ok[args.prime_index % len(_ok)]
        else:
            # SHORT priming lines, not long ones. Picking the longest sample
            # ("most style") is wrong: after teacher-forcing a 78-character
            # line the attention window has not advanced through all of it, so
            # the model finishes writing the PRIMING text before it starts the
            # requested text -- measured, a prime on "...different following
            # without" emitted "ween following without coffee first, then the
            # difficult call." at judge CTC 6.94. A ~30-character line leaves
            # attention at the join.
            _smp = min(_ok, key=lambda smp: abs(len(smp["text"]) - 30))
        _pidx, _ = encode_text(_smp["text"], ckpt["char_to_idx"])
        _poff = prime_inputs(_smp["points"], ckpt["mean"], ckpt["std"])
        prime = (_poff, _pidx)
        print(f"priming with {len(_poff)} points of real handwriting: "
              f"{_smp['text']!r}")

    lines = wrap_text(args.text, args.wrap)
    # Load the judge once. Failing to load it is a warning, not an error: the
    # export must still work on a machine that has no recogniser, it just falls
    # back to stall-detection only.
    # ENSEMBLE. `--judge` takes a comma-separated list. A candidate is scored by
    # the WORST judge, so it is accepted only if every member agrees -- which is
    # the whole point: a single judge has blind spots (measured: one scores a
    # crossbar-less `t` at 0.00 and decodes it as `t`), and members that differ
    # in width, depth and data split rarely share them.
    # The judge runs on its own device. `aten::_ctc_loss` has no MPS kernel, so
    # on Apple Silicon scoring a candidate raises NotImplementedError and takes
    # the whole export down with it. Relying on PYTORCH_ENABLE_MPS_FALLBACK=1
    # would mean the export only works when the caller remembers an env var.
    # The judge is a 3-layer BiLSTM scoring a handful of short candidates, so
    # CPU costs little next to generation, which stays on the fast device.
    judge_device = torch.device("cpu") if device.type == "mps" else device
    judges = []
    if getattr(args, "judge", ""):
        from recognizer import (load_recognizer, score_candidate,
                                score_candidates, min_substitution_margin)
        if judge_device != device:
            print(f"judge device: {judge_device} (no MPS kernel for ctc_loss)")
        for path in [p.strip() for p in args.judge.split(",") if p.strip()]:
            try:
                m, c = load_recognizer(path, judge_device)
                judges.append((m, c))
                print(f"judge: {path} (val CER {c.get('val_cer', float('nan')):.3f})")
            except Exception as exc:
                print(f"WARNING: could not load judge {path!r} ({exc})",
                      file=sys.stderr)
    if not judges:
        print("WARNING: no judge loaded; falling back to stall detection only, "
              "which CANNOT see letter errors.", file=sys.stderr)
    judge = judges[0][0] if judges else None
    jck = judges[0][1] if judges else None

    glue = None
    if args.glue_joins:
        if prime is not None or args.batch <= 1:
            raise SystemExit("--glue-joins needs the batched path (no --prime, --batch > 1)")
        from join_force import JoinRule
        glue = JoinRule.load(args.glue_joins)

    blocks, all_eos, kept_lines = [], [], []
    for ln in lines:
        idxs, kept = encode_text(ln, ckpt["char_to_idx"])
        join_force = None if glue is None else glue.plan(kept)
        max_steps = args.max_steps if args.max_steps > 0 else 40 * len(idxs) + 100

        # Rejection sampling. Retry per LINE, not per page: one bad line should
        # not force a whole paragraph to be redrawn, and a page is only as good
        # as its worst line.
        best = None
        n_att = max(1, args.attempts)
        # Batched rounds when possible. generate_batch cannot prime (priming
        # clamps the pen to a recorded stroke sequence, which is per-candidate
        # state the batched path does not carry), so priming stays sequential.
        use_batch = args.batch > 1 and prime is None
        base_seed = args.seed if args.seed is not None \
            else int(np.random.randint(0, 0x7FFFFFFF))
        # pending_kind runs in step with pending: one END_KINDS entry per draw.
        pending, pending_kind, attempt = [], [], -1
        # The judge, not generation, is the bulk of an export: measured on a
        # 16-candidate batch, generation 0.74 s against 1.13 s of CTC scoring
        # plus margin. `score_candidates` runs the recogniser ONCE over a whole
        # group instead of once per candidate (1.61x on that stage). The group
        # size DOUBLES rather than covering the whole batch, because judging is
        # what the early exit is protecting: a line accepted on attempt 1 must
        # still cost one scoring pass, not sixteen. Doubling bounds the wasted
        # work at under 2x while a hard line still gets the batched win.
        ctc_cache, chunk = {}, 1
        while True:
            attempt += 1
            if attempt >= n_att:
                break
            if use_batch:
                if not pending:
                    # Generate the next round. Seeds follow the SAME schedule
                    # as the sequential path, so --batch changes how many
                    # candidates are computed at once, never which seeds.
                    lo = attempt
                    hi = min(attempt + args.batch, n_att)
                    seeds = [(base_seed + i * 7919) & 0x7FFFFFFF
                             for i in range(lo, hi)]
                    pending = list(generate_batch(
                        model, idxs, M, args.bias, max_steps, device, seeds,
                        bias_y=args.bias_y,
                        style=ckpt.get("style_tensor"),
                        stop=args.end, lift_cap=args.end_cap,
                        info=pending_kind, join_force=join_force))
                offsets = pending.pop(0) if pending else None
                end_kind = pending_kind.pop(0) if pending_kind else None
            else:
                if args.seed is not None:
                    # attempt 0 reproduces a plain --seed run exactly; later
                    # attempts are still deterministic, just decorrelated.
                    s = (args.seed + attempt * 7919) & 0x7FFFFFFF
                    np.random.seed(s)
                    torch.manual_seed(s)
                offsets = generate(model, idxs, M, args.bias, max_steps, device,
                                   bias_y=args.bias_y,
                                   prime=prime, style=ckpt.get("style_tensor"),
                                   stop=args.end, lift_cap=args.end_cap,
                                   prime_travel_fix=args.travel_fix,
                                   info=pending_kind)
                end_kind = pending_kind.pop(0)
            if not offsets:
                continue
            # `capped`: the draw ran to max_steps without the end-of-text rule
            # firing. Under graves that is exactly the historical length test
            # (a fired graves draw is at most max_steps - 2 points, + 1 for the
            # sequential path's landing point), kept as is so every recorded
            # seed reproduces. Under --end lift a draw that fired late and then
            # ran on to its pen lift can be LONGER than max_steps and is not
            # stalled, so the sampler's own report is used instead.
            if args.end == "lift":
                capped = end_kind == "never"
            else:
                capped = len(offsets) >= max_steps
            # margin=0: each line is zeroed to its own origin, then layout_page
            # positions it. Every line shares the checkpoint's ref_height scale,
            # so they come out the same size -- the whole point of stacking.
            xy, e = to_absolute(offsets, ckpt["mean"], ckpt["std"], args.height,
                                margin=0.0, flip_y=not args.no_flip,
                                ref_height=ckpt.get("ref_height"))
            # degeneracy() scores "the pen did not stall" and is BLIND to
            # letter errors -- `World` -> `Woru` passes it untouched. The judge
            # (an independent BiLSTM+CTC recogniser, see recognizer.py) scores
            # whether the strokes actually spell the target. Two things had to
            # be ruled out first, both measured: per-character attention mass
            # does not separate good from bad (0.519 vs 0.572), and the model's
            # OWN likelihood runs backwards -- it rates its mistakes above its
            # successes. A generator cannot judge itself.
            stall = degeneracy(xy, e, args.height) + (1.0 if capped else 0.0)
            ctc, margin = 0.0, 1.0
            if judges:
                pts = np.zeros((len(xy), 4), dtype=np.float32)
                pts[:, 0] = xy[:, 0]; pts[:, 1] = -xy[:, 1]; pts[:, 3] = e
                # worst-case across the ensemble: every judge must be satisfied
                if attempt not in ctc_cache and use_batch and pending:
                    grp = [pts]
                    for offs in pending[:chunk - 1]:
                        if not offs:
                            break
                        gx, ge = to_absolute(
                            offs, ckpt["mean"], ckpt["std"], args.height,
                            margin=0.0, flip_y=not args.no_flip,
                            ref_height=ckpt.get("ref_height"))
                        gp = np.zeros((len(gx), 4), dtype=np.float32)
                        gp[:, 0] = gx[:, 0]; gp[:, 1] = -gx[:, 1]; gp[:, 3] = ge
                        grp.append(gp)
                    per_judge = [
                        score_candidates(m, grp, kept, c["char_to_idx"],
                                         c["mean"], c["std"], judge_device)
                        for m, c in judges]
                    for k in range(len(grp)):
                        ctc_cache[attempt + k] = max(pj[k] for pj in per_judge)
                    chunk = min(chunk * 2, max(1, args.batch))
                ctc = ctc_cache.pop(attempt, None)
                if ctc is None:
                    ctc = max(score_candidate(m, pts, kept, c["char_to_idx"],
                                              c["mean"], c["std"], judge_device)
                              for m, c in judges)
                # SECOND GATE. The CTC score alone is not enough: the judge is
                # bidirectional and reads a crossbar-less `t` in "before i_ gets"
                # as a `t` from context, scoring the line 0.00. The substitution
                # margin asks instead how confidently EVERY character is drawn --
                # measured, it flags that exact `t` at margin 0.016 while a clean
                # line scores 0.253. Only computed for candidates that already
                # pass the CTC gate, since it costs ~sample extra evaluations.
                if ctc <= args.ctc_accept * 3:
                    margin = min(
                        min_substitution_margin(m, pts, kept, c["char_to_idx"],
                                                c["mean"], c["std"], judge_device,
                                                sample=args.margin_sample)[0]
                        for m, c in judges)
            score = stall + ctc + max(0.0, args.margin_accept - margin)
            if best is None or score < best[0]:
                best = (score, xy, e, attempt, capped, ctc, stall, margin)
            # A stall-free line whose CTC score is under the threshold is
            # accepted immediately; without a judge, stall-free alone.
            if stall == 0.0 and ctc <= args.ctc_accept and margin >= args.margin_accept:
                break

        if best is None:
            raise SystemExit(f"Model produced no output for {ln!r}.")
        score, xy, e, attempt, capped, ctc, stall, margin = best
        if attempt or judges:
            print(f"  {ln!r}: attempt {attempt + 1}/{args.attempts}"
                  + (f", judge CTC {ctc:.2f} margin {margin:+.2f}"
                     + (f" (worst of {len(judges)})" if len(judges) > 1 else "")
                     if judges else "")
                  + (" (still degenerate)" if score > 0 and judge is None else ""))
        # The two failure modes are different and deserve different messages:
        # a stalled pen is visibly a blob, a high CTC score is a line that
        # draws cleanly but does not say what it was asked to say.
        if stall > 0:
            print(f"WARNING: {ln!r} still looks degenerate after "
                  f"{args.attempts} attempts "
                  f"({'hit the point cap; ' if capped else ''}"
                  f"{degeneracy(xy, e, args.height):.0%} of points stalled). "
                  f"Try --attempts higher, a different --bias, or --seed.",
                  file=sys.stderr)
        elif judges and ctc > args.ctc_accept:
            print(f"WARNING: {ln!r} draws cleanly but the judge scores it "
                  f"{ctc:.2f} (accept <= {args.ctc_accept}) after "
                  f"{args.attempts} attempts -- it may not read correctly. "
                  f"Try --attempts higher or a different --bias.",
                  file=sys.stderr)
        blocks.append(xy)
        all_eos.append(e)
        kept_lines.append(kept)

    line_gap = args.line_spacing * args.height
    placed = layout_page(blocks, line_gap, args.margin)
    abs_xy = np.concatenate(placed, axis=0)
    eos = np.concatenate(all_eos, axis=0)

    text_out = "\n".join(kept_lines)
    write_instructions(args.out, text_out, abs_xy, eos)
    w = abs_xy[:, 0].max() + args.margin
    h = abs_xy[:, 1].max() + args.margin
    print(f"Wrote {len(abs_xy)} points, {len(lines)} line(s) to {args.out}")
    print(f"Page size needed: {w:.1f} x {h:.1f} mm")


if __name__ == "__main__":
    main()
