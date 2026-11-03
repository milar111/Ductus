"""recognizer.py -- an INDEPENDENT judge for generated handwriting.

Why this exists
---------------
`export_vectors.py` already retries generation up to `--attempts` times per line
and keeps the best candidate. On the BASE model failures are seed-dependent, not
text-dependent (measured: every text has clean and broken seeds), so at the
measured 56% per-line success rate **12 attempts makes all-9-lines-clean a
99.95% event.** The retry loop is not the problem there. The JUDGE is:

CORRECTION 2026-09-05, and it applies only to STYLE FINE-TUNES, not to base:
on a fine-tuned model the failures ARE text-determined. `failure_modes.py`
measured 24 independent draws x 12 sentences on V2_R0: 14.9% per draw at a
human-calibrated gate predicts 97.9% of lines landing one good draw, observed
66.7%, with 4/12 sentences never passing. Eight of twelve sentences score 0/3
while two score 3/3 -- bimodal by sentence. So for a fine-tune the retry loop
IS at its ceiling and more attempts provably cannot help. See TRAINING_LOG.md,
"The 95% question".


  * `degeneracy()` scores "the pen did not stall" -- blind to `World` -> `Woru`.
  * Attention coverage does not work: BAD lines averaged 0.519 minimum
    normalised per-character attention, GOOD lines 0.572. No separation. The
    model attends to the `x` in "box" and draws a `t` -- a DECODING failure.
  * The model's own likelihood runs BACKWARDS: BAD -3.9505, GOOD -3.6154. It
    rates its own mistakes as more probable than its successes, which is
    obvious in hindsight. **A generator cannot judge itself.**

So the judge has to be an independent model. This is Graves' OTHER paper --
Graves et al. 2009, "A Novel Connectionist System for Unconstrained Handwriting
Recognition" -- a BiLSTM + CTC recogniser, the sibling to the 2013 synthesis
paper this project implements, and the paper IAM-OnDB exists for.

Note CLAUDE.md rejects OCR based on tesseract at 53% CER. That was OFFLINE
IMAGE OCR reading rendered cursive. This is ONLINE STROKE recognition on pen
trajectories with ordering -- a different and much easier problem, and we have
12,177 labelled IAM lines already on disk in exactly the right format.

**It does not need to be a good recogniser.** We never decode unknown text: we
generate N candidates of a string we ALREADY KNOW and ask which best matches
it, i.e. the CTC loss of each candidate against a known target. That is
scoring, not decoding, and it is far easier. Even a mediocre model ranks `wh`
below `with`.

    python3 recognizer.py --train                     # train on IAM
    python3 recognizer.py --eval                      # CER on held-out IAM
    python3 recognizer.py --score strokes.json "text" # CTC score of one sample

CTC NOTE: `aten::_ctc_loss` is NOT implemented on MPS. On Apple Silicon it
silently falls back to CPU (set PYTORCH_ENABLE_MPS_FALLBACK=1 to allow it).
Train this on CUDA.

Unlike the synthesis model, this one has NO attention window, so it is one
fused cuDNN LSTM call per batch -- compute-bound, not dispatch-bound. Every
batch-size lesson from the synthesis model inverts here: batch size is NOT free.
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
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

from train_model import get_device, compute_offset_stats

BLANK = 0          # CTC blank occupies index 0; real chars are shifted by +1


def atomic_save(obj, path):
    """.tmp + os.replace, matching this project's data-safety convention: a
    crash mid-write must never leave a truncated checkpoint where the recovery
    path expects a good one."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- model
class StrokeRecognizer(nn.Module):
    """BiLSTM + CTC over (dx, dy, pen) -- Graves 2009.

    Bidirectional on purpose: recognition may look ahead, unlike the synthesis
    model which must be causal. That is most of why this is an easier problem.
    """
    def __init__(self, n_classes, hidden=256, layers=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(3, hidden, layers, batch_first=True,
                            bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        return self.fc(self.lstm(x)[0])          # (B, T, C) logits


# ---------------------------------------------------------------- data
def to_offsets(points, mean, std, auto_scale=False):
    """Same representation the synthesis model consumes: normalised deltas.

    `auto_scale` rescales the raw offsets so their spread matches what the judge
    was trained on, BEFORE normalising. This is not optional in practice: the
    judge is trained on IAM, whose raw pixels are ~9x larger than the drawing
    tablet's, so personal or generated strokes normalise to nearly zero and the
    judge reads noise. Measured on this project's 244 personal samples:

        CER 0.978 without it   ->   CER 0.086 with it

    (tesseract on the same handwriting scores 0.530). CLAUDE.md flags the same
    trap for rehearsal data; it applies just as hard to the judge.
    """
    p = np.asarray(points, dtype=np.float32)
    off = np.zeros((p.shape[0], 3), dtype=np.float32)
    off[1:, :2] = np.diff(p[:, :2], axis=0)
    if auto_scale:
        sd = off[1:, :2].std(axis=0)
        sd[sd < 1e-6] = 1.0
        off[:, :2] *= np.asarray(std, dtype=np.float32) / sd
    off[:, :2] = (off[:, :2] - np.asarray(mean)) / np.asarray(std)
    off[0, :2] = 0.0
    off[:, 2] = p[:, 3]
    return off


class RecDataset(torch.utils.data.Dataset):
    def __init__(self, samples, char_to_idx, mean, std, max_len):
        self.s, self.c2i = samples, char_to_idx
        self.mean, self.std, self.max_len = mean, std, max_len

    def __len__(self): return len(self.s)

    def __getitem__(self, i):
        r = self.s[i]
        x = to_offsets(r["points"], self.mean, self.std)[:self.max_len]
        # +1 everywhere: index 0 is reserved for the CTC blank
        y = [self.c2i[c] + 1 for c in r["text"] if c in self.c2i]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def collate(batch):
    xs, ys = zip(*batch)
    xl = torch.tensor([len(x) for x in xs], dtype=torch.long)
    yl = torch.tensor([len(y) for y in ys], dtype=torch.long)
    T = int(xl.max())
    X = torch.zeros(len(xs), T, 3)
    for i, x in enumerate(xs): X[i, :len(x)] = x
    return X, torch.cat(ys), xl, yl


# ---------------------------------------------------------------- decode / CER
def greedy_decode(logits, lens, idx_to_char):
    """Collapse repeats, drop blanks -- standard CTC greedy decoding."""
    out = []
    ids = logits.argmax(-1).cpu().numpy()
    for b in range(ids.shape[0]):
        prev, s = -1, []
        for t in range(int(lens[b])):
            k = int(ids[b, t])
            if k != prev and k != BLANK:
                s.append(idx_to_char.get(k - 1, ""))
            prev = k
        out.append("".join(s))
    return out


def cer(a, b):
    """Levenshtein / len(reference)."""
    if not b: return 1.0 if a else 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(b)


# ---------------------------------------------------------------- scoring API
@torch.no_grad()
@torch.no_grad()
def stroke_logprobs(model, points, mean, std, device, max_len=2600,
                    auto_scale=True):
    """Run the recogniser ONCE over a candidate's strokes.

    Split out because the expensive part of judging a candidate does not depend
    on the target text at all. `min_substitution_margin` scores the SAME strokes
    against 15 different strings, and every one of those calls used to re-run
    this forward pass -- 14 of the 15 recomputing an identical result. Measured
    at ~2.99 s per candidate against ~0.23 s for a single CTC score, it was the
    dominant cost of an export once generation was batched.

    Returns (log_probs as (T, 1, C), T).
    """
    x = torch.from_numpy(
        to_offsets(points, mean, std, auto_scale)[:max_len]).unsqueeze(0).to(device)
    return model(x).log_softmax(-1).permute(1, 0, 2), x.shape[1]


def _ctc_against(lp, T, targets, device):
    """CTC loss of ONE set of log-probs against N targets, in one call.

    lp is expanded rather than repeated -- it is a view, so N targets cost no
    extra memory for the acoustic part.
    """
    n = len(targets)
    L = max(len(t) for t in targets)
    y = torch.zeros(n, L, dtype=torch.long, device=device)
    for i, t in enumerate(targets):
        y[i, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    xl = torch.full((n,), T, dtype=torch.long)
    yl = torch.tensor([len(t) for t in targets], dtype=torch.long)
    loss = nn.CTCLoss(blank=BLANK, zero_infinity=True, reduction="none")(
        lp.expand(-1, n, -1), y, xl, yl)
    # reduction="none" returns the RAW per-sample loss; reduction="mean" (what
    # the original per-call version used) divides each by its target length
    # first. Without this the scores come back scaled by len(target) -- 23x on
    # a 23-character line -- which would silently move every accept threshold.
    out = loss / yl.to(loss.device).clamp(min=1)

    # A CANDIDATE TOO SHORT TO HOLD THE TARGET IS UNSCORABLE, NOT PERFECT.
    # `zero_infinity=True` exists so an infinite loss cannot poison a training
    # gradient, but this function RANKS candidates, and there it inverts the
    # meaning: CTC returns inf when there are fewer frames than the label
    # sequence needs, and zero_infinity rewrites that to 0.0 -- the best score
    # available. Measured: a 2-point stroke, no ink at all, scored 0.0000
    # against "and" while real ink scored 9.29, so rejection sampling PREFERRED
    # the empty candidate. It cost 20% broken lines in the word route (0% ->
    # 20%) and is latent in every other caller, `export_vectors`' retry loop
    # included. A path needs one frame per label plus one more for each pair of
    # adjacent identical labels, which must be separated by a blank.
    need = torch.tensor([len(t) + sum(1 for a, b in zip(t, t[1:]) if a == b)
                         for t in targets], device=out.device)
    return torch.where(need > T, torch.full_like(out, float("inf")), out)


def score_candidate(model, points, text, char_to_idx, mean, std, device,
                    max_len=2600, auto_scale=True):
    """CTC loss of these strokes against a KNOWN target. Lower = better match.

    This is the whole point of the module: not decoding, just ranking N
    candidates of a string we already know.
    """
    lp, T = stroke_logprobs(model, points, mean, std, device, max_len, auto_scale)
    y = [char_to_idx[c] + 1 for c in text if c in char_to_idx]
    return float(_ctc_against(lp, T, [y], device)[0])



@torch.no_grad()
def stroke_logprobs_batch(model, points_list, mean, std, device, max_len=2600,
                          auto_scale=True):
    """Run the recogniser ONCE over N candidates instead of N times.

    `stroke_logprobs` already removed the redundant forward pass WITHIN a
    candidate (15 targets, one model run -- 7.8x). This removes it ACROSS
    candidates: the rejection-sampling loop scores a whole batch of candidates
    of the same text, and every one of those was a separate CPU forward pass of
    a 3-layer BiLSTM. Measured on an export, judging was 75% of the wall clock
    while generation -- the thing everyone assumed was slow -- was 25%.

    The sequences MUST be packed, not merely padded. `StrokeRecognizer.forward`
    runs a bare `nn.LSTM`, so a padded batch would let the BACKWARD direction
    start inside the padding and silently change the logits of every sequence
    shorter than the longest one. Packing makes the result bit-identical to the
    per-candidate path, which is the bar every batching change in this project
    has had to clear.

    Returns a list of (log_probs as (T, 1, C), T), one per input, in order.
    """
    seqs = [torch.from_numpy(to_offsets(p, mean, std, auto_scale)[:max_len])
            for p in points_list]
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True).to(device)
    packed = nn.utils.rnn.pack_padded_sequence(padded, lens, batch_first=True,
                                               enforce_sorted=False)
    out, _ = model.lstm(packed)
    out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
    lp = model.fc(out).log_softmax(-1)               # (N, Tmax, C)
    return [(lp[i:i + 1, :int(lens[i])].permute(1, 0, 2), int(lens[i]))
            for i in range(len(seqs))]


@torch.no_grad()
def score_candidates(model, points_list, text, char_to_idx, mean, std, device,
                     max_len=2600, auto_scale=True):
    """CTC score of N candidates against ONE known target, in one forward pass.

    Batched counterpart of `score_candidate`. Same value, ~N times less work.
    """
    if not points_list:
        return []
    lps = stroke_logprobs_batch(model, points_list, mean, std, device, max_len,
                                auto_scale)
    y = [char_to_idx[c] + 1 for c in text if c in char_to_idx]
    if not y:
        return [float("nan")] * len(points_list)
    return [float(_ctc_against(lp, T, [y], device)[0]) for lp, T in lps]


@torch.no_grad()
def min_substitution_margin(model, points, text, char_to_idx, mean, std, device,
                            max_len=2600, auto_scale=True, sample=None):
    """How confidently is EVERY character actually drawn?

    The raw CTC score is not enough. The judge is BIDIRECTIONAL, so it reads a
    crossbar-less `t` in "before i_ gets dark" as a `t` from context, exactly as
    a human would -- and scores the line 0.00. Measured: two independent judges
    with 0.79% and 1.33% error on the writer's own hand both did this, so it is
    a systematic property, not a blind spot an ensemble can cover.

    But the information IS there. Scoring the same strokes against `it` versus
    `il` gives a mean margin of +0.267 -- the judge does prefer the truth. It is
    only on the BAD candidates that the margin collapses (+0.015 measured).

    So: for each character position, substitute a different character and see
    how much worse the score gets. The MINIMUM margin over all positions is how
    confidently the weakest character is drawn. A well-formed line has every
    character clearly distinguishable; a line with a crossbar-less `t` has one
    position where the judge does not care what is written.

    Returns (min_margin, worst_index). Higher is better. Costs len(text) extra
    CTC evaluations, which is cheap next to generating a candidate.
    """
    # ONE forward pass, then every substitution scored in a single batched CTC
    # call. The strokes are identical across all of them -- only the target
    # string changes -- so re-running the recogniser per substitution was pure
    # waste. Numerically identical to the per-call version, just ~15x cheaper.
    lp, T = stroke_logprobs(model, points, mean, std, device, max_len, auto_scale)
    enc = lambda s: [char_to_idx[c] + 1 for c in s if c in char_to_idx]

    idxs = [i for i, c in enumerate(text) if c.strip() and c in char_to_idx]
    if sample and len(idxs) > sample:
        step = len(idxs) / sample
        idxs = [idxs[int(i * step)] for i in range(sample)]
    if not idxs:
        return 0.0, -1

    alphabet = "aeionrtlsu"
    alts = []
    for i in idxs:
        sub = next((c for c in alphabet if c != text[i].lower()), "x")
        alts.append(text[:i] + sub + text[i + 1:])

    losses = _ctc_against(lp, T, [enc(text)] + [enc(a) for a in alts], device)
    base = losses[0]
    margins = losses[1:] - base
    j = int(torch.argmin(margins))
    return float(margins[j]), idxs[j]


def load_recognizer(path, device):
    # bare names still resolve after checkpoints were filed (see
    # export_vectors.resolve_model_path)
    if not os.path.exists(path) and not os.path.dirname(path):
        for d in ("checkpoints", os.path.join("checkpoints", "superseded")):
            if os.path.exists(os.path.join(d, path)):
                path = os.path.join(d, path); break
    ck = torch.load(path, map_location=device, weights_only=False)
    m = StrokeRecognizer(ck["n_classes"], ck["hidden"], ck["layers"]).to(device)
    m.load_state_dict(ck["model_state"]); m.eval()
    return m, ck


# ---------------------------------------------------------------- train / eval
def build_vocab(samples):
    chars = sorted({c for s in samples for c in s["text"]})
    return {c: i for i, c in enumerate(chars)}


def rescale_to(samples, target_std):
    """Put a corpus on the judge's offset scale.

    The judge is trained on IAM, whose raw pixels are ~5-9x larger than the
    drawing tablet's. Mixing the two without this makes the personal strokes
    normalise to nearly zero -- the same trap CLAUDE.md documents for rehearsal
    data, and the reason the first judge scored CER 0.978 on the personal set.
    """
    import copy
    out = []
    for s in samples:
        p = np.asarray(s["points"], dtype=np.float32).copy()
        d = np.diff(p[:, :2], axis=0)
        sd = d.std(axis=0); sd[sd < 1e-6] = 1.0
        f = np.asarray(target_std, dtype=np.float32) / sd
        p[:, 0] = p[0, 0] + np.concatenate([[0], np.cumsum(d[:, 0] * f[0])])
        p[:, 1] = p[0, 1] + np.concatenate([[0], np.cumsum(d[:, 1] * f[1])])
        r = dict(s); r["points"] = p.tolist()
        out.append(r)
    return out


def load_corpus(path, max_len):
    """Load a dataset compactly, caching a float32 .npz beside it.

    `iam_dataset.json` is 327MB of JSON that expands to several GB as Python
    lists -- enough to push a 48GB Mac into swap (measured: +3.6GB of swap on
    the first epoch, which macguard.py caught and killed). Stored as one
    concatenated float32 array plus offsets it is ~120MB, so the same job runs
    in a fraction of the memory and loads in seconds instead of minutes.
    """
    cache = os.path.splitext(path)[0] + f".rec{max_len}.npz"
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        z = np.load(cache, allow_pickle=True)
        pts, off, txt = z["pts"], z["off"], list(z["txt"])
        return [{"points": pts[off[i]:off[i+1]], "text": txt[i]}
                for i in range(len(txt))]
    raw = json.load(open(path))
    keep = [s for s in raw
            if 10 < len(s["points"]) <= max_len and s["text"].strip()]
    arrs = [np.asarray(s["points"], dtype=np.float32) for s in keep]
    off = np.zeros(len(arrs) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(x) for x in arrs])
    pts = np.concatenate(arrs) if arrs else np.zeros((0, 4), np.float32)
    txt = [s["text"] for s in keep]
    np.savez_compressed(cache, pts=pts, off=off, txt=np.array(txt, dtype=object))
    del raw, arrs
    return [{"points": pts[off[i]:off[i+1]], "text": txt[i]}
            for i in range(len(txt))]


def run_train(a):
    dev = get_device()
    if dev.type == "mps":
        print("WARNING: aten::_ctc_loss is not implemented on MPS; the loss will "
              "fall back to CPU and be slow. Train this on CUDA.", file=sys.stderr)
    data = load_corpus(a.dataset, a.max_seq_len)
    print(f"{len(data):,} lines after length filter (<= {a.max_seq_len} points)")

    # Reuse the SYNTHESIS model's vocabulary and offset stats so the two models
    # speak the same language -- the judge must see exactly what the generator
    # produced, or the scores mean nothing.
    if a.vocab_from:
        ck = torch.load(a.vocab_from, map_location="cpu", weights_only=False)
        c2i, mean, std = ck["char_to_idx"], ck["mean"], ck["std"]
        print(f"vocab + offset stats taken from {a.vocab_from} ({len(c2i)} chars)")
    else:
        c2i = build_vocab(data)
        mean, std = compute_offset_stats(data)
        print(f"vocab built from data ({len(c2i)} chars)")

    # Mix in the writer's own hand. The judge scores THIS writer's output, and
    # measured CER was 0.046 on IAM but 0.084 on the personal set -- nearly 2x
    # worse on the only distribution that matters. Personal lines are rescaled
    # onto the judge's offset scale first, and repeated, because 244 lines
    # against 12,104 would otherwise be invisible.
    if a.personal:
        pers = load_corpus(a.personal, a.max_seq_len)
        pers = rescale_to(pers, std)
        reps = max(1, a.personal_repeat)
        data = data + pers * reps
        print(f"mixed in {len(pers)} personal lines x{reps} "
              f"= {len(pers)*reps:,} ({100*len(pers)*reps/len(data):.0f}% of training data)")

    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(len(data))
    nval = max(1, int(len(data) * a.val_split))
    val = [data[i] for i in idx[:nval]]; tr = [data[i] for i in idx[nval:]]
    print(f"train {len(tr):,} / val {len(val):,}")

    dtr = RecDataset(tr, c2i, mean, std, a.max_seq_len)
    dva = RecDataset(val, c2i, mean, std, a.max_seq_len)
    ltr = torch.utils.data.DataLoader(dtr, batch_size=a.batch_size, shuffle=True,
                                      collate_fn=collate, drop_last=True)
    lva = torch.utils.data.DataLoader(dva, batch_size=a.batch_size,
                                      collate_fn=collate)

    n_classes = len(c2i) + 1                       # +1 for the blank
    model = StrokeRecognizer(n_classes, a.hidden, a.layers).to(dev)
    if a.resume:
        rck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(rck["model_state"])
        print(f"resumed from {a.resume} (val CER {rck.get('val_cer', -1):.3f})")
    print(f"recogniser: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params, "
          f"{n_classes} classes, device {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    i2c = {v: k for k, v in c2i.items()}

    # Seed `best` from the checkpoint we resumed from. Starting at +inf means
    # the first epoch ALWAYS counts as an improvement and overwrites the file --
    # which silently destroyed a judge here: a checkpoint at CER 0.0396 was
    # replaced by a worse epoch-1 state at 0.0870, and every downstream score
    # moved with it. A resume must never be able to make the artefact worse.
    best, since = float("inf"), 0
    if a.resume:
        try:
            prev = torch.load(a.resume, map_location="cpu", weights_only=False)
            best = float(prev.get("val_loss", float("inf")))
            print(f"resume baseline: will only overwrite {a.out} if val beats "
                  f"{best:.4f}")
        except Exception:
            pass
    for ep in range(1, a.epochs + 1):
        model.train(); tot = n = 0
        for X, Y, xl, yl in ltr:
            X = X.to(dev); Y = Y.to(dev)
            opt.zero_grad()
            loss = ctc(model(X).log_softmax(-1).permute(1, 0, 2), Y, xl, yl)
            if not torch.isfinite(loss):        # CTC can emit inf on bad pairs
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); tot += float(loss.detach()); n += 1
        trl = tot / max(n, 1)

        model.eval(); vt = vn = 0.0; cers = []
        with torch.no_grad():
            for X, Y, xl, yl in lva:
                X = X.to(dev)
                lg = model(X)
                l = ctc(lg.log_softmax(-1).permute(1, 0, 2), Y.to(dev), xl, yl)
                if torch.isfinite(l): vt += float(l); vn += 1
                hyp = greedy_decode(lg, xl, i2c)
                off = 0
                for b, L in enumerate(yl):
                    ref = "".join(i2c.get(int(k) - 1, "") for k in Y[off:off + L])
                    off += int(L); cers.append(cer(hyp[b], ref))
        vl = vt / max(vn, 1); vcer = float(np.mean(cers))
        sched.step(vl)
        mark = ""
        if vl < best:
            best, since = vl, 0
            atomic_save({"model_state": model.state_dict(), "n_classes": n_classes,
                             "hidden": a.hidden, "layers": a.layers,
                             "char_to_idx": c2i, "mean": mean, "std": std,
                             "val_loss": vl, "val_cer": vcer, "epoch": ep}, a.out)
            mark = "  <- best, saved"
        else:
            since += 1
        print(f"Epoch {ep:4d}/{a.epochs} | train {trl:8.4f} | val {vl:8.4f} "
              f"| CER {vcer:6.3f}{mark or f'  ({since} since best)'}", flush=True)
        if a.patience and since >= a.patience:
            print(f"Early stop at epoch {ep}."); break
    print(f"Saved recogniser to {a.out} (best val {best:.4f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--dataset", default="data/iam_dataset.json")
    ap.add_argument("--vocab-from", default="pretrained_style.pth",
                    help="take vocab + offset stats from this synthesis "
                         "checkpoint so judge and generator agree")
    ap.add_argument("--out", default="checkpoints/recognizer.pth")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--personal", default=None,
                    help="also train on this writer's own lines (rescaled onto "
                         "the judge's offset scale)")
    ap.add_argument("--personal-repeat", type=int, default=20,
                    help="repeat the personal lines this many times; 244 vs "
                         "12,104 IAM lines would otherwise be invisible")
    ap.add_argument("--seed", type=int, default=1234,
                    help="controls the train/val split and init. Vary it across "
                         "ensemble members: identical judges share blind spots, "
                         "and a blind spot is exactly what caps us now.")
    ap.add_argument("--resume", default=None,
                    help="continue from an existing recogniser checkpoint")
    ap.add_argument("--val-split", type=float, default=0.05)
    ap.add_argument("--max-seq-len", type=int, default=1200)
    a = ap.parse_args()
    if a.train:
        run_train(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
