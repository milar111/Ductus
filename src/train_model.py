"""
train_model.py
--------------
Conditional handwriting synthesis, following Alex Graves, "Generating Sequences
With Recurrent Neural Networks" (2013).

    input (dx, dy, eos) ──► LSTMCell #1 ──► Gaussian attention "window"
                                │                    │
                                └────────┐           │ w_t (soft-selected text)
                                         ▼           ▼
                              [x, w_t, h1] ──► LSTMCell #2 ──► output layer
                                                                   │
                                                                   ▼
                              MDN params: pi, mu1, mu2, sigma1, sigma2, rho
                                          (per component) + end-of-stroke prob

The attention window aligns characters of the target string to positions in the
pen sequence (kappa is monotonic, so attention sweeps left-to-right).

TRANSFER LEARNING
-----------------
  Pretrain on IAM (lots of data, learns general cursive):
      python train_model.py                       # -> pretrained_model.pth

  Resume pretraining from a checkpoint (keep improving an undertrained base
  instead of starting the weights over):
      python train_model.py --resume pretrained_model.pth      # -> pretrained_model.pth

  Fine-tune on YOUR handwriting (adapts to your style at a low LR):
      python train_model.py --fine-tune pretrained_model.pth   # -> handwriting_model.pth

Fine-tuning REUSES the pretrained vocabulary (the attention window is indexed by
character position, so the vocab must not change), loads the pretrained weights,
and continues training on handwriting_dataset.json at a lower learning rate.

--resume also reuses the saved vocab, but keeps PRETRAINING: same IAM dataset,
the normalization stats reused from the checkpoint, and the normal pretrain LR.
The optimizer starts fresh (a brief, harmless transient) while the learned
weights carry over. Re-run it whenever the loss is still falling.

PERFORMANCE NOTE (Apple Silicon / MPS)
--------------------------------------
The window mechanism forces the LSTMs to run step-by-step, so each timestep is a
separate GPU dispatch. Large batches amortize that overhead, which is why the
pretraining default batch size is 64. A live per-batch progress line is printed
so you can see the GPU chewing through the data (the first batch can still take a
moment as the graph warms up). If you hit out-of-memory, lower --batch-size.

The model is defined here and imported by export_vectors.py, so training code is
guarded under `if __name__ == "__main__":`.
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
import math
import random
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

# Default file names per mode.
IAM_DATASET = "data/iam_dataset.json"
PERSONAL_DATASET = "data/handwriting_dataset.json"
PRETRAINED_PATH = "checkpoints/pretrained_model.pth"
MODEL_PATH = "checkpoints/handwriting_model.pth"          # final model used by export_vectors.py

# Architecture defaults (match Graves; overridable for pretraining only).
HIDDEN_SIZE = 400
NUM_MIXTURES = 20
NUM_ATTN = 10
GRAD_CLIP = 10.0
MAX_SEQ_LEN = 1200                            # drop longer lines to bound memory


# ---------------------------------------------------------------- device
def find_file(path, *dirs):
    """Resolve a bare filename against the project's data directories.

    The repo was restructured on 2026-09-06 (root had reached 475 entries) and
    datasets moved into data/, checkpoints into checkpoints/. Every log, script
    and note in this project names them bare -- "data/handwriting_clean.json",
    "REV_a050.pth" -- so resolving here is cheaper and far safer than rewriting
    every recorded command. An explicit path (anything with a separator) is
    always honoured untouched.
    """
    if os.path.dirname(path) or os.path.exists(path):
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here) if os.path.basename(here) == "src" else here
    for d in (dirs or ("data", os.path.join("data", "derived"),
                       os.path.join("data", "snapshots"), "checkpoints",
                       os.path.join("checkpoints", "superseded"),
                       os.path.join("runs", "lines"), ".")):
        cand = os.path.join(root, d, path)
        if os.path.exists(cand):
            return cand
    return path


def get_device():
    # VBSM_DEVICE=cpu|mps|cuda overrides the auto choice (e.g. to run a second
    # training on the CPU while the GPU is busy). Unset = historical behaviour.
    forced = os.environ.get("VBSM_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- style
class StyleEncoder(nn.Module):
    """Read a real handwriting sample, emit a fixed-size STYLE vector.

    Everything in this repo until now tried to put a writer's style into the
    WEIGHTS, by fine-tuning. That works, but it fights the pretraining corpus
    the whole way: rehearsal has to be mixed back in to stop the model
    forgetting the alphabet, and rehearsal necessarily dilutes the style. The
    style/legibility trade this project kept running into is a symptom of the
    approach, not a law of nature.

    The literature converged on the alternative years ago -- give the network an
    explicit style input and train it, across many writers, to USE that input.
    Then style is something you SET at generation time rather than something you
    hope survived a fine-tune. See DeepWriting (Aksan et al., CHI 2018), which
    learns a latent style vector, and Decoupled Style Descriptors (ECCV 2020),
    which extends it to character-dependent style.

    This is the compact version: a single-layer LSTM over the reference line's
    (dx, dy, eos) sequence, final hidden state projected to `style_dim`. It is
    trained jointly with the synthesis network, and the only supervision is that
    the reference line comes from the SAME writer as the line being predicted --
    so the encoder is pushed to carry whatever is shared between two lines of
    one hand (slant, letter width, spacing rhythm, descender shape) and to drop
    the content, which differs.
    """

    def __init__(self, style_dim=64, hidden=256):
        super().__init__()
        self.lstm = nn.LSTM(3, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, style_dim)
        self.style_dim = style_dim

    def forward(self, ref, ref_len):
        # ref: (B, T, 3) padded; ref_len: (B,) true lengths
        out, _ = self.lstm(ref)
        idx = (ref_len - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, out.size(2))
        last = out.gather(1, idx).squeeze(1)
        return torch.tanh(self.proj(last))


# ---------------------------------------------------------------- model
class HandwritingSynthesisModel(nn.Module):
    def __init__(self, vocab_size, hidden=HIDDEN_SIZE,
                 n_mix=NUM_MIXTURES, n_attn=NUM_ATTN, layers=2, style_dim=0,
                 film=False):
        """`layers` is the number of stacked LSTM layers.

        Graves 2013 used THREE hidden layers of 400 cells for handwriting
        synthesis (his Table 3: three layers beat one by 15.3 nats). This repo
        shipped two for a long time, so 2 stays the default and every existing
        checkpoint keeps loading -- lstm1/lstm2/window_layer/output_layer keep
        their names, and `layers` is written into the checkpoint config so the
        loaders can rebuild either shape.

        Topology follows the paper's Eqs. (52)-(53): every layer receives the
        raw input x and the window vector w as well as the layer below it, and
        the output layer reads ALL hidden layers -- i.e. skip connections from
        the inputs to every layer and from every layer to the output.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.M = n_mix
        self.K = n_attn
        self.layers = layers
        self.style_dim = style_dim
        # DECODING-TIME attention speed. compute_window advances the window by
        # exp(k_hat) per step; this scales that increment. 1.0 is the learned
        # rate and is bit-identical to having no such knob, so training never
        # touches it -- it exists because the coupling this project keeps
        # hitting is "pen movement per step" versus "attention advance per
        # step", and fine-tuning on 31 points/char data against a base that
        # learned 21.5 desynchronises exactly those two. Measured 2026-09-06:
        # within a SINGLE model's own draws, steps-per-character separates
        # accepted from rejected candidates at AUC 0.74-0.93 on every
        # fine-tune, against 0.545 on the base -- so the crawl is not just a
        # between-model property, it decides individual draws. Raising this is
        # the only lever tried so far that moves attention WITHOUT moving the
        # weights, which also makes it immune to the training nondeterminism
        # documented in docs/AUDIT_2026-09-06.md. Plain float, not a buffer,
        # so it never enters state_dict and old checkpoints load unchanged.
        self.kappa_rate = 1.0
        S = style_dim

        # The style vector is fed to EVERY layer alongside the raw input, the
        # same way the window vector is -- a writer's hand affects every stroke,
        # not just the first layer's.
        self.style_encoder = StyleEncoder(style_dim) if S else None
        self.lstm1 = nn.LSTMCell(3 + vocab_size + S, hidden)
        self.window_layer = nn.Linear(hidden, 3 * n_attn)
        self.lstm2 = nn.LSTMCell(3 + vocab_size + hidden + S, hidden)
        if layers >= 3:
            self.lstm3 = nn.LSTMCell(3 + vocab_size + hidden + S, hidden)
        self.output_layer = nn.Linear(layers * hidden, 1 + 6 * n_mix)

        # ------------------------------------------------------------ FiLM
        # The style vector is CONCATENATED to each layer's input, which can
        # only add a constant offset to the pre-activations -- a shift. Shifts
        # move where the pen goes; they cannot rescale how much each hidden
        # unit contributes to the drawn shape. Measured consequence
        # (docs/HANDOFF.md, 2026-09-17): conditioning lands pen rhythm on the
        # writer almost exactly (steps/char 1.02 of the way, pen-lift rate
        # 0.96) and letterform only ~0.30 of the way, and the round trip --
        # re-encoding the model's own conditioned output -- identifies the
        # writer 5 times in 14 at +0.775 mean diagonal against a +0.941
        # same-writer floor (src/style_probe.py, 2026-09-21).
        #
        # FiLM (Perez et al., AAAI 2018) is the standard fix: let the
        # conditioning produce a per-unit GAIN as well as a bias. It is applied
        # to the concatenated hidden states on their way into the output layer
        # -- i.e. to exactly the vector that decides the mixture, and NOT to
        # the h1 that compute_window reads, so the attention window is
        # bit-identical and the fragile part of this model is untouched.
        #
        # Initialised to the identity (zero weight, gain bias 1, shift bias 0),
        # so a warm start from a non-FiLM checkpoint begins with numerically
        # identical output and any change is something training chose.
        self.film = None
        if S and film:
            self.film = nn.Linear(S, 2 * layers * hidden)
            nn.init.zeros_(self.film.weight)
            with torch.no_grad():
                self.film.bias[: layers * hidden].fill_(1.0)
                self.film.bias[layers * hidden:].zero_()

    def init_states(self, batch, device):
        z = lambda: torch.zeros(batch, self.hidden, device=device)
        st = []
        for _ in range(self.layers):
            st += [z(), z()]                     # h, c per layer
        st.append(torch.zeros(batch, self.vocab_size, device=device))
        st.append(torch.zeros(batch, self.K, device=device))
        return st

    def compute_window(self, h1, onehot, text_mask, kappa_prev):
        a_hat, b_hat, k_hat = torch.chunk(self.window_layer(h1), 3, dim=1)
        alpha = torch.exp(a_hat)
        beta = torch.exp(b_hat)
        kappa = kappa_prev + self.kappa_rate * torch.exp(k_hat)
        U = onehot.size(1)
        u = torch.arange(1, U + 1, device=h1.device, dtype=torch.float32).view(1, 1, U)
        diff = kappa.unsqueeze(2) - u
        phi = (alpha.unsqueeze(2) * torch.exp(-beta.unsqueeze(2) * diff ** 2)).sum(1)
        phi = phi * text_mask
        w = torch.bmm(phi.unsqueeze(1), onehot).squeeze(1)
        return w, kappa, phi

    def step(self, x, onehot, text_mask, state, style=None):
        w, kappa = state[-2], state[-1]
        xs = x if style is None else torch.cat([x, style], dim=1)
        h1, c1 = self.lstm1(torch.cat([xs, w], dim=1), (state[0], state[1]))
        # The window is produced by layer 1 at time t and consumed by the layers
        # ABOVE it at time t, but by layer 1 itself only at t+1 -- otherwise the
        # graph has a cycle (paper, Fig. 12).
        w, kappa, phi = self.compute_window(h1, onehot, text_mask, kappa)
        hs = [h1]
        new_state = [h1, c1]
        below = h1
        for n in range(2, self.layers + 1):
            cell = getattr(self, f"lstm{n}")
            h, c = cell(torch.cat([xs, w, below], dim=1),
                        (state[2*(n-1)], state[2*(n-1)+1]))
            hs.append(h)
            new_state += [h, c]
            below = h
        cat = torch.cat(hs, dim=1)
        if self.film is not None and style is not None:
            gain, shift = self.film(style).chunk(2, dim=1)
            cat = cat * gain + shift
        out = self.output_layer(cat)
        new_state += [w, kappa]
        return out, new_state, phi

    def forward(self, x_seq, onehot, text_mask, style=None):
        B, T, _ = x_seq.shape
        state = self.init_states(B, x_seq.device)
        outs = []
        for t in range(T):
            out, state, _ = self.step(x_seq[:, t, :], onehot, text_mask, state, style)
            outs.append(out)
        return torch.stack(outs, dim=1)

    def encode_style(self, ref, ref_len):
        """Style vector for a batch of reference lines (None if unconditioned)."""
        return None if self.style_encoder is None else self.style_encoder(ref, ref_len)


class AdaptiveWeightNoise:
    """Graves' adaptive weight noise (his 2011 'Practical Variational Inference').

    Every weight is treated as a Gaussian with its own learned standard
    deviation rather than a single fixed value. On each forward pass a weight is
    SAMPLED from that Gaussian, so the network must find solutions that survive
    being perturbed -- which is a far stronger regulariser than a fixed noise
    level, and unlike dropout it costs nothing at generation time (sampling is
    switched off and the means are used directly).

    Why bother: Graves reports this as the difference between his good model and
    his best one. Table 4, synthesis network: -1096.9 unregularised against
    -1128.2 with adaptive weight noise, and section 4.2 says plainly that "the
    adaptive weight noise network appeared to generate the best samples". He
    also notes that FIXED-variance weight noise "proved ineffective, probably
    because it prevented the mixture density layer from using precisely
    specified weights" -- so the per-weight learned sigma is the whole point,
    not an implementation detail. Std devs are initialised to 0.075, his value.

    The complexity cost is the KL divergence from the weight posterior to a
    zero-mean Gaussian prior whose variance is fitted in closed form to the
    current weights (the 'MDL' term). It is divided by the number of training
    sequences so it trades off against a PER-SEQUENCE likelihood, which is the
    scale the data loss is reported in.
    """

    def __init__(self, model, init_std=0.075, exclude=("bias",)):
        self.model = model
        self.params = [(n, p) for n, p in model.named_parameters()
                       if p.dim() > 1 and not any(e in n for e in exclude)]
        self.log_sigma = {}
        for n, p in self.params:
            ls = torch.full_like(p, math.log(init_std))
            ls.requires_grad_(True)
            self.log_sigma[n] = ls
        self._saved = None

    def noise_parameters(self):
        return list(self.log_sigma.values())

    def sample(self):
        """Perturb the weights in place, remembering the means to restore."""
        self._saved = {}
        for n, p in self.params:
            self._saved[n] = p.data.clone()
            sigma = torch.exp(self.log_sigma[n])
            p.data.add_(torch.randn_like(p) * sigma)

    def restore(self):
        """Put the means back, so the optimiser updates means not samples."""
        if self._saved is None:
            return
        for n, p in self.params:
            p.data.copy_(self._saved[n])
        self._saved = None

    def complexity_cost(self, n_points):
        """KL(posterior || prior), amortised PER TRAINING POINT.

        `mdn_loss` returns a per-point mean, so the complexity term has to be
        divided by the number of points in the training set for the two to be
        commensurate. Getting this wrong is not subtle: dividing by the number
        of SEQUENCES instead made the term ~5,400 against a data loss of ~-2.

        The correct scaling also shows WHERE this technique belongs. The cost is
        ~1.5M nats over 3.6M weights, so per point it is:

            fine-tune set  (261 lines, ~196k points) -> 7.4   -- 3x the data
                                                                loss; it would
                                                                dominate and
                                                                crush the model
            pretrain set (11.5k lines, ~7M points)   -> 0.21  -- a sensible
                                                                regulariser

        Which is exactly how Graves applied it: on the full corpus, retraining
        an already-trained network. Do not use it on a small personal set.
        """
        total = 0.0
        for n, p in self.params:
            sigma2 = torch.exp(2.0 * self.log_sigma[n])
            mu = p.detach() if self._saved is None else self._saved[n]
            # DETACH the fitted prior. Graves fits the prior in closed form as
            # a separate step; differentiating THROUGH it is a runaway.
            #
            # With var_p left attached, d(KL)/d(log sigma) = sigma^2/var_p - 1,
            # which is negative whenever sigma^2 < var_p -- so the optimiser is
            # rewarded for growing sigma. But var_p = var(mu) + mean(sigma^2)
            # grows with sigma too, so the only fixed point is var(mu) = 0: the
            # weights collapse toward their own mean while the noise grows to
            # cover them. Measured, exactly that happened -- validation went
            # -1.5182 (epoch 1) -> -0.0143 (epoch 10) against a -1.8485 base,
            # while the noisy training loss fell and looked healthy.
            mu_p = mu.mean().detach()
            var_p = (mu.var(unbiased=False) + sigma2.mean()).clamp(min=1e-8).detach()
            kl = 0.5 * (((mu - mu_p) ** 2 + sigma2) / var_p
                        - 1.0 + torch.log(var_p) - 2.0 * self.log_sigma[n])
            total = total + kl.sum()
        return total / max(n_points, 1)


def model_config(model):
    return {"hidden": model.hidden, "mixtures": model.M,
            "attn": model.K, "vocab_size": model.vocab_size,
            "layers": model.layers, "style_dim": model.style_dim,
            "film": model.film is not None,
            **({"pointer": True} if getattr(model, "pointer", False) else {}),
            **({"context": True} if getattr(model, "context", False) else {}),
            **({"plan": True} if getattr(model, "plan", False) else {})}


def save_checkpoint(path, model, char_to_idx, mean, std, mode, ref_height,
                    val_loss=None, extra=None):
    """Write a checkpoint ATOMICALLY (.tmp + os.replace).

    A crash midway through torch.save would otherwise leave a truncated,
    unloadable file exactly where the recovery path expects a good one.
    `mode` records how the weights were produced ("pretrain" / "finetune") so
    export_vectors.py can warn when a pretrain base is used as a personal model.
    `ref_height` is the size reference described in compute_reference_height.
    """
    tmp = path + ".tmp"
    payload = {
        "model_state": model.state_dict(),
        "char_to_idx": char_to_idx,
        "mean": mean.tolist() if hasattr(mean, "tolist") else list(mean),
        "std": std.tolist() if hasattr(std, "tolist") else list(std),
        "config": model_config(model),
        "mode": mode,
        "ref_height": ref_height,
        # Recorded so a --resume can seed best_val from it. Without this a
        # resumed run starts at inf, "improves" on epoch 1 by definition and
        # overwrites a better checkpoint with a worse one. That exact bug in
        # recognizer.py replaced a CER 0.0396 judge with a 0.0870 one and
        # produced a bogus 0/12 validation.
        "val_loss": val_loss,
    }
    # RESUME STATE (optional). A multi-hour run on a laptop will meet a lid
    # close or a shutdown; sleep alone only SUSPENDS the process, but a
    # shutdown kills it, and without the optimiser, scheduler, epoch counter
    # and RNG the run cannot be continued -- only restarted, which is a
    # different experiment. Kept in the same atomic write so the recovery copy
    # is never half a state.
    if extra:
        payload.update(extra)
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- MDN math
def split_mdn(out, M):
    eos_hat = out[..., 0]
    pi_hat, mu1, mu2, s1_hat, s2_hat, rho_hat = torch.split(out[..., 1:], M, dim=-1)
    return eos_hat, pi_hat, mu1, mu2, s1_hat, s2_hat, rho_hat


def ctc_steps_mask(mask, targets):
    """Every REAL step of each line: what the readability term must read.

    `mask` from make_collate is the MDN's KEEP mask. It is zero on padding
    AND on every `mask_out` word (HandwritingDataset), which is right for the
    likelihood and wrong for the judge. The judge scores the line against its
    WHOLE text, so feeding it the keep mask zeroed the masked word's frames
    and, through inlen = mask.sum(), cut the same number of frames off the END
    of the line -- the judge was asked to read the full text from ink missing
    on average 16% of its steps (up to 44%). Measured (docs/notes/
    reviewed_corpus_collapse_2026-09-27.md): on the 80 masked lines of
    handwriting_reviewed.json, read3_eos8_dq scores 4.338 nats/char that way
    and 0.012 when it reads the whole line, the same as on unmasked lines
    (0.013). That unsatisfiable term is why read3_dq_rev's readability loss
    plateaued at 0.307 against 0.012 on merged733.

    Padding rows of `targets` are exactly zero (make_collate zero-fills), so a
    line's real steps are everything up to its last non-zero target row. The
    elementwise max with `mask` makes this a NO-OP on any line without
    mask_out, whose keep mask already covers every real step: every corpus
    without word masks trains bit-identically.
    """
    real = (targets != 0).any(-1)
    # float32 positions (exact far past any line length) keep every op here
    # on kernels MPS certainly has.
    t = torch.arange(real.size(1), device=real.device, dtype=mask.dtype)
    last = torch.where(real, t, torch.full_like(t, -1.0)).amax(1)
    return torch.maximum(mask, (t <= last.unsqueeze(1)).to(mask.dtype))


def ctc_readability_loss(out, targets, mask, onehot, tmask, M,
                         gmean, gstd, judge, jmean, jstd, g2j, sel):
    """Make the model's own output READABLE, not merely likely.

    WHY THIS EXISTS (2026-09-19)
    ----------------------------
    Measured with `tools/attn_align.py`: the attention window is NOT
    misaligned on his hand -- it is tighter there (51.1% / 0.730 mass on the
    current character) than the base model is on IAM, its own training data
    (37.4% / 0.656). The model looks in the right place and draws the wrong
    shape. That agrees with the older attention-coverage result (0.519 vs
    0.572): a decoding failure, not an alignment one.

    Nothing in the objective has ever asked for legibility. `mdn_loss` scores
    the likelihood of HIS strokes, and a blurred average of his `n`s has a
    perfectly good likelihood while reading as `r`. The only lever that ever
    bought legibility was rehearsal -- mixing IAM lines in -- and that buys it
    by importing IAM LETTERFORMS, which is exactly what destroys his style
    (over ~100 rehearsal lines the letterforms become statistically
    indistinguishable from a model that never saw him).

    A frozen recogniser in the loop buys legibility DIRECTLY, with no IAM
    letterform ever entering the gradient: the only thing it demands is that
    the output be readable as the target text. Two objectives instead of one
    trade-off knob.

    Differentiable because the MDN's MIXTURE MEAN is used as the output path;
    sampling is not differentiable and is not needed here -- the mean is what
    the model is centred on and is what a high-bias draw approaches.

    The judge's input scale comes from the TARGET strokes, detached. Taking it
    from the prediction would let the model shrink its own strokes until the
    normalisation flattered it, which is the same self-scoring trap that made
    `auto_scale` wrong on single glyphs.

    `mask` is the MDN keep mask; the judge reads every real step regardless
    (see ctc_steps_mask -- masked words must not truncate the line).
    """
    mask = ctc_steps_mask(mask, targets)
    eos_hat, pi_hat, mu1, mu2, _s1, _s2, _rho = split_mdn(out[sel].float(), M)
    pi = torch.softmax(pi_hat, dim=-1)
    pred = torch.stack([(pi * mu1).sum(-1), (pi * mu2).sum(-1)], -1) * gstd + gmean
    pen = torch.sigmoid(eos_hat)
    if pen.dim() == 3:
        pen = pen.squeeze(-1)

    m = mask[sel].unsqueeze(-1)
    denom = m.sum(1).clamp(min=1.0)
    tgt_raw = targets[sel][..., :2] * gstd + gmean
    mu = (tgt_raw * m).sum(1) / denom
    var = (((tgt_raw - mu.unsqueeze(1)) ** 2) * m).sum(1) / denom
    sd = var.sqrt().clamp(min=1e-6).detach()
    x = torch.cat([((pred * (jstd / sd).unsqueeze(1)) - jmean) / jstd,
                   pen.unsqueeze(-1)], -1) * m

    lab = (g2j[onehot[sel].argmax(-1)] * tmask[sel].long())
    seqs = [r[r > 0] for r in lab]
    inlen = mask[sel].sum(1).long().cpu()
    tlen = torch.tensor([len(t) for t in seqs])
    if (tlen == 0).any() or (inlen < tlen).any():
        return None
    y = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True).cpu()

    # aten::_ctc_loss has no MPS kernel, so the judge half runs on CPU and the
    # gradient crosses back. Do NOT "fix" this with PYTORCH_ENABLE_MPS_FALLBACK.
    lp = judge(x.to("cpu")).log_softmax(-1).permute(1, 0, 2)
    return F.ctc_loss(lp, y, inlen, tlen, blank=0, zero_infinity=True)


def mdn_loss(out, target, mask, M, eos_weight=1.0, sigma_floor=0.0, weight=None):
    """`weight` (default None = the historical loss, bit for bit): per-step loss weights, same shape
    as `mask` (--letter-weights, src/letter_weights.py). Each step's likelihood (position mixture AND
    pen state) is multiplied by its weight; the normaliser stays mask.sum(), so weights whose mean is 1
    keep the loss on its usual scale, and all-ones weights give exactly the unweighted loss.

    `sigma_floor` puts a lower bound on the mixture's standard deviations.

    scriptify floors sigma at 1e-3 and this project never has -- and this
    project also has a documented 17% "jitter blob" rate, where the pen burns
    dozens of points inside a sub-millimetre box while the attention stalls.
    That is what a collapsed sigma looks like: nothing in the likelihood stops
    a component shrinking onto a single point it can predict perfectly, and a
    sampler drawing from it cannot move. Untested here; default 0.0 keeps the
    historical objective bit-for-bit.
    """
    eos_hat, pi_hat, mu1, mu2, s1_hat, s2_hat, rho_hat = split_mdn(out, M)
    log_pi = F.log_softmax(pi_hat, dim=-1)
    rho = torch.tanh(rho_hat)
    if sigma_floor > 0:
        s1 = torch.exp(s1_hat).clamp(min=sigma_floor)
        s2 = torch.exp(s2_hat).clamp(min=sigma_floor)
        log_s1, log_s2 = torch.log(s1), torch.log(s2)
    else:
        # the exact historical path: log(exp(x)) is x, so use s*_hat directly
        # rather than a log() that would differ in the last bits.
        s1 = torch.exp(s1_hat)
        s2 = torch.exp(s2_hat)
        log_s1, log_s2 = s1_hat, s2_hat

    x1 = target[..., 0:1]
    x2 = target[..., 1:2]
    x3 = target[..., 2]

    z1 = (x1 - mu1) / s1
    z2 = (x2 - mu2) / s2
    omr = torch.clamp(1.0 - rho ** 2, min=1e-6)
    Z = z1 ** 2 + z2 ** 2 - 2.0 * rho * z1 * z2
    log_N = (-Z / (2.0 * omr) - math.log(2.0 * math.pi)
             - log_s1 - log_s2 - 0.5 * torch.log(omr))
    log_mix = torch.logsumexp(log_pi + log_N, dim=-1)

    eos_p = torch.sigmoid(eos_hat)
    bern = x3 * torch.log(eos_p + 1e-8) + (1 - x3) * torch.log(1 - eos_p + 1e-8)
    # `eos_weight` scales the PEN-STATE term against the position mixture.
    #
    # Why it exists (2026-09-06). Daniel judged candidates word by word and
    # every reason he gave was a JOIN: "the way all the letters are connected",
    # "the exact way I would connect the e to f to o to r", "I make the f in
    # one stroke". Measured over 600 f's per model against 34 of his own, he
    # joins onward out of an `f` 76.5% of the time; N90 24.8%, ZS2 12.2%.
    # Overall join rate: his 31.4%, ZS2 15.9%, REV 46.3%.
    #
    # Pen state is exactly one of three numbers this loss predicts per step,
    # and at weight 1.0 it is worth the same as a single Bernoulli term next
    # to a 20-component bivariate mixture -- so the gradient barely cares where
    # the pen lifts. Selection cannot fix that: the ligature picker can only
    # rank draws the model already makes, and it never makes his `fo`/`fi`
    # joins often enough. This puts the join in the objective instead.
    #
    # Default 1.0 is the historical behaviour, bit-for-bit.
    nll = -(log_mix + eos_weight * bern) * mask
    if weight is not None:
        nll = nll * weight
    return nll.sum() / mask.sum().clamp(min=1.0)


# ---------------------------------------------------------------- data
def build_vocab(samples):
    chars = set()
    for s in samples:
        chars.update(s["text"])
    return {c: i for i, c in enumerate(sorted(chars))}


def align_coords(xy):
    """Rotate a line so its own regression baseline is horizontal.

    sjvasquez/handwriting-synthesis does this to every IAM line before
    anything else (`drawing.align`), and neither this project nor its IAM
    converter ever did. Every writer's slant and every scanner's skew is
    therefore a nuisance factor the model has to spend capacity explaining,
    on data where the same letter appears at many angles.
    """
    X = np.c_[np.ones(len(xy)), xy[:, 0]]
    try:
        offset, slope = np.linalg.lstsq(X, xy[:, 1], rcond=None)[0]
    except np.linalg.LinAlgError:
        return xy
    th = np.arctan(slope)
    R = np.array([[np.cos(th), -np.sin(th)],
                  [np.sin(th), np.cos(th)]])
    return xy.dot(R) - np.array([0.0, offset])


def denoise_strokes(xy, eos, window=7, order=3):
    """Savitzky-Golay smoothing per pen-down stroke (sjvasquez `drawing.denoise`).

    NOT the same thing as `--resample-ppc`, which measured WORSE and is
    disqualified: resampling re-SPACES the points and so deletes the pen-speed
    channel the model learns from. This leaves every point where it is in the
    sequence and only smooths its position, so the spacing -- and therefore the
    speed -- survives untouched.
    """
    try:
        from scipy.signal import savgol_filter
    except ImportError:
        return xy
    out = xy.copy()
    idx = np.flatnonzero(eos >= 0.5)
    start = 0
    for end in list(idx) + ([len(xy) - 1] if (len(idx) == 0 or idx[-1] != len(xy) - 1) else []):
        seg = slice(start, end + 1)
        n = end + 1 - start
        if n > window:
            out[seg, 0] = savgol_filter(xy[seg, 0], window, order, mode="nearest")
            out[seg, 1] = savgol_filter(xy[seg, 1], window, order, mode="nearest")
        start = end + 1
    return out


def preprocess_samples(samples, align=False, denoise=False, perline=False):
    """Apply the reference implementations' preprocessing, ONCE, up front.

    It has to happen before `compute_offset_stats` and before
    `compute_reference_height`, not inside the Dataset: aligning rotates the
    offsets and denoising shrinks them, so stats taken on the raw points would
    describe different data from what the model is then fed, and `ref_height`
    would size the export off an un-rotated line.
    """
    if not (align or denoise or perline):
        return samples
    out = []
    for s in samples:
        pts = np.asarray(s["points"], dtype=np.float64)
        if pts.shape[0] < 2 or pts.shape[1] < 4:
            out.append(s)
            continue
        xy, eos = pts[:, :2], pts[:, 3]
        if denoise:
            xy = denoise_strokes(xy, eos)
        if align:
            xy = align_coords(xy)
        if perline:
            # sjvasquez `drawing.normalize`: divide by THIS line's median step
            # length, so every writer arrives at the same pen speed and the
            # model spends no capacity on size. It also removes the scale trap
            # outright -- a tablet whose pixels are 9x smaller than IAM's
            # normalises to the same place. The cost is that writer size stops
            # being a learnable style dimension, which is why it is a flag.
            step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            m = float(np.median(step[step > 1e-9])) if (step > 1e-9).any() else 0.0
            if m > 1e-9:
                xy = xy / m
        q = pts.copy()
        q[:, :2] = xy
        out.append({**s, "points": q.tolist()})
    return out


def compute_offset_stats(samples):
    all_off = []
    for s in samples:
        pts = np.asarray(s["points"], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        all_off.append(np.diff(pts[:, :2], axis=0))
    if not all_off:
        raise ValueError("Dataset has no usable strokes.")
    all_off = np.concatenate(all_off, axis=0)
    return all_off.mean(0).astype(np.float32), (all_off.std(0) + 1e-8).astype(np.float32)


def compute_reference_height(samples):
    """Median vertical ink extent of ONE line, in this dataset's raw units.

    Baked into the checkpoint and used by export_vectors.py as a CONTENT-
    INDEPENDENT size reference. Scaling by the generated line's own bounding box
    instead makes physical letter size depend on whether the string happens to
    contain ascenders/descenders ("arm" has neither, so its body would be
    stretched to the full --height and come out ~3x too large).
    """
    hs = []
    for s in samples:
        pts = np.asarray(s["points"], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        hs.append(float(pts[:, 1].max() - pts[:, 1].min()))
    return float(np.median(hs)) if hs else 0.0


def split_strokes(pts):
    """Split an Nx4 point array into pen-down strokes on the eos flag."""
    strokes, start = [], 0
    for i in range(pts.shape[0]):
        if pts[i, 3] >= 0.5:
            strokes.append(pts[start:i + 1])
            start = i + 1
    if start < pts.shape[0]:
        strokes.append(pts[start:])
    return [s for s in strokes if s.shape[0] >= 1]


def resample_sample(s, target_ppc):
    """Re-space a sample's points by ARC LENGTH to ~target_ppc points/character.

    A drawing tablet samples on a clock; IAM sampled on a different one. Measured
    on this project that is 31.0 points per character against IAM's 21.5 -- a
    1.44x mismatch that per-dataset offset normalization does NOT remove, because
    normalization fixes the SCALE of a step, not how much of a letter one step
    covers. The pretrained LSTM has learned "this much pen movement per timestep,
    this much attention advance per timestep"; feeding it 1.44x more, shorter
    steps per character asks it to relearn exactly the stroke/attention coupling
    that makes text legible, which is what the fine-tunes visibly lost.

    Resampling is done per pen-down stroke and along arc length (not by dropping
    every k-th point), so stroke boundaries, corners and the eos convention all
    survive; only the spacing changes. `dt` is rewritten to keep each stroke's
    duration but is unused by the model anyway.
    """
    pts = np.asarray(s["points"], dtype=np.float64)
    text = s.get("text", "")
    if pts.shape[0] < 4 or len(text) < 1:
        return s
    strokes = split_strokes(pts)
    if not strokes:
        return s

    lengths = []
    for st in strokes:
        d = np.diff(st[:, :2], axis=0)
        lengths.append(float(np.sqrt((d ** 2).sum(1)).sum()) if st.shape[0] > 1 else 0.0)
    total_len = sum(lengths)
    if total_len <= 0:
        return s

    target_total = max(int(round(target_ppc * len(text))), 2 * len(strokes))
    out = []
    for st, L in zip(strokes, lengths):
        if st.shape[0] < 2 or L <= 0:
            keep = st.copy()
            keep[:, 3] = 0.0
            keep[-1, 3] = 1.0
            out.append(keep)
            continue
        n = max(2, int(round(target_total * L / total_len)))
        d = np.sqrt((np.diff(st[:, :2], axis=0) ** 2).sum(1))
        cum = np.concatenate([[0.0], np.cumsum(d)])
        want = np.linspace(0.0, cum[-1], n)
        x = np.interp(want, cum, st[:, 0])
        y = np.interp(want, cum, st[:, 1])
        dur = float(st[1:, 2].sum())
        seg = np.zeros((n, 4), dtype=np.float64)
        seg[:, 0], seg[:, 1] = x, y
        seg[1:, 2] = dur / (n - 1)
        seg[-1, 3] = 1.0
        out.append(seg)

    r = {"text": text, "points": np.concatenate(out, axis=0).tolist()}
    if s.get("writer") is not None:
        r["writer"] = s["writer"]
    return r


def subsample_sample(s, target_ppc):
    """Thin a sample IN TIME to ~target_ppc points/character. Keeps pen speed.

    THE DIFFERENCE FROM resample_sample, AND IT IS THE WHOLE POINT. That
    function re-spaces along ARC LENGTH and its own docstring says it is "not
    by dropping every k-th point" -- the variant named there was never tried,
    and arc-length re-spacing was then measured to make every configuration
    worse (6/6 legible without it, 0/6 with it). The reason is that the model
    never reads `dt`, so pen SPEED reaches it only through the SPACING of
    points: they bunch where the hand slowed at a corner and spread on a fast
    stroke. Uniform arc-length spacing deletes that channel and teaches a
    constant-velocity, robotic hand. Dropping every k-th sample in time does
    not: the bunching survives, there is simply less of it.

    And the mismatch it fixes is a RECORDING RATE, not a hand (2026-09-21):
    his tablet samples at 113 Hz and IAM was captured at 33 Hz, while he writes
    at 3.05 characters/second against IAM's 1.30 -- so he already writes 2.3x
    FASTER than the corpus he is being matched to, and 0 of his 732 lines reach
    IAM density because no wrist can close a sampling-rate gap.

    Measured over 120 of his lines at factor 1.46: 37.1 -> 25.4 points per
    character (IAM 25.4), path deviation median 0.00% of x-height and 99th
    percentile 5.89%.

    Thinning is per pen-down stroke, always keeping each stroke's first and
    last point, so stroke count and the eos convention survive exactly -- which
    the naive global every-k-th version does not (it lost a stroke on 4 lines
    in 120). One-point strokes pass through untouched; they are a real record
    shape here (a tapped i-dot).
    """
    pts = np.asarray(s["points"], dtype=np.float64)
    text = s.get("text", "")
    if pts.shape[0] < 4 or len(text) < 1 or target_ppc <= 0:
        return s
    have = pts.shape[0] / len(text)
    if have <= target_ppc:
        return s                                   # already at or below target
    k = have / target_ppc
    strokes = split_strokes(pts)
    if not strokes:
        return s
    out = []
    for st in strokes:
        if st.shape[0] <= 2:
            keep = st.copy()
        else:
            idx = np.unique(np.concatenate([
                np.round(np.arange(0.0, st.shape[0] - 1, k)).astype(int),
                [st.shape[0] - 1]]))
            keep = st[idx].copy()
        keep[:, 3] = 0.0
        keep[-1, 3] = 1.0
        out.append(keep)
    r = {"text": text, "points": np.concatenate(out, axis=0).tolist()}
    if s.get("writer") is not None:
        r["writer"] = s["writer"]
    return r


def points_per_char(samples):
    v = [len(s["points"]) / max(len(s["text"]), 1)
         for s in samples if s.get("text") and len(s.get("points", [])) > 1]
    return float(np.median(v)) if v else 0.0


def line_shape(samples):
    """Median ink height and width-per-character for a corpus."""
    h, w = [], []
    for s in samples:
        p = np.asarray(s["points"], dtype=np.float64)
        if p.shape[0] < 20:
            continue
        h.append(p[:, 1].max() - p[:, 1].min())
        if len(s.get("text", "")) >= 10:
            w.append((p[:, 0].max() - p[:, 0].min()) / len(s["text"]))
    return (float(np.median(h)) if h else 1.0,
            float(np.median(w)) if w else 1.0)


def rescale_samples(samples, fx, fy=None):
    """Scale coordinates, x and y independently.

    Rehearsal lines must be brought onto the personal pixel scale, or the shared
    offset normalization is set by whichever corpus has larger raw pixels. The
    original version used ONE factor, matched on mean |offset|. That silently
    imported the rehearsal corpus's PROPORTIONS along with its scale, and those
    proportions then dominated the output:

        after a single-factor rescale, IAM sat at 0.65x the writer's
        width-per-character -- and the fine-tuned model generated at exactly
        0.65x. Half of every batch was teaching a narrower hand.

    Scaling the axes independently, so the rehearsal corpus matches the writer's
    height AND width-per-character, keeps rehearsal doing its actual job
    (preventing the model forgetting the alphabet) without dragging the writer's
    proportions toward the corpus.
    """
    fy = fx if fy is None else fy
    out = []
    for s in samples:
        p = np.asarray(s["points"], dtype=np.float64).copy()
        p[:, 0] *= fx
        p[:, 1] *= fy
        # Preserve `writer`: dropping it collapses every rehearsal line into one
        # anonymous group, which silently disables same-writer style pairing.
        r = {"text": s["text"], "points": p.tolist()}
        if s.get("writer") is not None:
            r["writer"] = s["writer"]
        out.append(r)
    return out


class HandwritingDataset(Dataset):
    def __init__(self, samples, char_to_idx, mean, std, max_seq_len=None,
                 style_ref_len=0, seed=None, dequantize=0.0, deq_seed=0):
        # THE STYLE REFERENCE IS A RANDOM DRAW, and until 2026-09-06 it came
        # from the unseeded stdlib global RNG, which made every
        # style-conditioned fine-tune irreproducible. Measured cost: ft_N90 and
        # ft_EW1 are the same configuration and landed 4.44 apart in weight
        # space against a 10.62 displacement from base -- 42% of the whole
        # fine-tune, i.e. a run-to-run spread wider than most treatment effects
        # this project has tried to measure. seed=None preserves the historical
        # behaviour exactly (so old runs still reproduce as well as they ever
        # did); pass --seed to make a run repeatable.
        self.rng = random if seed is None else random.Random(seed)
        self.items = []
        self.writers = []
        # style_ref_len > 0 turns on same-writer style pairing: __getitem__ also
        # returns a DIFFERENT line by the same hand, truncated to this many
        # points, for the style encoder to read.
        self.style_ref_len = style_ref_len
        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
        # DEQUANTIZATION (--dequantize). His tablet reports INTEGER pixels at an
        # x-height of ~18 px and 113 Hz, so the pen moves 0-3 px per sample:
        # 57 distinct integer moves cover 90% of his steps, against 4,145 for
        # IAM (whose 19 px median step makes its own integer grid invisible).
        # A continuous MDN fitted to that can earn unbounded likelihood by
        # parking sub-pixel components on grid points, and measured, it does:
        # U(-1/2, 1/2) px of noise -- invisible on paper -- costs read3_eos8
        # 3.98 nats/point and the IAM base 0.46; dequantized, the base
        # predicts his held-out ink better than every fine-tune
        # (docs/REVIEW_2026-09-24.md section 1.2). The standard remedy for a
        # continuous density on discrete data (Theis et al. 2016) is to add
        # uniform noise of one quantum to every coordinate, fresh each epoch.
        # Applied only to lines whose coordinates are ALL integral, so rescaled
        # IAM rehearsal lines are untouched. deq_epoch selects the draw; -1 is
        # a fixed draw for validation. 0.0 is off and bit-identical.
        self.dequantize = float(dequantize)
        self.deq_seed = int(deq_seed) & 0x7FFFFFFF
        self.deq_epoch = 0
        self.std = std
        self.integral = []
        # Per-point letter labels for --pointer (s["_lab"], set by
        # pointer_model.attach_labels); returned only when return_labels is on,
        # so every other run sees the historical 3-tuple.
        self.labels = []
        self.return_labels = False
        # Per-character JOIN PLAN for --plan (s["_plan"], a (len(text), 6)
        # array set by plan_model.attach_plans); returned only when
        # return_plan is on, so every other run sees the historical tuples.
        self.plans = []
        self.return_plan = False
        # Per-point LOSS WEIGHTS for --letter-weights (s["_lw"], set by
        # letter_weights.attach); returned only when return_weights is on,
        # so every other run sees the historical tuples.
        self.lweights = []
        self.return_weights = False
        dropped_long = 0
        dropped_oov = 0
        for s in samples:
            pts = np.asarray(s["points"], dtype=np.float32)
            if pts.shape[0] < 2:
                continue
            if max_seq_len and pts.shape[0] > max_seq_len:
                dropped_long += 1
                continue
            integral = bool(np.all(pts[:, :2] == np.round(pts[:, :2])))
            xy = pts[:, :2]
            eos = pts[:, 3]
            # Reference-implementation preprocessing, off by default so every
            # existing checkpoint stays reproducible bit-for-bit.
            offsets = np.zeros_like(xy)
            offsets[1:] = np.diff(xy, axis=0)
            offsets = (offsets - mean) / std
            offsets[0] = 0.0
            stroke = np.concatenate([offsets, eos[:, None]], axis=1).astype(np.float32)
            # The attention window is POSITIONAL, so silently deleting an
            # out-of-vocab character would leave every following character
            # aligned against a glyph that was actually written -- the model
            # would be taught the wrong stroke for it. Drop the whole sample.
            if not s["text"] or any(c not in char_to_idx for c in s["text"]):
                dropped_oov += 1
                continue
            idxs = [char_to_idx[c] for c in s["text"]]
            # WORD MASKING. `mask_out` is a list of [start, end] point ranges
            # the writer marked bad inside an otherwise good line (see
            # tools/apply_verdicts.py). Those timesteps are dropped from the
            # LOSS while the line stays whole -- same strokes, same attention
            # window, same length. Splitting the line instead would shorten
            # already-short lines (his median is 37 characters) and break the
            # joins at the cut.
            #
            # The honest limitation: training is teacher-forced, so the masked
            # ink is still fed in as CONTEXT for later timesteps. The model is
            # never taught to DRAW it; it still sees it.
            keep = np.ones(stroke.shape[0], dtype=np.float32)
            for a_, b_ in (s.get("mask_out") or []):
                a_ = max(0, int(a_)); b_ = min(stroke.shape[0] - 1, int(b_))
                if b_ >= a_:
                    keep[a_:b_ + 1] = 0.0
            self.items.append((stroke, idxs, keep))
            self.labels.append(s.get("_lab"))
            self.plans.append(s.get("_plan"))
            self.lweights.append(s.get("_lw"))
            self.writers.append(s.get("writer"))
            self.integral.append(integral)
        self.dropped_long = dropped_long
        self.dropped_oov = dropped_oov

    def _build_writer_index(self):
        self.by_writer = {}
        for i, w in enumerate(self.writers):
            if w is None:
                continue
            self.by_writer.setdefault(w, []).append(i)
        # A writer with a single line cannot supply a DIFFERENT reference line,
        # so it falls back to itself -- harmless, and rare (IAM forms hold 3-13).
        #
        # TWO COUNTS, AND THEY ARE IN DIFFERENT UNITS. `pairable` is GROUPS, as
        # it always was and as the startup line prints it. `pairable_samples`
        # is LINES, which is what any check against len(dataset) needs: a
        # personal corpus tagged with 4 collection sessions has 4 pairable
        # groups covering all 444 lines, and comparing the 4 against the 444
        # fired a "only 4/444 samples have a second line" warning that was
        # simply wrong (verified: style reference was the line itself 0/20).
        self.pairable = sum(1 for v in self.by_writer.values() if len(v) > 1)
        self.pairable_samples = sum(len(v) for v in self.by_writer.values()
                                    if len(v) > 1)

    def style_ref(self, i, rng):
        """A different line by the same writer, as (T,3) float32."""
        w = self.writers[i] if i < len(self.writers) else None
        pool = self.by_writer.get(w) if w is not None else None
        j = i
        if pool and len(pool) > 1:
            for _ in range(4):
                j = pool[rng.randrange(len(pool))]
                if j != i:
                    break
        ref = self.items[j][0]
        if self.style_ref_len and ref.shape[0] > self.style_ref_len:
            ref = ref[:self.style_ref_len]
        return ref

    def __len__(self):
        return len(self.items)

    def _dequantized(self, i, stroke):
        """Offsets of line i with U(-q/2, q/2) px added to every raw point.

        Seeded by (deq_seed, line, epoch) so a run is repeatable and a line
        gets a fresh draw each epoch; the first offset stays 0 as in __init__.
        """
        ep = self.deq_epoch if self.deq_epoch is not None and self.deq_epoch >= 0 else 999_999
        rs = np.random.RandomState([self.deq_seed, int(i), int(ep)])
        u = rs.uniform(-0.5, 0.5, size=(stroke.shape[0], 2)) * self.dequantize
        out = stroke.copy()
        out[1:, :2] += ((u[1:] - u[:-1]) / self.std).astype(np.float32)
        return out

    def __getitem__(self, i):
        if self.return_weights:
            # --letter-weights (style_dim 0, no plan/pointer): the historical
            # 3-tuple plus this line's per-point weights (None = all ones)
            stroke, idxs, keep = self.items[i]
            if self.dequantize and self.integral[i]:
                stroke = self._dequantized(i, stroke)
            return stroke, idxs, keep, self.lweights[i]
        if self.return_plan:
            stroke, idxs, keep = self.items[i]
            if self.dequantize and self.integral[i]:
                stroke = self._dequantized(i, stroke)
            return stroke, idxs, keep, self.plans[i]
        if self.return_labels:
            stroke, idxs, keep = self.items[i]
            if self.dequantize and self.integral[i]:
                stroke = self._dequantized(i, stroke)
            return stroke, idxs, keep, self.labels[i]
        if self.dequantize and self.integral[i]:
            stroke, idxs, keep = self.items[i]
            stroke = self._dequantized(i, stroke)
            if not self.style_ref_len:
                return stroke, idxs, keep
            return stroke, idxs, keep, self.style_ref(i, self.rng)
        if not self.style_ref_len:
            return self.items[i]
        stroke, idxs, keep = self.items[i]
        return stroke, idxs, keep, self.style_ref(i, self.rng)


@torch.no_grad()
def evaluate(model, loader, M, device, eos_weight=1.0, sigma_floor=0.0, adv_weight=1.0):
    """Mean MDN loss over a held-out loader. Restores train mode on the way out.

    eos_weight MUST match the training objective. It used to default to 1.0
    here while train used --eos-weight, so validation -- and therefore early
    stopping -- scored a function the run was not optimising. Measured
    2026-09-06: the --eos-weight 8 and 20 arms early-stopped at epochs 103 and
    74 while the weight-1 arms ran the full 200, so the sweep silently
    confounded pen-state weight with training length.
    """
    if loader is None:
        return None
    was_training = model.training
    model.eval()
    total, nb = 0.0, 0
    for inputs, targets, mask, onehot, tmask, sref, slen in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        mask = mask.to(device)
        onehot = onehot.to(device)
        tmask = tmask.to(device)
        if getattr(model, "pointer", False):
            from pointer_model import adv_loss
            pk = [q.to(device) for q in sref]
            out, adv_logit = model(inputs, onehot, tmask, ptr=pk[:3])
            total += (mdn_loss(out.float(), targets, mask, M, eos_weight=eos_weight,
                               sigma_floor=sigma_floor)
                      + adv_weight * adv_loss(adv_logit, pk[3], pk[4])).item()
            nb += 1
            continue
        if getattr(model, "plan", False):
            # --plan: the collate put the (B, U, 6) plan in the style slot
            out = model(inputs, onehot, tmask, plan=sref.to(device))
            total += mdn_loss(out.float(), targets, mask, M,
                              eos_weight=eos_weight,
                              sigma_floor=sigma_floor).item()
            nb += 1
            continue
        style = (model.encode_style(sref.to(device), slen.to(device))
                 if sref is not None else None)
        out = model(inputs, onehot, tmask, style=style)
        total += mdn_loss(out.float(), targets, mask, M,
                          eos_weight=eos_weight,
                          sigma_floor=sigma_floor).item()
        nb += 1
    if was_training:
        model.train()
    return total / max(nb, 1)


def sample_lengths(ds):
    """Point count per sample, seeing through a random_split Subset (and the
    ConcatDataset that --extra-train builds)."""
    if isinstance(ds, torch.utils.data.Subset):
        base = sample_lengths(ds.dataset)
        return [base[i] for i in ds.indices]
    if isinstance(ds, torch.utils.data.ConcatDataset):
        return [n for d in ds.datasets for n in sample_lengths(d)]
    return [it[0].shape[0] for it in ds.items]


class BucketBatchSampler(torch.utils.data.Sampler):
    """Batch lines of SIMILAR length together.

    `make_collate` pads every batch out to its longest line, and the model
    steps through that padding exactly as slowly as through real ink -- the
    mask only stops it counting towards the loss, not towards the clock. With
    plain shuffling one 1200-point line therefore drags all 127 others up to
    1200 timesteps. Measured on iam_dataset.json: mean line 624 points, mean
    *padded* batch 1115, i.e. 44% of every epoch was spent stepping over
    padding. Bucketing brings the padded/real ratio from 1.79x to 1.05x, and
    wall-clock is linear in timesteps (measured 1.016), so that is a ~1.7x
    speedup for identical gradients-per-epoch.

    Shuffle, cut into pools of `pool` batches, sort each pool by length, then
    shuffle the resulting batch order. Batch *contents* stay random across
    epochs (a fresh permutation every time) while batch *composition* is
    length-homogeneous, and the model still does not see all the short lines
    before all the long ones.

    `max_tokens`, when set, caps batch_size * padded_length so a batch of very
    long lines is trimmed rather than blowing up VRAM -- peak memory is set by
    the worst bucket, which bucketing alone does not lower.
    """

    def __init__(self, lengths, batch_size, pool=20, max_tokens=0, seed=0):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.pool = max(1, pool) * batch_size
        self.max_tokens = max_tokens
        self.seed = seed
        self.epoch = 0
        self._cached = None

    def _build(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.lengths), generator=g).tolist()
        batches = []
        for i in range(0, len(order), self.pool):
            chunk = sorted(order[i:i + self.pool], key=lambda j: self.lengths[j])
            j = 0
            while j < len(chunk):
                take = self.batch_size
                if self.max_tokens:
                    # chunk is length-sorted, so the last item bounds the pad.
                    longest = self.lengths[chunk[min(j + take, len(chunk)) - 1]]
                    take = max(1, min(take, self.max_tokens // max(1, longest)))
                batches.append(chunk[j:j + take])
                j += take
        perm = torch.randperm(len(batches), generator=g).tolist()
        return [batches[i] for i in perm]

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._cached = None

    def __iter__(self):
        if self._cached is None:
            self._cached = self._build()
        yield from self._cached
        self._cached = None

    def __len__(self):
        if self._cached is None:
            self._cached = self._build()
        return len(self._cached)


def make_collate(vocab_size, with_style=False):
    def collate(batch):
        strokes = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        keeps = [b[2] for b in batch]
        refs = [b[3] for b in batch] if with_style else None
        B = len(batch)
        Lmax = max(s.shape[0] for s in strokes)
        Umax = max(len(t) for t in texts)

        padded = torch.zeros(B, Lmax, 3)
        mask = torch.zeros(B, Lmax)
        for i, s in enumerate(strokes):
            L = s.shape[0]
            padded[i, :L] = torch.from_numpy(s)
            mask[i, :L] = torch.from_numpy(keeps[i])

        onehot = torch.zeros(B, Umax, vocab_size)
        tmask = torch.zeros(B, Umax)
        for i, t in enumerate(texts):
            for j, idx in enumerate(t):
                onehot[i, j, idx] = 1.0
                tmask[i, j] = 1.0

        inputs = padded[:, :-1, :]
        targets = padded[:, 1:, :]
        mask = mask[:, 1:]

        if refs is None:
            return inputs, targets, mask, onehot, tmask, None, None
        Rmax = max(r.shape[0] for r in refs)
        rpad = torch.zeros(B, Rmax, 3)
        rlen = torch.zeros(B, dtype=torch.long)
        for i, r in enumerate(refs):
            L = r.shape[0]
            rpad[i, :L] = torch.from_numpy(r)
            rlen[i] = L
        return inputs, targets, mask, onehot, tmask, rpad, rlen
    return collate


# ---------------------------------------------------------------- train
def main():
    parser = argparse.ArgumentParser(description="Train handwriting synthesis model")
    parser.add_argument("--norm-perline", action="store_true",
                        help="divide each line by its own median step length "
                             "(sjvasquez drawing.normalize) instead of relying "
                             "on the dataset-global mean/std. Removes the "
                             "scale trap entirely; also removes writer size as "
                             "a style dimension.")
    parser.add_argument("--sigma-floor", type=float, default=0.0,
                        help="lower bound on the MDN's sigmas (scriptify uses "
                             "1e-3). 0 = off, historical objective unchanged.")
    parser.add_argument("--align", action="store_true",
                        help="rotate every line onto its own baseline before "
                             "training (sjvasquez does this to all of IAM; "
                             "this project never has).")
    parser.add_argument("--denoise", action="store_true",
                        help="Savitzky-Golay smooth each stroke's positions. "
                             "Unlike --resample-ppc this does not re-space the "
                             "points, so the pen-speed channel survives.")
    parser.add_argument("--grad-clip", type=float, default=GRAD_CLIP,
                        help=f"gradient-norm clip (default {GRAD_CLIP}, which "
                             "already matches sjvasquez; scriptify uses 5).")
    parser.add_argument("--resume-run", default=None, metavar="CKPT",
                        help="continue an INTERRUPTED run from its rolling "
                             "<out>_checkpoint.pth -- restores the optimiser, "
                             "the LR scheduler, the epoch counter, the best "
                             "score so far and the RNG, so the continuation is "
                             "the same experiment rather than a new one. "
                             "'auto' uses <out>_checkpoint.pth if it exists.")
    parser.add_argument("--ctc-loss", type=float, default=0.0,
                        help="weight of the READABILITY loss: a frozen "
                             "recogniser reads the model's own output and is "
                             "penalised when it cannot. 0 = off (historical "
                             "behaviour, bit-for-bit). See "
                             "ctc_readability_loss for why this is not "
                             "rehearsal in disguise.")
    parser.add_argument("--ctc-judge", default="recognizer.pth",
                        help="the recogniser used by --ctc-loss. It is FROZEN "
                             "and never trained.")
    parser.add_argument("--ctc-samples", type=int, default=4,
                        help="how many samples per batch to read. The judge "
                             "costs ~1.07 s per 4 on CPU against ~0.9 s for "
                             "the training step itself, so this is the "
                             "wall-clock dial.")
    parser.add_argument("--freeze-attn", action="store_true",
                        help="freeze lstm1 + window_layer (the attention "
                             "machinery) and train only the drawing path. "
                             "Letterform identity was measured to live "
                             "entirely in lstm2 + output_layer, and rehearsal "
                             "exists only to protect attention -- so this "
                             "aims to learn the writer's hand WITHOUT the "
                             "rehearsal that destroys it. See module_graft.py.")
    parser.add_argument("--freeze-writer", action="store_true",
                        help="fine-tune the style encoder only, leaving every "
                             "writing weight frozen. Cannot degrade legibility.")
    parser.add_argument("--style-dropout", type=float, default=0.0, metavar="P",
                        help="zero the style vector on this fraction of "
                             "training samples, so the model keeps an "
                             "unconditional branch and style can be amplified "
                             "at generation time. 0.0 is the historical "
                             "behaviour.")
    parser.add_argument("--subsample-ppc", type=float, default=0.0, metavar="PPC",
                        help="thin the personal data IN TIME to this many "
                             "points per character (IAM is ~25.4). Unlike "
                             "--resample-ppc this drops samples instead of "
                             "re-spacing them, so the pen-speed channel -- "
                             "which is what arc-length resampling destroyed -- "
                             "survives. 0 disables.")
    parser.add_argument("--film-lr", type=float, default=None, metavar="LR",
                        help="separate learning rate for the --film weights, "
                             "which start at the identity and have never been "
                             "trained, while the pretrained weights around "
                             "them are already converged (pretrained_long "
                             "finished at 1.56e-06). Omit to put them in the "
                             "same group as everything else.")
    parser.add_argument("--film", action="store_true",
                        help="give the style vector a per-unit GAIN on the "
                             "hidden states feeding the mixture, not only the "
                             "additive path it has today. Needs --style-dim "
                             "(or a style-conditioned checkpoint). Starts at "
                             "the exact identity, so a warm start is "
                             "numerically unchanged at epoch 0.")
    parser.add_argument("--fine-tune", dest="finetune", default=None,
                        metavar="PRETRAINED.pth",
                        help="Load these pretrained weights and fine-tune on "
                             "personal data at a low LR")
    parser.add_argument("--resume", default=None, metavar="CHECKPOINT.pth",
                        help="Continue PRETRAINING from this checkpoint (reuse its "
                             "vocab + normalization, keep the pretrain LR) instead "
                             "of starting the weights from scratch")
    parser.add_argument("--dataset", default=None,
                        help="JSON dataset (default: IAM when pretraining, "
                             "personal when fine-tuning)")
    parser.add_argument("--out", default=None,
                        help="Output checkpoint (default: pretrained_model.pth / "
                             "handwriting_model.pth)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Default: 64 for pretraining (good MPS throughput "
                             "without maxing memory), 16 for fine-tuning")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--mixtures", type=int, default=NUM_MIXTURES)
    parser.add_argument("--attn", type=int, default=NUM_ATTN)
    parser.add_argument("--style-dim", type=int, default=0, metavar="D",
                        help="Train a style-conditioned model with a D-dim style "
                             "vector (64 is a good default; 0 = off). Needs a "
                             "dataset carrying `writer` ids -- rerun "
                             "fetch_iam_data.py to add them. Pretrain only: the "
                             "encoder has to see many writers to learn what "
                             "style even means.")
    parser.add_argument("--allow-self-style-ref", action="store_true",
                        help="Permit training when no sample has a second line "
                             "by the same writer, so every style reference is "
                             "the target line itself. Only to reproduce a "
                             "pre-2026-09-17 run; see the abort message.")
    parser.add_argument("--style-ref-len", type=int, default=600, metavar="N",
                        help="Truncate each style reference line to N points.")
    parser.add_argument("--weight-noise", type=float, default=0.0, metavar="STD",
                        help="Adaptive weight noise with this initial std "
                             "(Graves used 0.075). 0 = off. He applied it by "
                             "RETRAINING an already-trained network, so use it "
                             "as a second phase via --resume, not from scratch.")
    parser.add_argument("--layers", type=int, default=2, choices=(2, 3),
                        help="Stacked LSTM layers. Graves used 3 for synthesis "
                             "(Table 3: 3 layers beat 1 by 15.3 nats); this repo "
                             "shipped 2. Pretrain only -- the vocabulary and "
                             "shape are frozen at fine-tune time.")
    parser.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Save a checkpoint every N epochs (default: 10)")
    parser.add_argument("--val-split", type=float, default=None,
                        help="Fraction held out to measure overfitting "
                             "(default: 0.1 fine-tuning, 0.02 pretraining; "
                             "0 disables). The saved model is the BEST epoch by "
                             "validation loss, not the last.")
    parser.add_argument("--eos-weight", type=float, default=1.0,
                        help="Weight on the PEN-STATE (lift/stay-down) term of "
                             "the MDN loss. 1.0 = historical behaviour. Higher "
                             "makes the model care where the pen lifts, which "
                             "is what letter JOINS are: he joins onward out of "
                             "an f 76.5%% of the time, the models 12-44%%. Try "
                             "3 to 20.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed the STYLE-REFERENCE draw so a run is "
                             "repeatable. Omit for the historical (unseeded) "
                             "behaviour. Style conditioning picks a random "
                             "other line by the same writer for every sample "
                             "of every epoch; unseeded, two identical configs "
                             "diverge by 42%% of their own displacement from "
                             "base (ft_N90 vs ft_EW1, 2026-09-06). Set this "
                             "for anything whose result you intend to compare.")
    parser.add_argument("--extra-train", default=None, metavar="FILE.json",
                        help="Records added to the TRAINING split only, after the "
                             "validation split is drawn (e.g. a model's own "
                             "accepted draws from src/self_train_data.py).")
    parser.add_argument("--dequantize", type=float, default=0.0, metavar="PX",
                        help="Add U(-PX/2, PX/2) to every raw coordinate of "
                             "integer-valued (tablet) lines, fresh each epoch; "
                             "validation uses one fixed draw. 1.0 = one tablet "
                             "pixel. His capture is so coarse that 57 integer "
                             "moves cover 90%% of his steps, and fine-tunes "
                             "earn ~4 nats/point predicting pixel rounding. "
                             "0 = off (historical, bit-identical).")
    parser.add_argument("--pointer", action="store_true",
                        help="Replace the soft attention window with a HARD letter "
                             "pointer + a learned advance/END head, and feed the "
                             "previous/next letters (src/pointer_model.py). Needs "
                             "--fine-tune (a base checkpoint warm-starts it; a "
                             "pointer checkpoint continues). Off = bit-identical.")
    parser.add_argument("--context", action="store_true",
                        help="The drawing layers also see the PREVIOUS and NEXT letters: "
                             "the soft window shifted by -1/+1, through new zero-initialised "
                             "weights (src/context_model.py). Needs --fine-tune; warm start "
                             "is bit-identical. Off = bit-identical.")
    parser.add_argument("--plan", action="store_true",
                        help="JOIN PLAN: every character carries 6 numbers (entry: word "
                             "start / joined in / after a lift; exit: joined out / lifted / "
                             "word end), labelled from the ink itself (src/plan_labels.py) "
                             "and read through the soft window by new zero-initialised "
                             "weights (src/plan_model.py). Needs --fine-tune; warm start is "
                             "bit-identical. Off = bit-identical.")
    parser.add_argument("--letter-weights", default=None, metavar="FILE.json",
                        help="per-point MDN loss weights by the letter each point of the WRITER's lines "
                             "belongs to (src/letter_weights.py; the table is chosen by a stated rule, "
                             "runs/scratch_0928g/RULE.txt). Includes the entry into the letter; normalised "
                             "to mean 1 over his lines; --extra-train lines weight 1; readability and "
                             "validation unweighted. Off by default (the historical loss, bit for bit).")
    parser.add_argument("--plan-labels", default="data/derived/plan_labels.json",
                        metavar="FILE", help="Cache of per-line plan labels (computed "
                        "on first use with the frozen judge).")
    parser.add_argument("--pointer-labels", default="data/derived/pointer_labels.json",
                        metavar="FILE", help="Cache of per-point letter labels "
                        "(CTC forced alignment, computed on first use).")
    parser.add_argument("--pointer-align", default=None, metavar="CKPT",
                        help="Take the pointer's letter labels from THIS soft-window "
                             "model's own attention (monotone path through its phi) "
                             "instead of the judge's CTC alignment; use a separate "
                             "--pointer-labels cache file.")
    parser.add_argument("--adv-weight", type=float, default=1.0,
                        help="Weight of the pointer's advance BCE against the mixture loss.")
    parser.add_argument("--new-lr", type=float, default=1e-3,
                        help="LR for the pointer's NEW parameters (zero-initialised "
                             "input weights + advance head); the pretrained weights "
                             "keep --lr.")
    parser.add_argument("--anchor", type=float, default=0.0,
                        help="L2 penalty pulling the weights toward the "
                             "checkpoint they were loaded from, applied DURING "
                             "fine-tuning (0 = off, the historical behaviour). "
                             "Unlike interpolate.py's alpha, which shrinks every "
                             "weight uniformly afterwards, this lets the "
                             "optimiser choose which weights to spend. Try "
                             "1e-4 to 1e-2; higher pins harder to base.")
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="Also keep a PERMANENT copy of the weights every N "
                             "epochs as <out>_eNNN.pth (the --checkpoint-every "
                             "file is overwritten each time, so it cannot show "
                             "how quality moves along the epoch axis).")
    parser.add_argument("--patience", type=int, default=None,
                        help="Stop early if validation loss has not improved for "
                             "N epochs (default: 20 fine-tuning, 0 = never when "
                             "pretraining)")
    parser.add_argument("--lr-patience", type=int, default=5,
                        help="Halve the LR if validation loss has not improved for "
                             "N epochs (default: 5). Keep below --patience or early "
                             "stop fires before the LR ever gets a chance to drop.")
    parser.add_argument("--lr-factor", type=float, default=0.5,
                        help="Multiply LR by this when --lr-patience triggers "
                             "(default: 0.5, i.e. halve it)")
    parser.add_argument("--min-lr", type=float, default=1e-6,
                        help="Floor for the LR scheduler (default: 1e-6)")
    parser.add_argument("--no-bucket", dest="bucket", action="store_false",
                        help="Disable length-bucketed batching and shuffle "
                             "purely at random. Bucketing is on by default "
                             "because ~44%% of an unbucketed epoch is spent "
                             "stepping over padding (see BucketBatchSampler).")
    parser.add_argument("--bucket-pool", type=int, default=20,
                        help="Bucketing randomness: batches are drawn from a "
                             "shuffled pool of this many batches (default: 20). "
                             "Larger = less padding, less batch-content "
                             "randomness.")
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="Cap batch_size * padded_length, trimming batches "
                             "of very long lines so they cannot blow up VRAM "
                             "(default: 0 = no cap). Peak memory is set by the "
                             "longest bucket, which bucketing alone does not "
                             "lower.")
    parser.add_argument("--resample-ppc", type=float, default=0.0, metavar="N",
                        help="Fine-tune only. Arc-length resample every personal "
                             "sample to N points per character before training. "
                             "Use 'auto' semantics by passing the pretrain "
                             "corpus density (~21.5 here). A tablet samples ~1.44x "
                             "denser than IAM and that mismatch is not removed by "
                             "offset normalization; see resample_sample().")
    parser.add_argument("--rehearse", type=int, default=0, metavar="N",
                        help="Fine-tune only. Mix N randomly-chosen lines from "
                             "--rehearse-data into every epoch alongside the "
                             "personal samples, so the model cannot forget the "
                             "alphabet it already knows (classic rehearsal "
                             "against catastrophic forgetting). The IAM lines are "
                             "rescaled onto the personal pixel scale first.")
    parser.add_argument("--rehearse-data", default="data/iam_dataset.json",
                        help="Corpus to draw --rehearse samples from.")
    parser.add_argument("--rehearse-seed", type=int, default=1234)
    parser.add_argument("--amp", choices=("on", "off"), default="off",
                        help="Mixed precision on CUDA (default: OFF). Measured "
                             "on an RTX 4070 Super at hidden=512/batch=128: "
                             "fp32 0.711 s/batch vs AMP 0.866 s/batch -- AMP is "
                             "22%% SLOWER here, because the per-timestep GEMMs "
                             "are far too small to use tensor cores and the "
                             "extra cast per op only adds dispatch to a loop "
                             "that is already dispatch-bound. It also forces "
                             "the window's exp() back down to fp16 at the bmm, "
                             "where a large alpha overflows.")
    args = parser.parse_args()
    if args.seed is not None:
        # Nothing seeded torch's global RNG before (review 2026-09-27), so a
        # fresh model's initial weights differed between runs with the same
        # --seed. Fine-tunes load their weights, so for them this is inert.
        torch.manual_seed(args.seed)

    if args.finetune and args.resume:
        raise SystemExit("Use either --fine-tune or --resume, not both.")
    finetune = args.finetune is not None
    resume = args.resume is not None
    load_path = args.finetune or args.resume      # checkpoint to load (None = fresh)
    dataset_path = find_file(args.dataset or (PERSONAL_DATASET if finetune else IAM_DATASET))
    out_path = args.out or (MODEL_PATH if finetune else PRETRAINED_PATH)
    lr = args.lr if args.lr is not None else (1e-4 if finetune else 5e-4)
    epochs = args.epochs if args.epochs is not None else (
        200 if finetune else 100 if resume else 30)
    batch_size = args.batch_size if args.batch_size is not None else (16 if finetune else 64)
    # Fine-tuning is where overfitting actually bites: 200 epochs over ~100
    # personal lines will memorise them, and training loss alone never says so.
    val_split = args.val_split if args.val_split is not None else (0.1 if finetune else 0.02)
    patience = args.patience if args.patience is not None else (20 if finetune else 0)

    anchor_ref = None       # set below when --anchor is used on a fine-tune
    device = get_device()
    use_amp = device.type == "cuda" and args.amp == "on"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        # The fp32 path is the default now (see --amp); TF32 keeps its GEMMs
        # fast on Ampere+ at a precision that is still far above fp16's.
        torch.backends.cuda.matmul.allow_tf32 = True
    mode = "FINE-TUNE" if finetune else "RESUME" if resume else "PRETRAIN"
    print(f"[{mode}] device={device} amp={use_amp} dataset={dataset_path} out={out_path} "
          f"bs={batch_size} lr={lr} epochs={epochs}")

    if not os.path.exists(dataset_path):
        hint = ("Run collect_data.py first." if finetune
                else "Run fetch_iam_data.py first to build the IAM dataset.")
        raise SystemExit(f"No dataset at {dataset_path}. {hint}")
    with open(dataset_path, "r") as f:
        samples = json.load(f)
    if not samples:
        raise SystemExit("Dataset is empty.")
    print(f"Loaded {len(samples)} samples.")

    # ---- density matching + rehearsal (fine-tune only) ----
    if args.resample_ppc and finetune:
        before = points_per_char(samples)
        samples = [resample_sample(s, args.resample_ppc) for s in samples]
        print(f"Resampled personal data: {before:.1f} -> "
              f"{points_per_char(samples):.1f} points per character "
              f"(target {args.resample_ppc:.1f}).")
    elif args.resample_ppc:
        print("NOTE: --resample-ppc only applies with --fine-tune; ignored.")

    if args.subsample_ppc and finetune:
        before = points_per_char(samples)
        samples = [subsample_sample(s, args.subsample_ppc) for s in samples]
        print(f"Subsampled personal data IN TIME: {before:.1f} -> "
              f"{points_per_char(samples):.1f} points per character "
              f"(target {args.subsample_ppc:.1f}; IAM is ~25.4). Pen speed is "
              f"preserved -- this drops samples, it does not re-space them.")
    elif args.subsample_ppc:
        print("NOTE: --subsample-ppc only applies with --fine-tune; ignored.")

    # Personal samples carry no `writer` field, so with style conditioning on
    # they would each fall back to using THEMSELVES as the style reference --
    # which lets the encoder cheat by copying content instead of learning style.
    # They are all one hand, so label them as one writer and they pair with each
    # other. Rehearsal lines keep their own IAM writer ids.
    if args.style_dim or (load_path and torch.load(load_path, map_location="cpu")
                          .get("config", {}).get("style_dim")):
        for s_ in samples:
            s_.setdefault("writer", "__personal__")

    n_personal = len(samples)
    if args.rehearse and finetune:
        if not os.path.exists(args.rehearse_data):
            raise SystemExit(f"--rehearse needs {args.rehearse_data} "
                             "(run fetch_iam_data.py, or pass --rehearse-data).")
        with open(args.rehearse_data, "r") as f:
            pool = json.load(f)
        rng = np.random.default_rng(args.rehearse_seed)
        pick = rng.choice(len(pool), size=min(args.rehearse, len(pool)),
                          replace=False)
        reh = [pool[int(i)] for i in pick]
        # Bring the rehearsal corpus onto the personal pixel scale, otherwise the
        # single shared mean/std is set by whichever corpus has bigger raw pixels
        # (IAM offsets are ~9x larger here) and the personal strokes normalize to
        # near zero -- the model would simply ignore them.
        ph, pw = line_shape(samples[:n_personal])
        rh, rw = line_shape(reh)
        fy = float(ph / rh) if rh > 0 else 1.0
        fx = float(pw / rw) if rw > 0 else fy
        reh = rescale_samples(reh, fx, fy)
        print(f"Rehearsal: mixing {len(reh)} lines from {args.rehearse_data} "
              f"(rescaled x{fx:.4f} horizontally, x{fy:.4f} vertically to match "
              f"your line shape; {points_per_char(reh):.1f} pts/char).")
        samples = samples + reh
    elif args.rehearse:
        print("NOTE: --rehearse only applies with --fine-tune; ignored.")

    # ---- build / load model + vocab ----
    ptr_warm = False                               # set when --pointer warm-starts
    if load_path:                                  # --fine-tune or --resume
        # Resolve a bare name against checkpoints/ (restructure of 2026-09-06);
        # an explicit path is honoured untouched. Every command recorded in
        # docs/TRAINING_LOG.md passes these bare.
        load_path = find_file(load_path)
        if not os.path.exists(load_path):
            raise SystemExit(f"Checkpoint not found: {load_path}")
        ckpt = torch.load(load_path, map_location=device)
        char_to_idx = ckpt["char_to_idx"]                 # REUSE saved vocab (window is index-based)
        cfg = ckpt["config"]
        want_film = bool(cfg.get("film")) or args.film
        if args.plan or cfg.get("plan"):
            if args.context or args.pointer:
                raise SystemExit("--plan cannot be combined with --context or --pointer.")
            from plan_model import plan_from_checkpoint
            model, warm = plan_from_checkpoint(ckpt["model_state"], cfg)
            model = model.to(device)
            args.plan = True
            print(f"PLAN model {'warm-started from' if warm else 'continued from'} {load_path}: "
                  f"{sum(q.numel() for q in model.new_parameters()):,} new zero-initialised weights "
                  f"(per-character join plan through the soft window).")
        elif args.context or cfg.get("context"):
            from context_model import context_from_checkpoint
            model, warm = context_from_checkpoint(ckpt["model_state"], cfg)
            model = model.to(device)
            args.context = True
            print(f"CONTEXT model {'warm-started from' if warm else 'continued from'} {load_path}: "
                  f"{sum(q.numel() for q in model.new_parameters()):,} new zero-initialised weights "
                  f"(previous/next letter through the shifted soft window).")
        elif args.pointer or cfg.get("pointer"):
            from pointer_model import pointer_from_checkpoint
            model, warm = pointer_from_checkpoint(ckpt["model_state"], cfg)
            model = model.to(device)
            ptr_warm = warm
            args.pointer = True
            print(f"POINTER model {'warm-started from the soft-window' if warm else 'continued from the pointer'} "
                  f"checkpoint {load_path}: {sum(q.numel() for q in model.new_parameters()):,} "
                  f"new parameters (zero-initialised inputs + advance head).")
        else:
            model = HandwritingSynthesisModel(cfg["vocab_size"], hidden=cfg["hidden"],
                                              n_mix=cfg["mixtures"], n_attn=cfg["attn"],
                                              layers=cfg.get("layers", 2),
                                              style_dim=cfg.get("style_dim", 0),
                                              film=want_film).to(device)
        # the pointer model loaded (and checked) its own weights above
        missing, unexpected = (([], []) if (args.pointer or args.context or args.plan) else
                               model.load_state_dict(ckpt["model_state"], strict=False))
        # Adding --film to a checkpoint that has none is the intended warm
        # start, and it is the ONLY thing allowed to be missing: anything else
        # means the shapes disagree and the run would silently train a
        # partially random model.
        stray = [k for k in missing if not k.startswith("film.")] + list(unexpected)
        if stray:
            raise SystemExit(f"Checkpoint does not match this model: {stray[:6]}")
        if missing:
            if not model.style_dim:
                raise SystemExit("--film needs a style-conditioned checkpoint "
                                 "or --style-dim; this one has style_dim 0.")
            print(f"FiLM added to {load_path} at the identity "
                  f"({sum(p_.numel() for p_ in model.film.parameters()):,} new "
                  f"weights); output is unchanged until training moves them.")
        M = cfg["mixtures"]
        print(f"Loaded weights from {load_path} "
              f"(vocab={cfg['vocab_size']}, hidden={cfg['hidden']}).")
        if args.anchor > 0:
            # Snapshot the loaded weights BEFORE any optimiser step, detached,
            # as the anchor for --anchor's L2 penalty. Cheap: one extra copy of
            # a 2.5M-parameter model (~10 MB).
            anchor_ref = {n: q.detach().clone()
                          for n, q in model.named_parameters()}
            print(f"Anchored fine-tune ON: L2 pull toward {load_path} "
                  f"at lambda={args.anchor:g} over "
                  f"{sum(q.numel() for q in anchor_ref.values()):,} weights.")
    else:
        if args.pointer or args.context or args.plan:
            raise SystemExit("--pointer/--context/--plan need --fine-tune CHECKPOINT (they "
                             "warm-start from a trained model).")
        char_to_idx = build_vocab(samples)
        model = HandwritingSynthesisModel(len(char_to_idx), hidden=args.hidden,
                                          n_mix=args.mixtures, n_attn=args.attn,
                                          layers=args.layers,
                                          style_dim=args.style_dim,
                                          film=args.film).to(device)
        M = args.mixtures
        print(f"New model. Vocab size: {len(char_to_idx)}")
        if len(samples) < 1000:
            print("NOTE: pretraining works best with thousands of lines (full "
                  "IAM ~13k). Small here will limit the base model's quality.")

    # BEFORE anything reads the points: the stats, the size reference and the
    # Dataset must all see the same data, and a --resume reuses stats that were
    # computed under whatever flags the original run used.
    if args.align or args.denoise or args.norm_perline:
        samples = preprocess_samples(samples, args.align, args.denoise,
                                     args.norm_perline)
        print(f"Preprocessing ON: {'align ' if args.align else ''}"
              f"{'denoise ' if args.denoise else ''}"
              f"{'norm-perline' if args.norm_perline else ''}"
              f" -- applied before the offset stats and the size reference.")
        if resume or load_path:
            print("  NOTE: the checkpoint's own mean/std were computed under "
                  "whatever flags ITS run used. Match them or the model sees a "
                  "different scale from the one it learned.")

    if resume:
        # Continue with the SAME normalization the weights were trained with, so
        # the model keeps seeing inputs on the scale it already learned.
        mean = np.asarray(ckpt["mean"], dtype=np.float32)
        std = np.asarray(ckpt["std"], dtype=np.float32)
        ref_height = ckpt.get("ref_height") or compute_reference_height(samples)
        print(f"Reusing checkpoint normalization (mean={mean.tolist()}, "
              f"std={std.tolist()}).")
    else:
        # Normalize by the CURRENT data's own stats so the model always sees
        # unit-scale offsets (this is what makes IAM->personal transfer work even
        # though the pixel scales differ).
        mean, std = compute_offset_stats(samples)
        # Size reference comes from the PERSONAL lines only. With --rehearse the
        # sample list also holds IAM lines, and the exported physical letter size
        # must track your handwriting, not a blend of yours and the corpus.
        ref_height = compute_reference_height(samples[:n_personal])
    print(f"Size reference: median line height = {ref_height:.1f} raw units.")

    style_dim = args.style_dim if not load_path else cfg.get("style_dim", 0)
    if args.pointer:
        if style_dim or args.extra_train:
            raise SystemExit("--pointer is only wired for style_dim 0 and no --extra-train.")
        if args.pointer_align:
            from pointer_model import attach_self_labels
            n_lab = attach_self_labels(samples, find_file(args.pointer_align), args.pointer_labels)
        else:
            from pointer_model import attach_labels
            n_lab = attach_labels(samples, args.pointer_labels)
        if n_lab < len(samples):
            # Dropping a line would change the seed-1234 validation split and
            # make the pointer arm incomparable with its control. Refuse.
            raise SystemExit(f"--pointer: {len(samples) - n_lab}/{len(samples)} lines "
                             f"have no usable letter alignment; refusing to drop them.")
        print(f"Pointer labels: {n_lab}/{len(samples)} lines aligned ({args.pointer_labels}).")
        if ptr_warm:
            from pointer_model import init_hazard
            hb, ha = init_hazard(model, samples, char_to_idx)
            print(f"Per-letter advance hazard fitted on these lines: BCE {hb:.4f} -> {ha:.4f}.")
    plan_xh = None
    if args.plan:
        if style_dim:
            raise SystemExit("--plan is only wired for style_dim 0 checkpoints.")
        from plan_model import attach_plans
        from plan_labels import corpus_xh, summary as plan_summary
        # x-height of the WRITER's own lines (not rehearsal, not --extra-train)
        plan_xh = corpus_xh(samples[:n_personal])
        pc = attach_plans(samples, args.plan_labels, xh=plan_xh)
        n_unk = sum(1 for e, x in pc if "?" in e or "?" in x)
        print(f"Plan labels ({args.plan_labels}, x-height {plan_xh:.2f}): {plan_summary(pc)}; "
              f"{n_unk}/{len(pc)} lines have an unlabelled boundary (zeros there).")
    lw_summary = None
    if args.letter_weights:
        if style_dim or args.plan or args.pointer:
            raise SystemExit("--letter-weights is only wired for style_dim 0 checkpoints without "
                             "--plan/--pointer.")
        from letter_weights import attach as attach_letter_weights
        # the WRITER's own lines only (not rehearsal); --extra-train lines are loaded
        # below without weights, i.e. weight 1
        lw_summary = attach_letter_weights(samples[:n_personal], args.letter_weights,
                                           max_seq_len=args.max_seq_len)
    dataset = HandwritingDataset(samples, char_to_idx, mean, std,
                                 max_seq_len=args.max_seq_len,
                                 style_ref_len=args.style_ref_len if style_dim else 0,
                                 seed=args.seed, dequantize=args.dequantize,
                                 deq_seed=args.seed if args.seed is not None else 0)
    if args.dequantize:
        print(f"Dequantization ON: U(-{args.dequantize / 2:g}, {args.dequantize / 2:g}) px "
              f"on {sum(dataset.integral)}/{len(dataset)} integer-valued lines, fresh "
              f"each epoch; validation uses one fixed draw. Val loss is NOT "
              f"comparable with un-dequantized runs (it drops the ~4 nats/pt the "
              f"pixel grid was worth).")
    if style_dim:
        dataset._build_writer_index()
        print(f"Style conditioning ON (dim {style_dim}): "
              f"{len(dataset.by_writer)} writers, {dataset.pairable} with a "
              f"second line to use as a style reference "
              f"({dataset.pairable_samples}/{len(dataset)} lines covered).")
        # THIS LINE PRINTED "0 writers, 0 with a second line" ON EVERY
        # STYLE-CONDITIONED FINE-TUNE THIS PROJECT EVER RAN, AND NOBODY READ IT.
        #
        # style_ref() needs a DIFFERENT line by the same hand. The pairing is
        # keyed on a `writer` field, IAM sets it from the form stem, and
        # collect_raw.py has never set one -- so the personal corpus arrives
        # with writer=None on every sample, _build_writer_index() skips them
        # all, and the fallback in style_ref() hands back the TARGET LINE
        # ITSELF. Verified 2026-09-17 on handwriting_merged733.json: 731 lines,
        # 0 writer groups, 0 pairable, and the reference was the line itself
        # 20 times out of 20.
        #
        # That turns the 64-dim conditioning channel into a compressed copy of
        # the answer. The network reads the line off it instead of off the
        # character window, and at generation time the channel holds a generic
        # multi-line average instead -- a different distribution entirely. It
        # is a mechanism for "the fine-tune cannot spell" that is none of the
        # twenty-three levers in docs/HANDOFF.md, and every identity result
        # measured through a style-conditioned fine-tune was measured through
        # it. So this now stops the run rather than printing a zero.
        if dataset.pairable_samples == 0 and not args.allow_self_style_ref:
            raise SystemExit(
                "\nABORT: style conditioning is on but NO sample has a second "
                "line by the same writer.\n"
                "Every style reference would be the target line itself, which "
                "leaks the answer into\nthe conditioning channel and teaches "
                "the model to ignore the text.\n\n"
                "Fix: give each sample a `writer` field (one id per collection "
                "session is enough --\nper-session beats one global id, since "
                "a hand drifts between sittings).\n"
                "Or pass --allow-self-style-ref to reproduce the historical "
                "behaviour deliberately.\n")
        if 0 < dataset.pairable_samples < 0.5 * len(dataset):
            print(f"WARNING: only {dataset.pairable_samples}/{len(dataset)} samples "
                  f"have a second line by the same writer; the rest will use "
                  f"themselves as the style reference, which leaks content "
                  f"into the style vector.")
    if dataset.dropped_long:
        print(f"Skipped {dataset.dropped_long} lines longer than "
              f"{args.max_seq_len} points (raise --max-seq-len to keep them).")
    if dataset.dropped_oov:
        print(f"Skipped {dataset.dropped_oov} samples whose characters are not "
              f"in the {'pretrained ' if finetune else ''}vocabulary.")
    if len(dataset) == 0:
        raise SystemExit("No usable samples after preprocessing.")
    dataset.return_labels = bool(args.pointer)
    dataset.return_plan = bool(args.plan)
    dataset.return_weights = bool(args.letter_weights)
    print(f"Training on {len(dataset)} samples.")

    pin = device.type == "cuda"
    collate = make_collate(model.vocab_size, with_style=bool(style_dim))
    if args.pointer:
        from pointer_model import make_pointer_collate, adv_loss
        collate = make_pointer_collate(model.vocab_size)
    if args.plan:
        from plan_model import make_plan_collate
        collate = make_plan_collate(model.vocab_size)

    n_val = int(len(dataset) * val_split) if val_split > 0 else 0
    if n_val > 0 and len(dataset) - n_val >= 1:
        # Fixed seed so the split is identical across runs -- otherwise "best
        # val loss" is not comparable between a run and its --resume.
        gen = torch.Generator().manual_seed(1234)
        train_ds, val_ds = torch.utils.data.random_split(
            dataset, [len(dataset) - n_val, n_val], generator=gen)
        print(f"Holding out {n_val} samples for validation "
              f"({len(train_ds)} train).")
    else:
        train_ds, val_ds = dataset, None
        if val_split > 0:
            print("Dataset too small to hold out a validation split.")

    # --extra-train: lines that join the TRAINING split only, drawn AFTER the
    # validation split, so validation is still exactly his held-out lines (the
    # same seed-1234 split every earlier run on this dataset used). Built for
    # self-training on a model's own accepted draws (src/self_train_data.py):
    # those are in his pixel space, share his mean/std, and are continuous, so
    # --dequantize leaves them alone.
    extra_ds = None
    if args.extra_train:
        if style_dim:
            raise SystemExit("--extra-train is only wired for style_dim 0 models.")
        with open(find_file(args.extra_train)) as f:
            extra_samples = json.load(f)
        if args.plan:
            epc = attach_plans(extra_samples, args.plan_labels, xh=plan_xh)
            print(f"Plan labels for --extra-train: {plan_summary(epc)}.")
        extra_ds = HandwritingDataset(extra_samples, char_to_idx, mean, std,
                                      max_seq_len=args.max_seq_len,
                                      dequantize=args.dequantize,
                                      deq_seed=args.seed if args.seed is not None else 0)
        extra_ds.return_plan = bool(args.plan)
        extra_ds.return_weights = bool(args.letter_weights)    # no "_lw": weight 1
        train_ds = torch.utils.data.ConcatDataset([train_ds, extra_ds])
        print(f"Extra TRAIN lines: {len(extra_ds)} from {args.extra_train} "
              f"(dropped {extra_ds.dropped_long} long, {extra_ds.dropped_oov} OOV); "
              f"train is now {len(train_ds)}, validation unchanged.")

    # --letter-weights: the TRAINING loader carries the per-point weights (in the
    # style slot); validation keeps the plain collate, so val loss is unweighted.
    train_collate = collate
    if args.letter_weights:
        from letter_weights import make_weight_collate
        train_collate = make_weight_collate(collate)
    if args.bucket:
        # --seed now also sets the BATCH ORDER (review 2026-09-27: the sampler
        # always used seed 0, so "seed" replicates differed only through the
        # unseeded readability sampler). No --seed = 0 = the historical order.
        bucket_sampler = BucketBatchSampler(
            sample_lengths(train_ds), batch_size, pool=args.bucket_pool,
            max_tokens=args.max_tokens, seed=args.seed if args.seed is not None else 0)
        loader = DataLoader(train_ds, batch_sampler=bucket_sampler,
                            collate_fn=train_collate, num_workers=0, pin_memory=pin)
    else:
        bucket_sampler = None
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            collate_fn=train_collate, num_workers=0, pin_memory=pin)
    # The validation loader is deliberately NOT bucketed: evaluate() averages
    # per-batch means, so regrouping the val set would shift the reported
    # number and break comparability with every earlier run's best_val.
    val_loader = (DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=collate, num_workers=0, pin_memory=pin)
                  if val_ds is not None else None)
    n_batches = len(loader)
    awn = None
    if args.weight_noise > 0:
        awn = AdaptiveWeightNoise(model, init_std=args.weight_noise)
        print(f"Adaptive weight noise ON: {len(awn.params)} weight tensors, "
              f"initial std {args.weight_noise} (Graves used 0.075).")
        if not (resume or finetune):
            print("NOTE: Graves applied weight noise by RETRAINING an already "
                  "trained network. Starting from scratch with it is untested here.")
    noise_params = awn.noise_parameters() if awn else []
    if awn is not None:
        train_points = sum(int(m.sum()) for _, _, m, *_ in
                           torch.utils.data.DataLoader(
                               train_ds, batch_size=64, collate_fn=collate))
        print(f"  complexity cost amortised over {train_points:,} training points "
              f"({awn.complexity_cost(train_points):.3f} per point at init).")
    else:
        train_points = 0
    # --freeze-writer: the sharpest test of the claim that style lives in the
    # style vector rather than in the weights. If it does, training ONLY the
    # style encoder should move the output toward the writer's hand while
    # leaving general handwriting ability exactly intact -- a fine-tune that
    # cannot cause catastrophic forgetting, because the weights that do the
    # writing never move. If it does not, the claim is wrong and the style
    # vector is decoration.
    if getattr(args, "freeze_writer", False):
        if not getattr(model, "style_dim", 0):
            raise SystemExit("--freeze-writer needs a style-conditioned model")
        froz = 0
        for n, p in model.named_parameters():
            if not n.startswith("style_encoder."):
                p.requires_grad_(False)
                froz += p.numel()
        live = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"--freeze-writer: training the style encoder only "
              f"({live:,} params live, {froz:,} frozen).")
    # --freeze-attn: train the DRAWING path only, holding the attention
    # machinery at its pretrained values.
    #
    # Motivated by a measured dissociation (module_graft.py, TRAINING_LOG).
    # Grafting modules between a base and a rehearsal-0 fine-tune showed that
    # letterform identity follows the drawing path COMPLETELY -- whoever
    # supplies lstm2 + output_layer supplies the letterforms, regardless of
    # whose attention is attached:
    #
    #     base attention + personal drawing -> 24/26 glyphs the writer's, p=0.0000
    #     personal attention + base drawing -> 14/26,                     p=0.8450
    #
    # while legibility is NOT localised: it needs attention and drawing to be
    # mutually consistent, so both grafts scored 0/72 and 4/72 acceptance. The
    # conclusion is that the writer's hand can be learned in lstm2 +
    # output_layer alone, but the two halves must be trained TOGETHER to stay
    # compatible -- which is exactly what a graft cannot do and a frozen-
    # attention fine-tune can.
    #
    # The point is to sidestep the rehearsal cliff. Rehearsal exists to stop
    # fine-tuning wrecking the attention rhythm (the personal corpus samples at
    # 31.0 points/char against IAM's 21.5, so the pen learns to crawl while the
    # window marches). If attention CANNOT move, that damage cannot happen, and
    # rehearsal -- which is what drags letterforms back toward IAM, and which
    # every adopted model has had too much of -- should not be needed.
    #
    # Unrelated to --freeze-writer above, which failed for a reason that cannot
    # arise here: it froze every weight and trained only the style ENCODER,
    # whose output is an unbounded INPUT to every layer; it grew to norm 3.71
    # against the ~0.20 the base was trained on and the frozen network broke.
    # Here the trained parameters are weights, and no input can drift.
    if getattr(args, "freeze_attn", False):
        ATTN = ("lstm1.", "window_layer.")
        froz = 0
        for n, p in model.named_parameters():
            if any(n.startswith(pre) for pre in ATTN):
                p.requires_grad_(False)
                froz += p.numel()
        if froz == 0:
            raise SystemExit("--freeze-attn matched no parameters -- check the "
                             "module names for this architecture")
        live = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"--freeze-attn: attention frozen ({froz:,} params), training the "
              f"drawing path + style encoder ({live:,} params live).")

    # TWO LEARNING RATES, AND THE REASON IS MEASURED (2026-09-21).
    # `pretrained_long.pth` finished its run at LR 1.56e-06, after
    # ReduceLROnPlateau had halved it repeatedly (runs/logs/vast_long.log).
    # Resuming it at the 5e-4 pretrain default -- or at 2e-4, or even 5e-5 --
    # is 32x to 320x the scale it converged at, and it shows immediately:
    # against a frozen-weight control of val -1.9492 / train -2.1302, ONE epoch
    # costs 0.18 nats on BOTH (val -1.77, train -1.92) at every LR from 5e-5 to
    # 2e-4, flat afterwards rather than recovering. Adam moves each weight by
    # about `lr` per step regardless of gradient size, so an epoch at 5e-5 is
    # ~0.009 of drift per weight, and this minimum is sharper than that.
    #
    # But --film's parameters have never been trained at all: they start at the
    # exact identity and need a real LR to become anything. One LR cannot serve
    # both, so the new parameters get their own group.
    ptr_params = model.new_parameters() if (args.pointer or args.context or args.plan) else []
    ptr_ids = {id(q) for q in ptr_params}
    film_params = [q for n, q in model.named_parameters()
                   if n.startswith("film.") and q.requires_grad]
    film_ids = {id(q) for q in film_params}
    trainable = [p for p in model.parameters()
                 if p.requires_grad and id(p) not in film_ids and id(p) not in ptr_ids]
    groups = [{"params": trainable + noise_params, "lr": lr}]
    if ptr_params:
        groups.append({"params": ptr_params, "lr": args.new_lr})
        print(f"Two LR groups: pretrained weights at {lr:.2e}, "
              f"{sum(q.numel() for q in ptr_params):,} new weights at {args.new_lr:.2e} "
              f"(clipped separately).")
    if film_params and args.film_lr is not None:
        groups.append({"params": film_params, "lr": args.film_lr})
        print(f"Two LR groups: pretrained weights at {lr:.2e}, "
              f"{sum(q.numel() for q in film_params):,} FiLM weights at "
              f"{args.film_lr:.2e}.")
    elif film_params:
        groups[0]["params"] = groups[0]["params"] + film_params
    optimizer = torch.optim.Adam(groups, lr=lr)
    scaler = GradScaler(device.type, enabled=use_amp)
    # Decays the LR when validation loss plateaus, instead of the coarse manual
    # "run at a fixed LR, eyeball when it stalls, restart by hand at a lower LR"
    # process this project used across its first three pretrain/resume runs --
    # that produced a run (see TRAINING_LOG.md) whose late epochs, at a fixed LR
    # that had already stopped helping, degraded generation stability even while
    # validation loss kept posting new bests. Keep --lr-patience < --patience so
    # the LR gets a chance to drop before early stopping gives up entirely.
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor,
        patience=args.lr_patience, min_lr=args.min_lr)

    ckpt_save_path = out_path.replace(".pth", "_checkpoint.pth")
    ckpt_mode = "finetune" if finetune else "pretrain"
    best_val, best_epoch, since_best = float("inf"), 0, 0
    start_epoch = 1

    # ---------------------------------------------- continue after a shutdown
    rr = args.resume_run
    if rr == "auto":
        rr = ckpt_save_path if os.path.exists(ckpt_save_path) else None
    if rr:
        if not os.path.exists(rr):
            raise SystemExit(f"--resume-run: no such checkpoint: {rr}")
        st = torch.load(rr, map_location=device, weights_only=False)
        if "epoch" not in st:
            # Written before resume existed, or by a run that predates this
            # code: it can supply weights but not the optimiser, LR or epoch,
            # and continuing from weights alone is a DIFFERENT experiment, not
            # a continuation. Explicit --resume-run refuses; "auto" means
            # "continue if you can", so it starts the cell over and says so.
            msg = (f"{rr} carries no training state (written before "
                   "--resume-run existed).")
            if args.resume_run != "auto":
                raise SystemExit(f"--resume-run: {msg} Use --fine-tune "
                                 "instead, knowingly.")
            print(f"{msg}\nStarting this run from the beginning -- resuming "
                  "from weights alone would splice two LR schedules together "
                  "and silently make it a different experiment.")
            st = None
        if st is not None:
            model.load_state_dict(st["model_state"])
            optimizer.load_state_dict(st["optimizer_state"])
            lr_scheduler.load_state_dict(st["scheduler_state"])
            if st.get("scaler_state") is not None:
                scaler.load_state_dict(st["scaler_state"])
            best_val = st.get("best_val", float("inf"))
            best_epoch = st.get("best_epoch", 0)
            since_best = st.get("since_best", 0)
            start_epoch = int(st["epoch"]) + 1
            rng = st.get("rng") or {}
            try:
                if rng.get("torch") is not None:
                    torch.set_rng_state(torch.as_tensor(rng["torch"],
                                                        dtype=torch.uint8))
                if rng.get("numpy") is not None:
                    np.random.set_state(tuple(rng["numpy"]))
                if rng.get("python") is not None:
                    random.setstate(tuple(
                        tuple(x) if isinstance(x, list) else x
                        for x in rng["python"]))
            except Exception as e:                      # a restored stream that
                print(f"RNG restore skipped ({e}).")    # will not load is not
            prev = st.get("run_args") or {}             # worth losing the run over
            differs = [k for k in ("ctc_loss", "eos_weight", "rehearse", "lr",
                                   "batch_size", "dataset", "seed", "pointer", "context",
                                   "adv_weight", "pointer_align", "pointer_labels",
                                   "dequantize", "extra_train", "plan", "plan_labels",
                                   "letter_weights")
                       if k in prev and prev[k] != getattr(args, k, prev[k])]
            if differs:
                raise SystemExit(
                    f"--resume-run: {rr} was written by a run with different "
                    f"{', '.join(differs)}. Resuming would silently splice two "
                    "experiments together.")
            if start_epoch > epochs:
                print(f"{rr} is already at epoch {st['epoch']} of {epochs}; "
                      "nothing to do.")
            else:
                print(f"Resuming {rr} at epoch {start_epoch}/{epochs} "
                      f"(best {best_val:.4f} @ {best_epoch}, "
                      f"lr {optimizer.param_groups[0]['lr']:.2e}).")
    # SEED best_val WHEN RESUMING. Starting at inf means epoch 1 always counts
    # as an improvement, so a resumed run overwrites the checkpoint it resumed
    # from with whatever epoch 1 produced -- which is usually worse, because the
    # LR schedule restarts. Prefer the value recorded in the checkpoint; fall
    # back to evaluating the loaded weights once, which costs one validation
    # pass and makes the guarantee hold for older checkpoints too.
    if resume and val_loader is not None:
        seeded = ckpt.get("val_loss")
        if seeded is None:
            dataset.deq_epoch = -1           # fixed validation draw
            seeded = evaluate(model, val_loader, M, device, args.eos_weight,
                              args.sigma_floor, args.adv_weight)
            print(f"Resumed weights score val {seeded:.4f} (measured); "
                  f"a later epoch must beat it to be saved.")
        else:
            print(f"Resumed weights score val {seeded:.4f} (from checkpoint); "
                  f"a later epoch must beat it to be saved.")
        if seeded is not None and math.isfinite(seeded):
            best_val = seeded

    # Sampling is a TRAINING-time device only. Validation, checkpointing and
    # generation all use the mean weights, so an exported model is deterministic
    # and costs nothing extra at inference.
    # ------------------------------------------------ readability in the loop
    ctc_judge = ctc_g2j = None
    if args.ctc_loss > 0:
        from recognizer import load_recognizer as _load_rec
        jpath = find_file(args.ctc_judge) or args.ctc_judge
        ctc_judge, jck = _load_rec(jpath, torch.device("cpu"))
        ctc_judge.eval()
        for _q in ctc_judge.parameters():
            _q.requires_grad_(False)     # FROZEN: it is a ruler, not a student
        i2c = {v: k for k, v in char_to_idx.items()}
        ctc_g2j = torch.zeros(model.vocab_size, dtype=torch.long, device=device)
        hit = 0
        for gi in range(model.vocab_size):
            c = i2c.get(gi)
            if c is not None and c in jck["char_to_idx"]:
                ctc_g2j[gi] = jck["char_to_idx"][c] + 1   # +1: index 0 is blank
                hit += 1
        g_mean_t = torch.tensor(np.asarray(mean), dtype=torch.float32, device=device)
        g_std_t = torch.tensor(np.asarray(std), dtype=torch.float32, device=device)
        j_mean_t = torch.tensor(np.asarray(jck["mean"]), dtype=torch.float32,
                                device=device)
        j_std_t = torch.tensor(np.asarray(jck["std"]), dtype=torch.float32,
                               device=device)
        print(f"Readability loss ON: weight {args.ctc_loss}, judge {jpath}, "
              f"{args.ctc_samples} samples/batch, {hit}/{model.vocab_size} "
              f"characters shared with the judge's vocabulary.")

    model.train()
    nonfinite_total = 0
    # WHICH lines get the readability term used to come from torch's GLOBAL
    # RNG, which nothing seeds -- so two runs with the same --seed differed
    # (found 2026-09-27 by review; two fresh processes drew different seeds).
    # Its own generator, seeded from --seed and saved in the resume state.
    ctc_gen = torch.Generator().manual_seed(args.seed if args.seed is not None else 0)
    if rr and st is not None and (st.get("rng") or {}).get("ctc") is not None:
        ctc_gen.set_state(torch.as_tensor(st["rng"]["ctc"], dtype=torch.uint8))
    # Reproducible style dropout (see --style-dropout). Seeded once per run;
    # a --resume-run picks up a fresh stream, which is the same guarantee
    # the bucket sampler gives.
    drop_gen = torch.Generator().manual_seed(
        args.seed if args.seed is not None else 0)
    best_extra = ({"dequantize": args.dequantize} if args.dequantize else None)
    if lw_summary is not None:          # provenance only; absent unless --letter-weights
        best_extra = dict(best_extra or {}, letter_weights=args.letter_weights,
                          letter_weights_sha1=lw_summary["sha1"])
    for epoch in range(start_epoch, epochs + 1):
        total, nb, nonfinite = 0.0, 0, 0
        ctc_run, ctc_nb = 0.0, 0
        adv_run, adv_nb = 0.0, 0
        dataset.deq_epoch = epoch            # fresh dequantization draw (if on)
        if extra_ds is not None:
            extra_ds.deq_epoch = epoch
        if bucket_sampler is not None:
            bucket_sampler.set_epoch(epoch)
            n_batches = len(bucket_sampler)
        for bi, (inputs, targets, mask, onehot, tmask, sref, slen) in enumerate(loader, 1):
            inputs = inputs.to(device, non_blocking=pin)
            targets = targets.to(device, non_blocking=pin)
            mask = mask.to(device, non_blocking=pin)
            onehot = onehot.to(device, non_blocking=pin)
            tmask = tmask.to(device, non_blocking=pin)
            ptrpack = None
            if args.pointer:
                ptrpack = [q.to(device, non_blocking=pin) for q in sref]
                sref = None
            planpack = None
            if args.plan:
                planpack = sref.to(device, non_blocking=pin)   # (B, U, 6), style slot
                sref = None
            lwpack = None
            if args.letter_weights:
                lwpack = sref.to(device, non_blocking=pin)     # (B, L-1) point weights, style slot
                sref = None
            # Sample the weights BEFORE the forward pass and restore the
            # means before the optimiser step, so gradients flow to the means
            # and sigmas rather than to a one-off perturbed copy.
            if awn is not None:
                awn.sample()
            style = None
            if sref is not None:
                style = model.encode_style(sref.to(device, non_blocking=pin),
                                           slen.to(device, non_blocking=pin))
                if args.style_dropout > 0:
                    # STYLE DROPOUT. Zeroing the style vector on a fraction of
                    # samples trains the SAME weights to write both with a hand
                    # and without one, which buys two things. It stops the
                    # conditioned model drifting away from the unconditioned
                    # base that is the only reliably legible thing here; and it
                    # leaves a usable unconditional branch at generation time,
                    # so style can be EXTRAPOLATED after training
                    # (classifier-free guidance, Ho & Salimans 2022) instead of
                    # being fixed by the run. That matters on this project
                    # specifically: a training seed moves the held-out median
                    # by sd 0.104, so a knob that can be swept inside ONE model
                    # is worth more than another configuration that cannot be
                    # ranked against its own replicates.
                    # Its OWN generator, seeded from --seed. torch's global
                    # RNG is never seeded in this file, so drawing from it
                    # would have made --seed a lie on exactly the runs the
                    # flag exists to make comparable -- the same defect the
                    # 2026-09-06 audit found in the style-reference draw.
                    keep = (torch.rand(style.size(0), 1, generator=drop_gen)
                            >= args.style_dropout).float().to(style.device)
                    style = style * keep
            with autocast(device.type, enabled=use_amp):
                if ptrpack is not None:
                    out, adv_logit = model(inputs, onehot, tmask, ptr=ptrpack[:3])
                elif planpack is not None:
                    out = model(inputs, onehot, tmask, plan=planpack)
                else:
                    out = model(inputs, onehot, tmask, style=style)
            loss = mdn_loss(out.float(), targets, mask, M,
                            eos_weight=args.eos_weight,
                            sigma_floor=args.sigma_floor,
                            weight=lwpack)
            if ptrpack is not None:
                al = adv_loss(adv_logit, ptrpack[3], ptrpack[4])
                loss = loss + args.adv_weight * al
                adv_run += float(al.detach())
                adv_nb += 1
            if awn is not None:
                loss = loss + awn.complexity_cost(train_points)
            if anchor_ref is not None:
                # ANCHORED FINE-TUNE (--anchor). Penalise moving away from the
                # pretrained weights while learning the writer's hand.
                #
                # Why this is not the blend. `interpolate.py --alpha` shrinks
                # EVERY weight uniformly AFTER training, and the alpha-valley
                # measurement showed that is catastrophic (4% acceptance at
                # effective alpha 0.2, against 88% for base and 19% for the
                # fine-tune itself). A penalty applied DURING training lets the
                # optimiser choose which weights it can afford to spend -- it
                # can move the few that carry letterform and leave the rest
                # near base. That is the textbook remedy for catastrophic
                # forgetting and it is the one class of fix this project's
                # twenty-three measured negatives never tried.
                pen = sum(((q - anchor_ref[n]) ** 2).sum()
                          for n, q in model.named_parameters()
                          if n in anchor_ref)
                loss = loss + args.anchor * pen
            if ctc_judge is not None:
                sel = torch.randperm(inputs.shape[0], generator=ctc_gen)[:args.ctc_samples].to(inputs.device)
                cl = ctc_readability_loss(out, targets, mask, onehot, tmask, M,
                                          g_mean_t, g_std_t, ctc_judge,
                                          j_mean_t, j_std_t, ctc_g2j, sel)
                if cl is not None and torch.isfinite(cl):
                    loss = loss + args.ctc_loss * cl.to(loss.device)
                    ctc_run += float(cl.detach())
                    ctc_nb += 1

            # A single non-finite batch used to poison everything downstream:
            # `total` became nan for the whole epoch, so the log read "train
            # nan" whether one batch or every batch had blown up, and
            # ReduceLROnPlateau then spent 40 epochs halving the LR against a
            # nan validation loss before early stopping noticed. Skip the batch
            # instead, count it, and say so. See TRAINING_LOG.md (run B2).
            batch_loss = loss.item()
            if not math.isfinite(batch_loss):
                nonfinite += 1
                nonfinite_total += 1
                if awn is not None:
                    awn.restore()
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable + noise_params, args.grad_clip)
            if ptr_params:
                torch.nn.utils.clip_grad_norm_(ptr_params, args.grad_clip)
            # Restore the mean weights BEFORE stepping: the gradient was taken
            # at the sampled point (which is what variational inference wants),
            # but the update must be applied to the means, not left on top of a
            # random perturbation that would then be re-perturbed next batch.
            if awn is not None:
                awn.restore()
            scaler.step(optimizer)
            scaler.update()

            total += batch_loss
            nb += 1
            # Live, in-place progress so you can watch the GPU work. The
            # trailing spaces clear any leftover characters from a longer line.
            print(f"\rEpoch {epoch:4d}/{epochs} | batch {bi:4d}/{n_batches} "
                  f"| loss {batch_loss:9.4f}     ", end="", flush=True)

        if nonfinite:
            print(f"\r{' ' * 78}\rWARNING: skipped {nonfinite}/{nonfinite + nb} "
                  f"non-finite batches this epoch ({nonfinite_total} total).")
        # Skipping batches saves the epoch mean, but not a model that has
        # already gone to nan -- once the weights are non-finite every future
        # epoch is wasted, and the best checkpoint on disk is the only thing
        # worth keeping. Stop rather than burn hours producing nan.
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            print(f"\r{' ' * 78}\rABORT: model weights went non-finite at epoch "
                  f"{epoch}. Best checkpoint (val {best_val:.4f} @ epoch "
                  f"{best_epoch}) is intact at {out_path}. Retry from it with "
                  f"--resume at a lower --lr.")
            break

        dataset.deq_epoch = -1               # ONE fixed draw, so epochs compare
        val_loss = evaluate(model, val_loader, M, device, args.eos_weight,
                              args.sigma_floor, args.adv_weight)
        improved = val_loss is not None and val_loss < best_val - 1e-4
        if improved:
            best_val, best_epoch, since_best = val_loss, epoch, 0
            # Keep the BEST weights, not the newest: past the overfitting point
            # the last epoch is strictly worse than one we already had.
            save_checkpoint(out_path, model, char_to_idx, mean, std,
                            ckpt_mode, ref_height, val_loss=best_val,
                            extra=best_extra)
        elif val_loss is not None:
            since_best += 1

        if val_loss is not None:
            lr_before = optimizer.param_groups[0]["lr"]
            lr_scheduler.step(val_loss)
            lr_after = optimizer.param_groups[0]["lr"]
            if lr_after < lr_before:
                print(f"\r{' ' * 78}\rLR reduced: {lr_before:.2e} -> {lr_after:.2e} "
                      f"(val loss plateaued {args.lr_patience} epochs)")

        # ALWAYS print a per-epoch summary. This used to fire only on epoch 1,
        # every tenth epoch, or on an improvement -- which meant a run that was
        # steadily getting WORSE printed almost nothing and was invisible.
        # Measured cost of that: an adaptive-weight-noise run collapsed from
        # val -1.5182 to -0.0143 and ran unattended for 15 epochs, because the
        # only lines in the log were epoch 1 and epoch 10. A failing run is
        # exactly the one you need to see.
        if True:
            # Overwrite the live line with a permanent, newline-terminated summary
            # (longer than the progress line, so nothing is left behind).
            extra = ""
            if val_loss is not None:
                extra = (f" | val {val_loss:9.4f}"
                         f"{'  <- best, saved' if improved else f'  ({since_best} since best)'}")
            ctc_note = (f" | read {ctc_run / ctc_nb:6.3f}" if ctc_nb else "")
            if adv_nb:
                ctc_note += f" | adv {adv_run / adv_nb:6.4f}"
            print(f"\r{' ' * 78}\rEpoch {epoch:4d}/{epochs} "
                  f"| train {total / max(nb, 1):9.4f}{ctc_note}{extra}")

        # KEEP a snapshot of this exact epoch, under its own name. The rolling
        # checkpoint above is overwritten every time, so the epoch axis has
        # never been observable: every fine-tune on this project reports "best
        # epoch 198/200" -- i.e. validation loss is still improving when
        # training stops -- while free-running generation is destroyed. Loss
        # cannot answer whether that is undertraining or catastrophic
        # forgetting, because a checkpoint has already posted the best loss of
        # any run here and generated garbage. Only judged generation can, and
        # that needs the intermediate weights kept.
        if args.snapshot_every and epoch % args.snapshot_every == 0:
            snap = out_path.replace(".pth", f"_e{epoch:03d}.pth")
            save_checkpoint(snap, model, char_to_idx, mean, std,
                            ckpt_mode, ref_height)
            print(f"\r{' ' * 78}\rSnapshot saved -> {snap}")

        if epoch % args.checkpoint_every == 0:
            # Overwrite in place, atomically. Do NOT delete it afterwards: this
            # file IS the crash-recovery copy and must survive until the final
            # model has been written.
            save_checkpoint(ckpt_save_path, model, char_to_idx, mean, std,
                            ckpt_mode, ref_height, extra={
                                "epoch": epoch,
                                "optimizer_state": optimizer.state_dict(),
                                "scheduler_state": lr_scheduler.state_dict(),
                                "scaler_state": (scaler.state_dict()
                                                 if use_amp else None),
                                "best_val": best_val,
                                "best_epoch": best_epoch,
                                "since_best": since_best,
                                "run_args": vars(args),
                                "rng": {
                                    "torch": torch.get_rng_state().tolist(),
                                    "ctc": ctc_gen.get_state().tolist(),
                                    "numpy": list(np.random.get_state()),
                                    "python": list(random.getstate()),
                                },
                            })
            # Clear the live \r progress line before printing over it.
            print(f"\r{' ' * 78}\rCheckpoint saved -> {ckpt_save_path} (epoch {epoch})")

        if patience and since_best >= patience:
            print(f"\r{' ' * 78}\rEarly stop: validation loss has not improved "
                  f"for {patience} epochs (best {best_val:.4f} @ epoch {best_epoch}).")
            break

    # Finalize a dangling live line if the last epoch wasn't a summary epoch.
    if epochs != 1 and epochs % 10 != 0:
        print()

    if val_loader is None:
        save_checkpoint(out_path, model, char_to_idx, mean, std, ckpt_mode, ref_height)
    elif best_epoch == 0:                     # never improved -> nothing written yet
        save_checkpoint(out_path, model, char_to_idx, mean, std, ckpt_mode, ref_height)
    # The final model is safely on disk, so the rolling recovery copy can go.
    if os.path.exists(ckpt_save_path):
        os.remove(ckpt_save_path)
    print(f"Saved {'fine-tuned' if finetune else 'pretrained'} model to {out_path}")
    if val_loader is not None and best_epoch:
        print(f"  (best epoch {best_epoch}, validation loss {best_val:.4f})")
        if best_epoch < epoch * 0.5:
            print("  NOTE: the best epoch was early in the run -- it was "
                  "overfitting after that. Fewer epochs would do.")
    if not finetune:
        print(f"Next: python3 train_model.py --fine-tune {out_path}")


if __name__ == "__main__":
    main()
