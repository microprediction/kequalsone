"""Self-evaluation: the network forecasts at every position of the window, scores its own past forecasts as it goes, and feeds
running summaries of those scores (the analogue of laplace's running log-evidence, residual variance and PIT history) to a
corrector that adjusts the final forecast.

    base      Palindrome or Control (kequalsone.palindrome): gives, at each position t >= ctx, 21 quantiles of x_t from x_{<t}
    channels  from the base's forecasts at positions < t and the realised x: PIT u_s and standardised error e_s, summarised by
              EWMAs at two rates: mean(u - 1/2), mean((u - 1/2)^2) - 1/12 (dispersion: + too narrow, - too wide), mean(e),
              mean(|e|), and the last PIT and error. Everything at t uses forecasts for positions < t only.
    corrector zero-initialised MLP(channels, base summary) -> (location shift in width units, log width scale) applied to the
              base's final forecast: q' = q50 + exp(dw) (q - q50) + dl (q95 - q05). Starts as the base exactly.

Teacher forcing: in-window forecasts use the realised past values, as the online model would at deployment.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .palindrome import Centre, Control, Palindrome, pinball, LEVELS21


def _pit(q, y):
    """Where y falls on the 21-quantile ladder, linear between knots, flat tails at 0.01 and 0.99."""
    lv = LEVELS21.to(q.dtype)
    below = (q <= y[:, None]).to(q.dtype).sum(dim=1).long()                 # number of quantiles at or below y
    k = torch.clamp(below, 1, 20)
    q_lo, q_hi = q.gather(1, (k - 1)[:, None])[:, 0], q.gather(1, k[:, None])[:, 0]
    p_lo, p_hi = lv[k - 1], lv[k]
    frac = torch.clamp((y - q_lo) / torch.clamp(q_hi - q_lo, min=1e-12), 0.0, 1.0)
    u = p_lo + frac * (p_hi - p_lo)
    u = torch.where(below == 0, torch.full_like(u, 0.01), u)
    u = torch.where(below == 21, torch.full_like(u, 0.99), u)
    return u


NCH = 10


def running_channels(q_in, x_in, fast=0.1, slow=0.02):
    """Running summaries at the END of the window from the in-window forecasts q_in (B, P, 21) of x_in (B, P): EWMAs at two
    rates of (u - 1/2), (u - 1/2)^2 - 1/12, the standardised error e and |e|, plus the last u - 1/2 and e. (B, NCH)."""
    B, P, _ = q_in.shape
    u = torch.stack([_pit(q_in[:, p], x_in[:, p]) for p in range(P)], 1)                     # (B, P)
    width = torch.clamp(q_in[:, :, 18] - q_in[:, :, 2], min=1e-12)                             # q90 - q10
    e = torch.clamp((x_in - q_in[:, :, 10]) / width, -10.0, 10.0)
    du = u - 0.5
    out = []
    for f in (du, du * du - 1.0 / 12.0, e, e.abs()):
        for rate in (fast, slow):
            m = torch.zeros(B, dtype=q_in.dtype)
            for p in range(P):
                m = (1 - rate) * m + rate * f[:, p]
            out.append(m)
    out += [du[:, -1], e[:, -1]]
    return torch.stack(out, 1)


def correct(corr, q_next, ch, s):
    """The corrector's adjustment of the base quantiles: q50 + exp(dw) (q - q50) + dl (q90 - q10), plus, for a corrector with
    21 extra outputs, a per-level offset in units of (q90 - q10) with the result re-sorted (shape changes, not only affine).
    ``s`` is the context scale the summary features are expressed in."""
    med = q_next[:, 10]
    w = torch.clamp(q_next[:, 18] - q_next[:, 2], min=1e-12)
    summary = torch.stack([med / s, torch.log(w / s), (q_next[:, 20] - q_next[:, 0]) / w], 1)
    out = corr(torch.cat([ch, summary], 1))
    dl, dw = out[:, 0], torch.clamp(out[:, 1], -3.0, 3.0)
    q = med[:, None] + torch.exp(dw)[:, None] * (q_next - med[:, None]) + (dl * w)[:, None]
    if out.shape[1] > 2:
        q = torch.sort(q + torch.clamp(out[:, 2:23], -3.0, 3.0) * w[:, None], dim=1).values
    return q


def recon_logpdf(q, y, levels=LEVELS21, mult=0.5):
    """Differentiable twin of the canonical reconstruction (skaters benchmarks fixed_bandwidth_quantile_dist): a Gaussian
    mixture with one component per quantile, weight (p_{i+1} - p_{i-1}) / 2 (0 and 1 at the ends, floored at 1e-6, normalised),
    mean q_i and std ``mult`` times the local knot spacing (floored at 1e-9). Returns log density of y, per row."""
    lv = levels.to(q.dtype)
    lower = torch.cat([torch.zeros(1, dtype=q.dtype), lv[:-1]])
    upper = torch.cat([lv[1:], torch.ones(1, dtype=q.dtype)])
    w = torch.clamp((upper - lower) / 2.0, min=1e-6)
    logw = torch.log(w / w.sum())
    sp = torch.empty_like(q)
    sp[:, 0] = (q[:, 1] - q[:, 0]).abs()
    sp[:, -1] = (q[:, -1] - q[:, -2]).abs()
    sp[:, 1:-1] = (q[:, 2:] - q[:, :-2]).abs() / 2.0
    sig = torch.clamp(mult * sp, min=1e-9)
    z = (y[:, None] - q) / sig
    comp = logw[None, :] - 0.5 * z * z - torch.log(sig) - 0.5 * math.log(2 * math.pi)
    return torch.logsumexp(comp, dim=1)


def make_corrector(hidden=64, per_level=False):
    corr = nn.Sequential(nn.Linear(NCH + 3, hidden), nn.GELU(), nn.Linear(hidden, 23 if per_level else 2)).double()
    nn.init.zeros_(corr[-1].weight); nn.init.zeros_(corr[-1].bias)
    return corr


class SelfEvalFM(nn.Module):
    """Self-evaluation around a FROZEN forecaster whose quantiles are supplied: q_pos (B, P+1, 21) holds its forecasts for the
    last P in-window positions and for the next value. Only the corrector has parameters."""

    def __init__(self, ctx=128, hidden=64, fast=0.1, slow=0.02, per_level=False):
        super().__init__()
        self.ctx, self.fast, self.slow = ctx, fast, slow
        self.corr = make_corrector(hidden, per_level)

    def forward(self, x, q_pos, y=None):
        q_in, q_next = q_pos[:, :-1], q_pos[:, -1]
        x_in = x[:, -q_in.shape[1]:]
        ch = running_channels(q_in, x_in, self.fast, self.slow)
        s = torch.sqrt((x[:, -self.ctx:] ** 2).mean(dim=1)) + 1e-12
        q = correct(self.corr, q_next, ch, s)
        res = dict(qX=q, q_base=q_next, channels=ch)
        if y is not None:
            res["losses"] = dict(X=pinball(q, y), base=pinball(q_next, y))
        return res


class SelfEval(nn.Module):
    NCH = NCH

    def __init__(self, base, ctx=128, hidden=64, fast=0.1, slow=0.02):
        super().__init__()
        self.base = base
        self.ctx = ctx
        self.fast, self.slow = fast, slow
        self.corr = make_corrector(hidden)

    # -- per-position forecasts of the base -------------------------------------------------------------------------------
    def _positions(self, x):
        """Base quantiles for x_t, t = ctx .. T-1, from x_{<t} (B, P, 21), and for the value after the window (B, 21)."""
        B, T = x.shape
        base = self.base
        if isinstance(base, Palindrome):
            assert base.order == "ABC", "per-position decoding is written for the A-B-C order"
            hA = base.A(x)
            zB, mu_seq, sig_seq, mu_n, sig_n = base.B.scan(hA)
            cC = torch.clamp(base.C(zB), -base.CLIP, base.CLIP)
            shift = hA - x                                                       # w0 = 1: hA_t = x_t + shift_t
            win = cC.unfold(1, self.ctx, 1)                                      # (B, T-ctx+1, ctx): window ending at t-1 -> forecast of t
            qC = base.f(win.reshape(-1, self.ctx)).reshape(B, -1, 21)            # positions ctx .. T (the last is the next value)
            qB = base.C.g_inv(qC)
            mu_pos = torch.cat([mu_seq[:, self.ctx:], mu_n[:, None]], 1)
            sig_pos = torch.cat([sig_seq[:, self.ctx:], sig_n[:, None]], 1)
            qA = mu_pos[:, :, None] + sig_pos[:, :, None] * qB
            # the shift for the next value: the bank on x extended by 0 (linearity, w0 = 1)
            _, shift_n = base.A.next_affine(x)
            sh_pos = torch.cat([shift[:, self.ctx:], shift_n[:, None]], 1)
            qX = qA - sh_pos[:, :, None]
        else:                                                                    # Control: RMS-scaled centre per position
            win = x.unfold(1, self.ctx, 1)
            s = torch.sqrt((win ** 2).mean(dim=2, keepdim=True)) + 1e-12
            q = base.f((win / s).reshape(-1, self.ctx)).reshape(B, -1, 21)
            qX = q * s
        return qX[:, :-1], qX[:, -1]

    def channels(self, q_in, x_in):
        return running_channels(q_in, x_in, self.fast, self.slow)

    def forward(self, x, y=None):
        q_in, q_next = self._positions(x)
        x_in = x[:, self.ctx:]
        ch = self.channels(q_in.detach(), x_in)                                                     # scores of past forecasts
        s = torch.sqrt((x[:, -self.ctx:] ** 2).mean(dim=1)) + 1e-12
        q = correct(self.corr, q_next, ch, s)
        res = dict(qX=q, q_base=q_next, q_in=q_in, channels=ch)
        if y is not None:
            res["losses"] = dict(X=pinball(q, y), base=pinball(q_next, y),
                                 inwin=pinball(q_in.reshape(-1, 21), x_in.reshape(-1)))
        return res
