"""The palindrome: A - B - C - [centre] - C^-1 - B^-1 - A^-1, with the target transformed on the way in.

Forward stages, each a vectorised twin of a skaters transform (same arithmetic as skaters.transform, checked by the tests):

    A  FilterBank   a series of gated "apply this, maybe" stages over commuting causal linear filters (EMA residuals,
                    the difference, fractional differences): h <- (1 - g_i) h + g_i T_i(h). Because they commute, the bank is
                    one combined filter; every basis filter has leading coefficient 1, so the bank's next value is
                    y_next + shift with the shift known at the origin.
    B  ScaleStage   running standardisation emitted against the prior mean and variance (learnable rate).
    C  CoordStage   Yeo-Johnson coordinate change, pointwise and monotone (learnable lambda).

The centre maps the innermost sequence to 21 monotone quantiles. The way back out uses the SAME parameters: the inverse of C
is g^-1 on each quantile, of B is mu + sigma * q, of A is q - shift. Each is exact at one step and commutes with quantiles, so
nothing on the way out is learned; it exists so that each depth has a predictive in its own coordinate, scored against that
depth's transformed target (deep supervision). The outermost predictive is the forecast of the next change, the thing scored.

Needs torch (optional dependency).
"""
from __future__ import annotations

import math

import torch
from torch import nn

LEVELS21 = torch.tensor([0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                         0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99], dtype=torch.float64)


# ----------------------------------------------------------------------------- linear filters (batch, time), causal
def ema_residual(x: torch.Tensor, alpha) -> torch.Tensor:
    """skaters ema_transform forward: residual_t = x_t - level_{t-1}, level_t = level_{t-1} + alpha residual_t; residual_0 = 0."""
    out = torch.zeros_like(x)
    level = x[:, 0]
    for t in range(1, x.shape[1]):
        r = x[:, t] - level
        out[:, t] = r
        level = level + alpha * r
    return out


def difference(x: torch.Tensor) -> torch.Tensor:
    """skaters difference forward: x_t - x_{t-1}, 0 at the first index."""
    out = torch.zeros_like(x)
    out[:, 1:] = x[:, 1:] - x[:, :-1]
    return out


def frac_weights(d: float, window: int) -> torch.Tensor:
    """Weights of (1-B)^d: w_0 = 1, w_j = w_{j-1} (j - 1 - d) / j (skaters _frac_diff_weights)."""
    w = [1.0]
    for j in range(1, window):
        w.append(w[-1] * (j - 1 - d) / j)
    return torch.tensor(w, dtype=torch.float64)


def frac_difference(x: torch.Tensor, d: float, window: int = 30) -> torch.Tensor:
    """skaters fractional_difference forward: y_t = sum_{j < window} w_j x_{t-j}, a truncated sum over the history it has."""
    w = frac_weights(d, window).to(x.dtype)
    out = torch.zeros_like(x)
    T = x.shape[1]
    for j in range(min(window, T)):
        out[:, j:] = out[:, j:] + w[j] * x[:, :T - j]
    return out


class FilterBank(nn.Module):
    """Gated series of commuting linear filters. ``basis`` names: ema<alpha>, diff, frac<d>."""

    def __init__(self, basis=("ema0.01", "ema0.05", "ema0.1", "ema0.3", "diff", "frac0.2", "frac0.4"), init_logit=-4.0):
        super().__init__()
        self.basis = list(basis)
        self.logits = nn.Parameter(torch.full((len(self.basis),), float(init_logit), dtype=torch.float64))

    def gates(self):
        return torch.sigmoid(self.logits)

    def _apply(self, name, h):
        if name.startswith("ema"):
            return ema_residual(h, float(name[3:]))
        if name == "diff":
            return difference(h)
        if name.startswith("frac"):
            return frac_difference(h, float(name[4:]))
        raise ValueError(name)

    def forward(self, x):
        h = x
        for g, name in zip(self.gates(), self.basis):
            h = (1.0 - g) * h + g * self._apply(name, h)
        return h

    def next_affine(self, x):
        """(w0, shift): the bank's value at the index after the last of ``x`` is w0 * y_next + shift. By linearity, run the bank on
        x extended by 0 and by 1. w0 is 1 for every basis filter here, so the inverse is q - shift."""
        B = x.shape[0]
        ext0 = torch.cat([x, torch.zeros(B, 1, dtype=x.dtype)], dim=1)
        ext1 = torch.cat([x, torch.ones(B, 1, dtype=x.dtype)], dim=1)
        out = self.forward(torch.cat([ext0, ext1], dim=0))[:, -1]
        shift, one = out[:B], out[B:]
        return one - shift, shift


# ----------------------------------------------------------------------------- scale stage
class ScaleStage(nn.Module):
    """skaters standardize forward, vectorised: z_t = (x_t - mu_{t-1}) / sigma_{t-1} with the prior statistics, then
    mu <- mu + alpha diff, var <- (1 - alpha) var + alpha diff^2. Cold start: sigma = |diff| (or eps) while var <= eps^2.
    Returns z and the (mu, sigma) that apply to the NEXT value, i.e. after consuming the whole sequence."""

    def __init__(self, alpha=0.05, eps=1e-8, floor_rel=0.0):
        """``floor_rel`` > 0 floors sigma at that fraction of the input's causal running RMS, so a still stretch cannot
        collapse the scale to eps and turn the next move into thousands of sigma (0 reproduces skaters' arithmetic exactly)."""
        super().__init__()
        self.logit = nn.Parameter(torch.tensor(math.log(alpha / (1 - alpha)), dtype=torch.float64))
        self.eps = eps
        self.floor_rel = floor_rel

    @property
    def alpha(self):
        return torch.sigmoid(self.logit)

    def _sigma(self, var, diff):
        cold = torch.where(diff.abs() > self.eps, diff.abs(), torch.full_like(diff, self.eps))
        # + 1e-30 inside the root: sqrt(0) has a 0/0 backward even on the branch `where` does not select
        return torch.where(var > self.eps * self.eps, torch.sqrt(torch.clamp(var, min=0.0) + 1e-30), cold)

    def scan(self, x):
        """z and, per position t, the prior (mu, sigma) that z_t was emitted against (so x_t = mu_t + sigma_t z_t exactly), plus
        the (mu, sigma) for the value after the sequence. Position 0 has no prior: mu_0 = x_0, sigma_0 = 1 by convention."""
        a = self.alpha
        B, T = x.shape
        z = torch.zeros_like(x)
        mu_seq = torch.zeros_like(x); sig_seq = torch.ones_like(x)
        mu = x[:, 0]
        mu_seq[:, 0] = mu
        var = torch.zeros_like(mu)
        if self.floor_rel > 0:                       # causal running RMS of the input up to index t-1; a floor, so no gradient
            rms = torch.sqrt(torch.cumsum(x * x, dim=1) / torch.arange(1, T + 1, dtype=x.dtype) + 1e-30).detach()
        for t in range(1, T):
            diff = x[:, t] - mu
            sig = self._sigma(var, diff)
            if self.floor_rel > 0:
                sig = torch.maximum(sig, self.floor_rel * rms[:, t - 1])
            z[:, t] = diff / sig
            mu_seq[:, t] = mu; sig_seq[:, t] = sig
            mu = mu + a * diff
            var = (1 - a) * var + a * diff * diff
        # statistics for the next value: skaters' inverse uses sqrt(var) (1e-8 when var is tiny)
        sigma_next = torch.where(var > 1e-16, torch.sqrt(torch.clamp(var, min=0.0) + 1e-30), torch.full_like(var, 1e-8))
        if self.floor_rel > 0:
            sigma_next = torch.maximum(sigma_next, self.floor_rel * rms[:, -1])
        return z, mu_seq, sig_seq, mu, sigma_next

    def forward(self, x):
        z, _, _, mu, sigma_next = self.scan(x)
        return z, mu, sigma_next


# ----------------------------------------------------------------------------- coordinate stage
class CoordStage(nn.Module):
    """skaters yeo_johnson, pointwise, with a learnable lambda kept away from the log limits (0 and 2) so both branches
    stay differentiable in lambda. lambda = 1 is the identity (the initial value)."""

    def __init__(self, lmbda=1.0, margin=0.02):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(float(lmbda), dtype=torch.float64))
        self.margin = margin

    @property
    def lmbda(self):
        return torch.clamp(self.raw, self.margin, 2.0 - self.margin)

    def g(self, y):
        L = self.lmbda
        pos = ((torch.clamp(y, min=0.0) + 1.0) ** L - 1.0) / L
        neg = -(((torch.clamp(-y, min=0.0) + 1.0) ** (2.0 - L) - 1.0) / (2.0 - L))
        return torch.where(y >= 0, pos, neg)

    def g_inv(self, yp):
        L = self.lmbda
        pos = torch.clamp(L * torch.clamp(yp, min=0.0) + 1.0, min=1e-12) ** (1.0 / L) - 1.0
        neg = 1.0 - torch.clamp(-(2.0 - L) * torch.clamp(yp, max=0.0) + 1.0, min=1e-12) ** (1.0 / (2.0 - L))
        return torch.where(yp >= 0, pos, neg)

    def forward(self, x):
        return self.g(x)


# ----------------------------------------------------------------------------- centre and the palindrome
class Centre(nn.Module):
    """A small MLP over the last ``ctx`` values of the innermost sequence -> 21 monotone quantiles (median + cumulative softplus)."""

    def __init__(self, ctx=128, hidden=256):
        super().__init__()
        self.ctx = ctx
        self.net = nn.Sequential(nn.Linear(ctx, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 21))
        self.net = self.net.double()
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, seq):
        raw = self.net(seq[:, -self.ctx:])
        med = raw[:, 10:11]
        up = torch.cumsum(nn.functional.softplus(raw[:, 11:]) + 1e-3, dim=1)
        down = torch.cumsum(nn.functional.softplus(raw[:, :10].flip(1)) + 1e-3, dim=1).flip(1)
        return torch.cat([med - down, med, med + up], dim=1)


def pinball(q, y, levels=LEVELS21):
    e = y[:, None] - q
    return torch.maximum(levels * e, (levels - 1.0) * e).mean()


class Palindrome(nn.Module):
    CLIP = 20.0                                  # what the centre sees is clipped at +-20 sigma; the inverse path is untouched

    def __init__(self, ctx=128, hidden=256, basis=None, floor_rel=1e-3, gate_logit=-4.0, lmbda=1.0, alpha=0.05, order="ABC"):
        """``order`` is the forward order of the stages (the inverses run in reverse): "ABC" filters, scale, coordinate;
        "CBA" puts the coordinate change first, which is what a multiplicative series needs (log, then difference)."""
        super().__init__()
        assert sorted(order) == ["A", "B", "C"], order
        self.order = order
        self.A = FilterBank(init_logit=gate_logit) if basis is None else FilterBank(basis, init_logit=gate_logit)
        self.B = ScaleStage(alpha=alpha, floor_rel=floor_rel)
        self.C = CoordStage(lmbda)
        self.f = Centre(ctx, hidden)

    def encode(self, x, y=None):
        """Forward coordinates of the sequence, stage by stage in ``order``, and, if y (the next value) is given, the target in
        the coordinate after every stage. Keys: seq_<S> (sequence after stage S), t<S> (target after stage S), and the stage
        parameters needed to invert (shift/w0 for A, mu/sigma for B)."""
        out = {}
        seq, t = x, y
        for S in self.order:
            if S == "A":
                w0, shift = self.A.next_affine(seq)
                seq = self.A(seq)
                out.update(w0=w0, shift=shift)
                t = None if t is None else w0 * t + shift
            elif S == "B":
                seq, mu, sigma = self.B(seq)
                out.update(mu=mu, sigma=sigma)
                t = None if t is None else (t - mu) / sigma
            else:
                seq = self.C(seq)
                t = None if t is None else self.C.g(t)
            out["seq_" + S] = seq
            if t is not None:
                out["t" + S] = t
        out.update(hA=out.get("seq_A"), zB=out.get("seq_B"), cC=out.get("seq_C"), inner=seq)
        return out

    def decode(self, q_inner, enc):
        """Quantiles in every coordinate on the way back out: q<S> after stage S, qX in the input coordinate."""
        q = q_inner
        out = {}
        for S in reversed(self.order):
            out["q" + S] = q
            if S == "A":
                q = (q - enc["shift"][:, None]) / enc["w0"][:, None]
            elif S == "B":
                q = enc["mu"][:, None] + enc["sigma"][:, None] * q
            else:
                q = self.C.g_inv(q)
        out["qX"] = q
        return out

    def forward(self, x, y=None):
        enc = self.encode(x, y)
        q_inner = self.f(torch.clamp(enc["inner"], -self.CLIP, self.CLIP))
        dec = self.decode(q_inner, enc)
        res = dict(**dec, **enc)
        if y is not None:
            res["losses"] = {S: pinball(dec["q" + S], enc["t" + S]) for S in self.order}
            res["losses"]["X"] = pinball(dec["qX"], y)
        return res


class Control(nn.Module):
    """The same centre on the raw changes scaled by the context's RMS (no stages): the equal-size comparison."""

    def __init__(self, ctx=128, hidden=256):
        super().__init__()
        self.f = Centre(ctx, hidden)

    def forward(self, x, y=None):
        s = torch.sqrt((x[:, -self.f.ctx:] ** 2).mean(dim=1, keepdim=True)) + 1e-12
        q = self.f(x / s) * s
        res = dict(qX=q)
        if y is not None:
            res["losses"] = dict(X=pinball(q, y))
        return res
