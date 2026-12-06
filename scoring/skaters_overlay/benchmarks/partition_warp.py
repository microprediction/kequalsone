"""Partition tree / forest as a conditional PIT warp (skaters#423): r(u | x) piecewise constant on a data-adaptive JOINT
partition of (feature space) x [0, 1), grown greedily on the conditional log-loss. numpy only; no upstream code (the reference
implementation carries no licence), written from the paper's description (arXiv:2602.04042).

Model. A tree over the features ends in cells; each cell c carries its own partition of [0, 1) into intervals I_j (boundaries on a
grid of G equal steps) with counts n_j; the conditional density is r(u | x in c) = p_j / |I_j| for u in I_j, where
p_j = (n_j + kappa |I_j|) / (N_c + kappa) shrinks a little toward uniform. The log-likelihood of the training rows is
sum_leaves n_j log(n_j / (N_c |I_j|)), and both split types have closed-form gains in the counts:

    u-split of (c, I = [a, b)) at t:   n1 log(n1 / (t - a)) + n2 log(n2 / (b - t)) - n log(n / (b - a))
    x-split of cell c at (f, tau):     sum_j [n_j1 log n_j1 + n_j2 log n_j2 - n_j log n_j] - N1 log N1 - N2 log N2 + N_c log N_c

(the x-split gain is the information the threshold carries about which u-interval the row falls in). Growth is best-first over
all leaves and cells, with a minimum leaf support and a maximum number of leaves; the forest averages the densities of trees fit
on bootstrap rows with feature subsampling. Shrinkage toward uniform, r_lambda = (1 - lambda) + lambda r, is applied at use.

The arm interface (warp_arm.WarpDist) wants, per row, weights over B equal bins of [0, 1): bin_weights() integrates the density
over the grid cells, exact because every interval boundary lies on the grid (B = G).
"""
from __future__ import annotations

import numpy as np


def _xlogx(n):
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    m = n > 0
    out[m] = n[m] * np.log(n[m])
    return out


class PartitionTree:
    def __init__(self, min_leaf=2000, max_leaves=256, n_thresh=16, grid=100, kappa=1.0, feature_frac=1.0, seed=0):
        self.min_leaf, self.max_leaves, self.n_thresh, self.G = int(min_leaf), int(max_leaves), int(n_thresh), int(grid)
        self.kappa, self.feature_frac, self.seed = float(kappa), float(feature_frac), int(seed)
        self.nodes = []          # node: dict(feat, thr, left, right) or dict(cell=k)
        self.cells = []          # cell: dict(bounds=np.array of grid indices incl. 0 and G, p=np.array probabilities)

    # ------------------------------------------------------------------ fitting
    def fit(self, X, u):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32); u = np.asarray(u, dtype=float)
        N, F = X.shape
        g = np.clip((u * self.G).astype(int), 0, self.G - 1)                    # grid cell of each row
        feats = np.arange(F) if self.feature_frac >= 1.0 else np.sort(rng.choice(F, max(1, int(round(self.feature_frac * F))), replace=False))
        # a cell: rows (index array), interval boundaries (grid indices), node id
        self.nodes = [dict(cell=0)]
        cells = [dict(rows=np.arange(N), b=np.array([0, self.G]), node=0)]
        n_leaves = 1
        cache = {}

        def best_u_split(ci):
            c = cells[ci]
            best = (0.0, None)
            cnt = np.bincount(g[c["rows"]], minlength=self.G).astype(float)
            csum = np.concatenate([[0.0], np.cumsum(cnt)])
            for j in range(len(c["b"]) - 1):
                a, b = c["b"][j], c["b"][j + 1]
                if b - a < 2:
                    continue
                n = csum[b] - csum[a]
                ts = np.arange(a + 1, b)
                n1 = csum[ts] - csum[a]; n2 = n - n1
                ok = (n1 >= self.min_leaf) & (n2 >= self.min_leaf)
                if not ok.any():
                    continue
                gain = (_xlogx(n1) - n1 * np.log((ts - a) / self.G) + _xlogx(n2) - n2 * np.log((b - ts) / self.G)
                        - (_xlogx(np.array([n]))[0] - n * np.log((b - a) / self.G)))
                gain[~ok] = -np.inf
                k = int(np.argmax(gain))
                if gain[k] > best[0]:
                    best = (float(gain[k]), ("u", j, int(ts[k])))
            return best

        def best_x_split(ci):
            c = cells[ci]
            rows = c["rows"]; Nc = len(rows)
            if Nc < 2 * self.min_leaf or len(c["b"]) < 3:                       # one interval: features carry nothing yet
                return (0.0, None)
            iv = np.searchsorted(c["b"], g[rows], side="right") - 1             # interval index of each row
            J = len(c["b"]) - 1
            nj = np.bincount(iv, minlength=J).astype(float)
            base = _xlogx(nj).sum() - Nc * np.log(Nc)
            best = (0.0, None)
            for f in feats:
                xf = X[rows, f]
                qs = np.unique(np.quantile(xf, np.linspace(0, 1, self.n_thresh + 2)[1:-1]))
                if len(qs) == 0:
                    continue
                bin_ = np.searchsorted(qs, xf, side="right")                      # 0..len(qs): rows with xf <= qs[k-1]
                M = np.zeros((len(qs) + 1, J))
                np.add.at(M, (bin_, iv), 1.0)
                left = np.cumsum(M, axis=0)[:-1]                                  # rows with xf <= qs[k], per interval
                right = nj[None, :] - left
                N1 = left.sum(1); N2 = Nc - N1
                gain = _xlogx(left).sum(1) + _xlogx(right).sum(1) - _xlogx(N1) - _xlogx(N2) - base
                gain[(N1 < self.min_leaf) | (N2 < self.min_leaf)] = -np.inf
                k = int(np.argmax(gain))
                if gain[k] > best[0]:
                    best = (float(gain[k]), ("x", int(f), float(qs[k])))
            return best

        def candidates(ci):
            if ci not in cache:
                gu, su = best_u_split(ci); gx, sx = best_x_split(ci)
                cache[ci] = (gu, su) if gu >= gx else (gx, sx)
            return cache[ci]

        while n_leaves < self.max_leaves:
            best_ci, best_gain, best_split = -1, 0.0, None
            for ci in range(len(cells)):
                if cells[ci] is None:
                    continue
                gain, split = candidates(ci)
                if split is not None and gain > best_gain:
                    best_ci, best_gain, best_split = ci, gain, split
            if best_split is None:
                break
            c = cells[best_ci]
            if best_split[0] == "u":
                _, j, t = best_split
                c["b"] = np.insert(c["b"], j + 1, t)
                cache.pop(best_ci, None)
                n_leaves += 1
            else:
                _, f, thr = best_split
                m = X[c["rows"], f] <= thr
                node = self.nodes[c["node"]]
                left_id, right_id = len(self.nodes), len(self.nodes) + 1
                self.nodes.append(dict(cell=len(cells))); self.nodes.append(dict(cell=len(cells) + 1))
                cells.append(dict(rows=c["rows"][m], b=c["b"].copy(), node=left_id))
                cells.append(dict(rows=c["rows"][~m], b=c["b"].copy(), node=right_id))
                node.clear(); node.update(feat=f, thr=thr, left=left_id, right=right_id)
                cells[best_ci] = None
                cache.pop(best_ci, None)
                n_leaves += len(c["b"]) - 2                                      # the intervals are duplicated into two cells
        # finalise: probabilities per cell, node -> compact cell index
        self.cells = []
        remap = {}
        for ci, c in enumerate(cells):
            if c is None:
                continue
            iv = np.searchsorted(c["b"], g[c["rows"]], side="right") - 1
            J = len(c["b"]) - 1
            nj = np.bincount(iv, minlength=J).astype(float)
            w = np.diff(c["b"]) / self.G
            p = (nj + self.kappa * w) / (len(c["rows"]) + self.kappa)
            remap[ci] = len(self.cells)
            self.cells.append(dict(b=c["b"].astype(int), p=p))
        for node in self.nodes:
            if "cell" in node:
                node["cell"] = remap[node["cell"]]
        self.n_leaves = sum(len(c["p"]) for c in self.cells)
        return self

    # ------------------------------------------------------------------ use
    def cell_of(self, X):
        X = np.asarray(X, dtype=np.float32)
        out = np.zeros(len(X), dtype=int)
        stack = [(0, np.arange(len(X)))]
        while stack:
            nid, idx = stack.pop()
            node = self.nodes[nid]
            if "cell" in node:
                out[idx] = node["cell"]
                continue
            m = X[idx, node["feat"]] <= node["thr"]
            stack.append((node["left"], idx[m])); stack.append((node["right"], idx[~m]))
        return out

    def bin_weights(self, X):
        """(n, G): probability of each grid bin for each row (sums to 1); the density on bin k is G * weight."""
        cells = self.cell_of(X)
        W = np.empty((len(X), self.G))
        for k in np.unique(cells):
            c = self.cells[k]
            dens = np.repeat(c["p"] / (np.diff(c["b"]) / self.G), np.diff(c["b"]))        # density per grid bin
            W[cells == k] = dens / self.G
        return W

    def log_r(self, X, u, lam=1.0):
        W = self.bin_weights(X)
        gidx = np.clip((np.asarray(u) * self.G).astype(int), 0, self.G - 1)
        r = self.G * W[np.arange(len(gidx)), gidx]
        return np.log((1.0 - lam) + lam * r)


def log_r_atom(model, X, u, ov, is_atom, lam=1.0):
    """log r at u, except on atom rows: the average of r over the atom's interval (ov: per-grid-bin overlap
    fractions summing to 1 per row), i.e. log(P*(atom) / P(atom)). Works for a tree or a forest."""
    W = model.bin_weights(X)
    gidx = np.clip((np.asarray(u, dtype=float) * model.G).astype(int), 0, model.G - 1)
    r_pt = model.G * W[np.arange(len(gidx)), gidx]
    r_at = model.G * (W * ov).sum(1)
    r = np.where(is_atom, r_at, r_pt)
    return np.log((1.0 - lam) + lam * r)


PartitionTree.log_r_atom = log_r_atom


class PartitionForest:
    def __init__(self, n_trees=8, feature_frac=0.6, bootstrap=0.7, **tree_kw):
        self.n_trees, self.feature_frac, self.bootstrap, self.tree_kw = int(n_trees), float(feature_frac), float(bootstrap), tree_kw
        self.trees = []

    def fit(self, X, u):
        rng = np.random.default_rng(self.tree_kw.get("seed", 0))
        N = len(u)
        self.trees = []
        for t in range(self.n_trees):
            idx = rng.choice(N, int(self.bootstrap * N), replace=False)
            kw = dict(self.tree_kw, seed=int(rng.integers(1 << 30)), feature_frac=self.feature_frac)
            self.trees.append(PartitionTree(**kw).fit(X[idx], u[idx]))
        self.G = self.trees[0].G
        self.n_leaves = sum(t.n_leaves for t in self.trees)
        return self

    def bin_weights(self, X):
        return np.mean([t.bin_weights(X) for t in self.trees], axis=0)

    def log_r(self, X, u, lam=1.0):
        W = self.bin_weights(X)
        gidx = np.clip((np.asarray(u) * self.G).astype(int), 0, self.G - 1)
        r = self.G * W[np.arange(len(gidx)), gidx]
        return np.log((1.0 - lam) + lam * r)


PartitionForest.log_r_atom = log_r_atom
