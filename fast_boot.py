"""fast_boot.py — drop-in fast replacement for export_timepoint_predictions._paired_boot_chunk.

Same RNG draw (RandomState(seed).randint(0, C, C)), same statistics, same output dict.
Idea: a cluster bootstrap resample == integer frequency weights per cluster
(w_c = how many times cluster c was drawn). Every metric is computed as a
WEIGHTED metric on the ORIGINAL rows, so
  * no 8.9M-row index array / fancy-index copy per resample,
  * scores are sorted ONCE (not 2 x k x 2 times per resample),
  * Brier / ECE are aggregated to cluster (x bin) level once,
  * slope/intercept use a 2-parameter Newton (IRLS) instead of sklearn lbfgs,
    CITL Newton is warm-started at the full-sample root.
AUROC/AUPRC/Brier/ECE are mathematically identical to the duplicated-row
computation (integer weights); CITL converges to the same root (tol 1e-10);
slope/intercept is the exact MLE (sklearn lbfgs stops at its own tol, so
differences of ~1e-5 or less are expected there).

Usage in compare():
    import fast_boot as FB
    prep = FB.prepare(y, Pa, Pb, stay_indices, edges_a, edges_b, with_calib)
    results = Parallel(...)(delayed(FB.paired_boot_chunk)(c, prep) for c in chunks)
"""
import numpy as np


def _logit(p):
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _row_cluster(stay_indices, n):
    lens = np.fromiter((len(g) for g in stay_indices), dtype=np.int64, count=len(stay_indices))
    cl = np.empty(n, dtype=np.int32)
    cl[np.concatenate(list(stay_indices))] = np.repeat(np.arange(len(stay_indices), dtype=np.int32), lens)
    return cl


def _citl_w(off, y, w, a0=0.0, tol=1e-10, max_iter=50):
    a = float(a0)
    for _ in range(max_iter):
        s = 1.0 / (1.0 + np.exp(-(off + a)))
        g = float(np.dot(w, s - y))
        h = float(np.dot(w, s * (1.0 - s)))
        if not (h > 0.0):
            return float("nan"), a0
        step = g / h
        a -= step
        if abs(step) < tol:
            return float(a), a
    return float("nan"), a0


def _slope_w(off, y, w, init=(0.0, 1.0), tol=1e-10, max_iter=50):
    """Weighted logistic MLE of y ~ a + b*off via Newton. Returns (b, a)."""
    a, b = float(init[0]), float(init[1])
    for _ in range(max_iter):
        s = 1.0 / (1.0 + np.exp(-(a + b * off)))
        r = w * (s - y)
        v = w * (s * (1.0 - s))
        g0, g1 = r.sum(), np.dot(r, off)
        h00, h01, h11 = v.sum(), np.dot(v, off), np.dot(v * off, off)
        det = h00 * h11 - h01 * h01
        if not (det > 0.0) or not np.isfinite(det):
            return float("nan"), float("nan")
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a -= da; b -= db
        if max(abs(da), abs(db)) < tol:
            return float(b), float(a)
    return float("nan"), float("nan")


def _prep_col(y, p, cl, n_clusters, edges, with_calib):
    n = len(p)
    c = {}
    order = np.argsort(-p, kind="stable")                    # descending score
    ps = p[order]
    c["ys"] = y[order].astype(np.int8)
    c["cls"] = cl[order]
    c["last"] = np.r_[np.flatnonzero(ps[1:] != ps[:-1]), n - 1].astype(np.int64)  # end of each tie group
    # Brier: per-cluster sum of squared errors
    c["sse_c"] = np.bincount(cl, weights=(p - y) ** 2, minlength=n_clusters)
    # ECE: aggregate rows to (cluster, bin) cells once
    if edges is not None:
        nb = len(edges) - 1
        b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
        key = cl.astype(np.int64) * nb + b
        uk, inv = np.unique(key, return_inverse=True)
        c["e_cl"] = (uk // nb).astype(np.int32)
        c["e_bin"] = (uk % nb).astype(np.int32)
        c["e_cnt"] = np.bincount(inv, minlength=len(uk)).astype(float)
        c["e_psum"] = np.bincount(inv, weights=p, minlength=len(uk))
        c["e_ysum"] = np.bincount(inv, weights=y, minlength=len(uk))
        c["e_nb"] = nb
    c["off"] = _logit(p)
    # full-sample roots as warm starts (do not change the converged value)
    w1 = np.ones(n)
    c["citl0"] = _citl_w(c["off"], y, w1)[1]
    if with_calib:
        b, a = _slope_w(c["off"], y, w1)
        c["slope0"] = (a, b) if np.isfinite(a) else (0.0, 1.0)
    return c


def prepare(y, Pa, Pb, stay_indices, edges_a=None, edges_b=None, with_calib=True):
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    C = len(stay_indices)
    cl = _row_cluster(stay_indices, n)
    prep = dict(y=y, cl=cl, C=C, with_calib=bool(with_calib),
                n_c=np.bincount(cl, minlength=C).astype(float),
                pos_c=np.bincount(cl, weights=y, minlength=C))
    prep["A"] = [_prep_col(y, Pa[:, j], cl, C, None if edges_a is None else edges_a[j], with_calib)
                 for j in range(Pa.shape[1])]
    prep["B"] = [_prep_col(y, Pb[:, j], cl, C, None if edges_b is None else edges_b[j], with_calib)
                 for j in range(Pb.shape[1])]
    return prep


def _col_metrics(c, cnt, w_row, y, N, with_calib):
    ws = cnt[c["cls"]]                                     # int64 weights in sorted order
    ctp = np.cumsum(ws * c["ys"])[c["last"]]
    cw = np.cumsum(ws)[c["last"]]
    tp = ctp.astype(float); fp = (cw - ctp).astype(float)
    P, Q = tp[-1], fp[-1]
    tp0 = np.r_[0.0, tp[:-1]]; fp0 = np.r_[0.0, fp[:-1]]
    auroc = float(np.sum((fp - fp0) * (tp + tp0)) / (2.0 * P * Q))
    tot = tp + fp
    prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    auprc = float(np.sum((tp - tp0) * prec) / P)
    brier = float(np.dot(cnt, c["sse_c"]) / N)
    ece = float("nan")
    if "e_cl" in c:
        we = cnt[c["e_cl"]].astype(float)
        nb = c["e_nb"]
        bc = np.bincount(c["e_bin"], weights=we * c["e_cnt"], minlength=nb)
        bp = np.bincount(c["e_bin"], weights=we * c["e_psum"], minlength=nb)
        by = np.bincount(c["e_bin"], weights=we * c["e_ysum"], minlength=nb)
        m = bc > 0
        if m.any():
            ece = float(np.sum(bc[m] / bc[m].sum() * np.abs(bp[m] / bc[m] - by[m] / bc[m])))
    citl = _citl_w(c["off"], y, w_row, a0=c["citl0"])[0]
    if with_calib:
        s, i = _slope_w(c["off"], y, w_row, init=c["slope0"])
    else:
        s, i = float("nan"), float("nan")
    return auroc, auprc, brier, ece, s, i, citl


def paired_boot_chunk(seeds, prep):
    """Same output dict as _paired_boot_chunk."""
    y, cl, C, wc = prep["y"], prep["cl"], prep["C"], prep["with_calib"]
    keys = ("d_roc", "d_pr", "d_bri", "d_ece", "ea", "eb", "sa", "sb", "ia", "ib", "ca", "cb")
    out = {k: [] for k in keys}
    for s in seeds:
        rng = np.random.RandomState(int(s))
        sampled = rng.randint(0, C, size=C)
        cnt = np.bincount(sampled, minlength=C).astype(np.int64)
        N = float(np.dot(cnt, prep["n_c"]))
        npos = float(np.dot(cnt, prep["pos_c"]))
        if npos == 0.0 or npos == N:                       # single class -> skipped, as before
            continue
        w_row = cnt[cl].astype(np.float64)
        ma = np.array([_col_metrics(c, cnt, w_row, y, N, wc) for c in prep["A"]])
        mb = np.array([_col_metrics(c, cnt, w_row, y, N, wc) for c in prep["B"]])
        a, b = ma.mean(axis=0), mb.mean(axis=0)            # seed means (nan propagates like np.mean)
        out["d_roc"].append(a[0] - b[0]); out["d_pr"].append(a[1] - b[1])
        out["d_bri"].append(a[2] - b[2]); out["d_ece"].append(a[3] - b[3])
        out["ea"].append(a[3]); out["eb"].append(b[3])
        out["sa"].append(a[4]); out["sb"].append(b[4])
        out["ia"].append(a[5]); out["ib"].append(b[5])
        out["ca"].append(a[6]); out["cb"].append(b[6])
    return {k: [float(v) for v in out[k]] for k in keys}


# ---------------------------------------------------------------------------
# per_model_metrics path: fast replacement for export_timepoint_predictions._metrics_boot_chunk
# (one model, k seed columns; per resample: seed-mean AUPRC, AUROC, Brier, CITL; no ECE / slope).
# Same RNG draw and same skip rule (single-class resample skipped); returns the same 4 lists.
# ---------------------------------------------------------------------------
def prepare_single(y, P, stay_indices):
    """prep for metrics_boot_chunk: y (n,), P (n, k), stay_indices = per-cluster row index arrays."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    C = len(stay_indices)
    cl = _row_cluster(stay_indices, n)
    prep = dict(y=y, cl=cl, C=C,
                n_c=np.bincount(cl, minlength=C).astype(float),
                pos_c=np.bincount(cl, weights=y, minlength=C))
    prep["P"] = [_prep_col(y, np.asarray(P[:, j], dtype=np.float64), cl, C, None, False) for j in range(P.shape[1])]
    return prep


def metrics_boot_chunk(seeds, prep):
    """Same return as _metrics_boot_chunk: (pr, roc, brier, citl) lists of per-resample seed means."""
    y, cl, C = prep["y"], prep["cl"], prep["C"]
    pr, roc, brier, citl = [], [], [], []
    for s in seeds:
        rng = np.random.RandomState(int(s))
        sampled = rng.randint(0, C, size=C)
        cnt = np.bincount(sampled, minlength=C).astype(np.int64)
        N = float(np.dot(cnt, prep["n_c"]))
        npos = float(np.dot(cnt, prep["pos_c"]))
        if npos == 0.0 or npos == N:                       # y_b.sum()==0 or ==len(y_b) -> skipped, as before
            continue
        w_row = cnt[cl].astype(np.float64)
        m = np.array([_col_metrics(c, cnt, w_row, y, N, False) for c in prep["P"]])
        mm = m.mean(axis=0)                                # columns: auroc, auprc, brier, ece, slope, int, citl
        pr.append(float(mm[1])); roc.append(float(mm[0])); brier.append(float(mm[2])); citl.append(float(mm[6]))
    return pr, roc, brier, citl
