"""Phase 7: walk-forward model comparison against trivial baselines. Usage: python -m astra_lab.ml.study MARKET tab|seq"""
from __future__ import annotations
import sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
from astra_lab.config import DATA, SEED
from astra_lab.data import store
from astra_lab.experiments import ledger
from astra_lab.ml.dataset import H, make
from astra_lab.stats.metrics import block_bootstrap_mean

warnings.filterwarnings("ignore"); FOLDS = (2022, 2023, 2024, 2025); W = 24


class Bayes:
    def fit(s, X, y): s.m = BayesianRidge().fit(X, y * 2.0 - 1); return s
    def predict_proba(s, X): m, sd = s.m.predict(X, return_std=True); p = norm.cdf(m / sd); return np.c_[1 - p, p]


class TopK:
    """Feature selection inside the training fold only."""
    def fit(s, X, y): s.k = np.argsort(mutual_info_classif(X[::5], y[::5], random_state=0))[-8:]; s.m = LogisticRegression(C=0.1).fit(X[:, s.k], y); return s
    def predict_proba(s, X): return s.m.predict_proba(X[:, s.k])


def tabular():
    from catboost import CatBoostClassifier; from lightgbm import LGBMClassifier; from xgboost import XGBClassifier
    return {"logistic": LogisticRegression(C=0.1, max_iter=500), "logistic_top8": TopK(), "bayesian_ridge": Bayes(), "random_forest": RandomForestClassifier(100, max_depth=6, min_samples_leaf=200, max_samples=0.3, n_jobs=2, random_state=0),
            "xgboost": XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, subsample=0.7, colsample_bytree=0.7, min_child_weight=100, n_jobs=2, random_state=0), "lightgbm": LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, min_child_samples=200, n_jobs=2, verbose=-1, random_state=0),
            "catboost": CatBoostClassifier(iterations=150, depth=4, learning_rate=0.04, thread_count=2, verbose=0, random_seed=0, allow_writing_files=False)}


def seq_fit_predict(kind, X, y, tr, te):
    import torch; from torch import nn
    torch.manual_seed(SEED); torch.set_num_threads(2); win = np.lib.stride_tricks.sliding_window_view(X.astype(np.float32), W, 0).transpose(0, 2, 1)
    class Net(nn.Module):
        def __init__(s, f, d=24):
            super().__init__(); s.k = kind; s.i = nn.Linear(f, d); s.pos = nn.Parameter(torch.zeros(1, W, d))
            s.r = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 48, 0.2, batch_first=True), 1) if kind == "transformer" else getattr(nn, kind.upper())(d, d, batch_first=True); s.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1))
        def forward(s, x): z = s.i(x) + (s.pos if s.k == "transformer" else 0); z = s.r(z); z = z[0] if isinstance(z, tuple) else z; return s.o(z[:, -1])[:, 0]
    net = Net(X.shape[1]); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); tr = tr[tr >= W - 1]; g = np.random.default_rng(SEED); Y = torch.tensor(y, dtype=torch.float32)
    for _ in range(3):
        net.train()
        for b in np.array_split(g.permutation(tr), max(1, len(tr) // 256)): opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(torch.from_numpy(win[b - W + 1].copy())), Y[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad(): return np.concatenate([torch.sigmoid(net(torch.from_numpy(win[b - W + 1].copy()))).numpy() for b in np.array_split(te, max(1, len(te) // 2048))])


def ece(p, y, k=10):
    b = pd.qcut(p, k, duplicates="drop"); g = pd.DataFrame({"p": p, "y": y}).groupby(b, observed=True); return float((g.size() / len(p) * (g.p.mean() - g.y.mean()).abs()).sum())


def score(p, y, fwd, base, cost) -> dict:
    """Trade the 20% most confident non-overlapping 8h windows, after costs."""
    n = len(p); rng = np.random.default_rng(0); d = [];  L = 168
    for _ in range(200): ix = (rng.integers(0, n - L, n // L)[:, None] + np.arange(L)).ravel(); d.append(roc_auc_score(y[ix], p[ix]))
    k = np.arange(0, n, H); conf = np.abs(p[k] - np.median(p)); t = k[conf >= np.quantile(conf, 0.8)] if np.ptp(p) > 0 else k[:0]; g = np.sign(p[t] - np.median(p)) * fwd[t]; net = g - 2 * cost; b = block_bootstrap_mean(net, 1000) if len(net) else np.array([np.nan])
    return {"n": n, "auc": float(roc_auc_score(y, p)), "auc_ci": [float(v) for v in np.percentile(d, [2.5, 97.5])], "brier_skill_vs_base_rate": float(1 - brier_score_loss(y, p) / brier_score_loss(y, base)), "logloss_minus_base": float(log_loss(y, p) - log_loss(y, base)), "ece": ece(p, y) if np.ptp(p) > 0 else 0.0,
            "trades": len(t), "gross_bps": float(g.mean() * 1e4) if len(t) else 0.0, "net_bps": float(net.mean() * 1e4) if len(t) else 0.0, "net_bps_ci": [float(v) * 1e4 for v in np.nanpercentile(b, [2.5, 97.5])] if len(t) else None}


def main(mk, grp):
    X, y, fwd = make(store.load(mk, "val"), store.funding(mk)); Xv, yv, fv, yr = X.values, y.values, fwd.values, X.index.year.values; names = list(tabular()) if grp == "tab" else ["gru", "lstm", "transformer"]
    P = {n: np.full(len(y), np.nan) for n in names}; C = {n: np.full(len(y), np.nan) for n in names}; base = np.full(len(y), np.nan); an = np.zeros(len(y), bool)
    for f in FOLDS:
        te = np.nonzero(yr == f)[0]; end = te[0] - H - 1; cut = int(end * 0.85); fit, cal = np.arange(cut - H), np.arange(cut, end); sc = StandardScaler().fit(Xv[fit]); Z = np.clip(sc.transform(Xv), -6, 6); base[te] = yv[:end].mean()
        if grp == "tab": an[te] = IsolationForest(n_estimators=100, contamination=0.05, max_samples=2000, random_state=0).fit(Z[fit]).predict(Z[te]) == -1
        for n in names:
            q = (lambda ix, m=tabular()[n].fit(Z[fit], yv[fit]): m.predict_proba(Z[ix])[:, 1]) if grp == "tab" else None
            pc, pt = (q(cal), q(te)) if q else np.split(seq_fit_predict(n, Z, yv, fit, np.r_[cal, te]), [len(cal)])
            lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))[:, None]; P[n][te] = pt; C[n][te] = LogisticRegression().fit(lg(pc), yv[cal]).predict_proba(lg(pt))[:, 1]   # Platt calibration on a later, held-back slice
    if grp == "tab":
        P["ensemble_mean"] = C["ensemble_mean"] = np.mean([C[n] for n in names], 0); P["baseline_base_rate"] = C["baseline_base_rate"] = base; mom = 0.5 + 0.01 * np.sign(X.ret_24.values); P["baseline_momentum_24h"] = C["baseline_momentum_24h"] = mom; P["baseline_reversal_24h"] = C["baseline_reversal_24h"] = 1 - mom
    out = {}
    for n in C:
        for st, m in (("dev", (yr >= 2022) & (yr <= 2024)), ("val", yr == 2025)): r = score(C[n][m], yv[m], fv[m], base[m], store.cost(mk)); r["ece_uncalibrated"] = ece(P[n][m], yv[m]) if np.ptp(P[n][m]) > 0 else 0.0; out.setdefault(n, {})[st] = r; ledger.record("ml", st, {"market": mk, "model": n, "horizon_h": H}, r)
    if grp == "tab": m = yr >= 2022; out["_anomaly_isolation_forest"] = {"flagged_pct": 100 * float(an[m].mean()), "abs_move_flagged_bps": float(np.abs(fv[m & an]).mean() * 1e4), "abs_move_normal_bps": float(np.abs(fv[m & ~an]).mean() * 1e4), "mean_move_flagged_bps": float(fv[m & an].mean() * 1e4)}
    ledger.save(f"ml_{mk}_{grp}", out); print(mk, grp); print(pd.DataFrame({k: {f"{s}_{q}": v[s][q] for s in ("dev", "val") for q in ("auc", "logloss_minus_base", "ece", "gross_bps", "net_bps")} for k, v in out.items() if k[0] != "_"}).T.round(4).to_string()); print(out.get("_anomaly_isolation_forest"))


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
