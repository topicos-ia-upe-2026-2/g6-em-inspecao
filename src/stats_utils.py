"""Métricas, limiar por recall, IC95% por bootstrap de embalagens e erros por estrato.
Sem dependência de PyTorch (pode ser testado isoladamente)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def metrics_at(y, p, thr):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else float("nan")
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "n": len(y), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "acuracia": div(tp + tn, len(y)),
        "precisao": prec,
        "recall": rec,
        "especificidade": div(tn, tn + fp),
        "f1": div(2 * prec * rec, prec + rec) if prec == prec and rec == rec else float("nan"),
    }


def auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def threshold_for_recall(y, p, min_recall=0.95):
    """Maior limiar (menos falsos positivos) cujo recall de RECUSADA seja >= min_recall.
    Retorna (limiar, recall, especificidade) nesse ponto."""
    y = np.asarray(y).astype(int)
    fpr, tpr, thr = roc_curve(y, p)
    idx = np.where(tpr >= min_recall)[0]
    if len(idx) == 0:
        raise ValueError("Nenhum limiar atinge o recall pedido.")
    i = idx[0]
    return float(thr[i]), float(tpr[i]), float(1 - fpr[i])


def bootstrap_ci(df, fn, group_col="id_embalagem", n=2000, seed=42, alpha=0.05):
    """IC por bootstrap reamostrando EMBALAGENS (grupos), não imagens.
    `fn` recebe o DataFrame reamostrado e devolve um número. Retorna (inf, sup, n_validas)."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].to_numpy()
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        sample = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in sample])
        v = fn(df.iloc[idx])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), len(vals)


def errors_by_stratum(df, col, thr):
    """Recall de RECUSADA, especificidade e nº de erros por valor de `col`."""
    rows = []
    for val, g in df.groupby(col, dropna=False):
        m = metrics_at(g["y"], g["prob"], thr)
        rows.append({col: val, "imagens": m["n"], "embalagens": g["id_embalagem"].nunique(),
                     "fn": m["fn"], "fp": m["fp"], "recall": m["recall"],
                     "especificidade": m["especificidade"]})
    return pd.DataFrame(rows)
