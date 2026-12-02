"""Testes rápidos (sem PyTorch). Rodar: python tests/test_utils.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np, pandas as pd
from PIL import Image
from preprocess import letterbox
from stats_utils import (auc, bootstrap_ci, errors_by_stratum, metrics_at,
                         threshold_for_recall)

im = Image.new("RGB", (400, 100), (255, 0, 0))
lb = letterbox(im, 320)
assert lb.size == (320, 320)
assert lb.getpixel((160, 160)) == (255, 0, 0) and lb.getpixel((160, 5)) == (114, 114, 114)
assert letterbox(Image.new("RGB", (50, 80)), 224).size == (224, 224)

rng = np.random.default_rng(0)
y = np.r_[np.ones(100), np.zeros(100)].astype(int)
p = np.r_[rng.beta(5, 2, 100), rng.beta(2, 5, 100)]
thr, rec, esp = threshold_for_recall(y, p, 0.95)
m = metrics_at(y, p, thr)
assert rec >= 0.95 and abs(m["recall"] - rec) < 1e-9 and abs(m["especificidade"] - esp) < 1e-9
assert 0.5 < auc(y, p) < 1

df = pd.DataFrame({"y": y, "prob": p, "id_embalagem": [f"E{i // 4}" for i in range(200)],
                   "tipo_dano": ["furo" if i % 2 else "rasgo" for i in range(200)]})
lo, hi, nv = bootstrap_ci(df, lambda d: auc(d["y"], d["prob"]), n=300)
assert lo <= auc(y, p) <= hi and nv > 250
e = errors_by_stratum(df, "tipo_dano", thr)
assert set(e["tipo_dano"]) == {"furo", "rasgo"} and e["imagens"].sum() == 200

g = df["id_embalagem"].to_numpy()
assert all((g == k).sum() == 4 for k in np.unique(g))
print("OK: todos os testes passaram")
