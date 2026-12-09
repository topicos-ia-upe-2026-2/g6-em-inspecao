"""Testes rápidos (sem PyTorch). Rodar: python -m pytest tests/test_utils.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from aplicar_revisao import aplicar
from preprocess import letterbox
from stats_utils import (auc, bootstrap_ci, errors_by_stratum, metrics_at,
                         threshold_for_recall)


@pytest.fixture
def dados():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(100), np.zeros(100)].astype(int)
    p = np.r_[rng.beta(5, 2, 100), rng.beta(2, 5, 100)]
    df = pd.DataFrame({"y": y, "prob": p, "id_embalagem": [f"E{i // 4}" for i in range(200)],
                       "tipo_dano": ["furo" if i % 2 else "rasgo" for i in range(200)]})
    return y, p, df


def test_letterbox_mantem_proporcao_e_preenche():
    lb = letterbox(Image.new("RGB", (400, 100), (255, 0, 0)), 320)
    assert lb.size == (320, 320)
    assert lb.getpixel((160, 160)) == (255, 0, 0)
    assert lb.getpixel((160, 5)) == (114, 114, 114)
    assert letterbox(Image.new("RGB", (50, 80)), 224).size == (224, 224)


def test_limiar_para_recall(dados):
    y, p, _ = dados
    thr, rec, esp = threshold_for_recall(y, p, 0.95)
    m = metrics_at(y, p, thr)
    assert rec >= 0.95
    assert m["recall"] == pytest.approx(rec)
    assert m["especificidade"] == pytest.approx(esp)
    assert 0.5 < auc(y, p) < 1


def test_bootstrap_por_embalagem(dados):
    y, p, df = dados
    lo, hi, nv = bootstrap_ci(df, lambda d: auc(d["y"], d["prob"]), n=300)
    assert lo <= auc(y, p) <= hi
    assert nv > 250


def test_erros_por_estrato(dados):
    y, p, df = dados
    thr, _, _ = threshold_for_recall(y, p, 0.95)
    e = errors_by_stratum(df, "tipo_dano", thr)
    assert set(e["tipo_dano"]) == {"furo", "rasgo"}
    assert e["imagens"].sum() == 200


def test_grupos_com_quatro_imagens(dados):
    g = dados[2]["id_embalagem"].to_numpy()
    assert all((g == k).sum() == 4 for k in np.unique(g))


def test_revisao_por_grupo_preserva_quadros_borrados_e_arquivo_tem_precedencia():
    meta = pd.DataFrame({
        "arquivo": ["a.jpg", "b.jpg", "c.jpg"], "id_embalagem": ["R06"] * 3,
        "classe": ["recusada", "a_inspecionar", "recusada"], "tipo_dano": ["", "", ""],
        "criterio_extracao": ["foto", "x;abaixo_da_nitidez", "foto"]})
    rev = pd.DataFrame({"alvo": ["c.jpg", "R06"], "classe": ["a_inspecionar", "recusada"],
                        "tipo_dano": ["", "furo"], "motivo": ["arquivo", "grupo"]})
    out = aplicar(meta, rev)
    assert out["classe"].tolist() == ["recusada", "a_inspecionar", "a_inspecionar"]
    assert out["tipo_dano"].tolist() == ["furo", "", ""]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
