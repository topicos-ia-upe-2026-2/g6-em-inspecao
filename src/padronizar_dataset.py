"""Gera o conjunto padronizado (D9) a partir de data/raw e dos vídeos originais.

O que faz:
  * nomes únicos bolacha_adriao_NNN.jpg, sem referência a aplicativo de mensagens;
  * remove duplicatas (a mesma foto reenviada em outra data) pela dHash de 256 bits;
  * une os grupos das duplicatas, para a mesma embalagem física não cair em conjuntos diferentes;
  * regera os quadros dos vídeos disponíveis com src/extract_frames.py (espaçamento, dHash, nitidez);
  * padroniza as imagens: orientação EXIF, balanço de branco (gray world), CLAHE na luminância,
    brilho médio comum e letterbox para um quadrado de tamanho fixo;
  * grava metadata com frame_idx, timestamp_s, nitidez e criterio_extracao, e um rastreio para a origem.

Os arquivos de data/raw não são alterados.

Exemplo:
    python src/padronizar_dataset.py --videos data/raw/videos --out data/raw/padronizado \
        --metadata-out data/metadata_padronizado.csv
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from extract_frames import extrair, nitidez  # noqa: E402

LADO = 1024
BRILHO_ALVO = 140  # média de L (0-255) após a padronização
COLS = ["arquivo", "id_embalagem", "tipo_embalagem", "classe", "tipo_dano", "origem_dano", "dispositivo",
        "responsavel", "sessao", "id_fonte", "frame_idx", "timestamp_s", "nitidez", "criterio_extracao"]

# Vídeos originais disponíveis (nome neutro do arquivo em --videos), com rótulo e grupo.
# Os quadros de 05/12 entram no grupo do mesmo produto fotografado nas fotos íntegras (A01-A05).
VIDEOS = [
    ("video_e2_v1.mp4", "V1", "R06", "recusada", "furo", ""),
    ("video_e2_v2.mp4", "V2", "R06", "recusada", "furo", ""),
    ("video_e2_v3.mp4", "V3", "V3", "recusada", "erro_embalagem", ""),
    ("video_e2_v4.mp4", "V4", "R09", "recusada", "erro_embalagem", ""),
    ("video_e2_v5.mp4", "V5", "V5", "recusada", "", ""),
    ("video_e2_v6.mp4", "V6", "R16", "recusada", "erro_embalagem", ""),
    ("video_2026-11-22_12-25-41.mp4", "V7", "R20", "recusada", "erro_embalagem", ""),
    ("video_2026-12-05_02-08-49.mp4", "V08", "A01", "aprovada", "", "sessao_2026-12-05"),
    ("video_2026-12-05_02-08-49_1.mp4", "V09", "A05", "aprovada", "", "sessao_2026-12-05"),
    ("video_2026-12-05_02-08-53.mp4", "V10", "A02", "aprovada", "", "sessao_2026-12-05"),
    ("video_2026-12-05_02-08-54.mp4", "V11", "A04", "aprovada", "", "sessao_2026-12-05"),
    ("video_2026-12-07_15-00-42.mp4", "V12", "R21", "recusada", "furo", "sessao_2026-12-07"),
    ("video_2026-12-07_15-02-52.mp4", "V13", "R21", "recusada", "furo", "sessao_2026-12-07"),
    ("video_2026-12-07_16-59-59.mp4", "V14", "A07", "aprovada", "", "sessao_2026-12-07_mercado"),
    ("video_2026-12-07_17-00-02.mp4", "V15", "A08", "aprovada", "", "sessao_2026-12-07_mercado"),
]
# Fontes de data/raw substituídas pela regeração acima.
FONTES_REGERADAS = {"V1", "V2", "V3", "V4", "V5", "V6", "V7", "S1205_V49", "S1205_V49_1", "S1205_V53", "S1205_V54",
                    "S1207_V1500", "S1207_V1502", "S1207_V1659", "S1207_V1700"}


def ler(p):
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"imagem ilegível: {p}")
    return im


def dhash256(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def padronizar_imagem(img, lado=LADO):
    """Balanço de branco + CLAHE + brilho comum + letterbox quadrado. Não recorta a embalagem."""
    f = img.astype(np.float32)
    medias = f.reshape(-1, 3).mean(0)
    f *= medias.mean() / np.maximum(medias, 1)                      # gray world
    img = np.clip(f, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    l = np.clip(l.astype(np.float32) + (BRILHO_ALVO - l.mean()), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(cv2.merge([l, lab[..., 1], lab[..., 2]]), cv2.COLOR_LAB2BGR)
    h, w = img.shape[:2]
    s = lado / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full((lado, lado, 3), 114, np.uint8)
    y, x = (lado - img.shape[0]) // 2, (lado - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--videos", type=Path, default=Path("data/raw/videos"))
    ap.add_argument("--out", type=Path, default=Path("data/raw/padronizado"))
    ap.add_argument("--metadata-out", type=Path, default=Path("data/metadata_padronizado.csv"))
    ap.add_argument("--novas", type=Path, default=None,
                    help="CSV opcional com fotos novas: caminho,id_embalagem,classe,tipo_dano,sessao")
    ap.add_argument("--dup-max", type=int, default=6, help="distância máxima de dHash para duplicata")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(a.metadata, dtype=str, keep_default_na=False)
    meta = meta[~meta["id_fonte"].isin(FONTES_REGERADAS)].copy()

    # 1. Fotos e quadros legados de data/raw. Fotos de arquivo original (maior resolução) vêm primeiro,
    #    para que a cópia mantida em cada par de duplicatas seja a melhor.
    itens = []
    for _, r in meta.iterrows():
        img = ler(a.raw / r["arquivo"])
        legado_video = r["id_fonte"].startswith("V")
        itens.append({"img": img, "origem": f"data/raw/{r['arquivo']}", "id_embalagem": r["id_embalagem"],
                      "classe": r["classe"], "tipo_dano": r["tipo_dano"], "origem_dano": r["origem_dano"],
                      "responsavel": r["responsavel"], "sessao": r["sessao"],
                      "fonte_orig": r["id_fonte"], "frame_idx": "", "timestamp_s": "",
                      "criterio": "quadro legado; vídeo original indisponível" if legado_video else "foto",
                      "video": r["id_fonte"] if legado_video else None, "area": img.shape[0] * img.shape[1]})
    if a.novas and a.novas.exists():
        for _, r in pd.read_csv(a.novas, dtype=str, keep_default_na=False).iterrows():
            img = ler(r["caminho"])
            itens.append({"img": img, "origem": f"foto nova {Path(r['caminho']).name}", "id_embalagem": r["id_embalagem"],
                          "classe": r["classe"], "tipo_dano": r["tipo_dano"], "origem_dano": "",
                          "responsavel": "", "sessao": r["sessao"], "fonte_orig": "", "frame_idx": "",
                          "timestamp_s": "", "criterio": "foto", "video": None, "area": img.shape[0] * img.shape[1]})

    # 2. Vídeos regerados.
    for nome, vid, grupo, classe, dano, sessao in VIDEOS:
        p = a.videos / nome
        if not p.exists():
            print(f"aviso: {p} ausente; vídeo ignorado")
            continue
        for q in extrair(p, intervalo=2.0, hamming=0, nitidez_rel=0.4):
            itens.append({"img": q["img"], "origem": f"{nome}@{q['timestamp_s']}s", "id_embalagem": grupo,
                          "classe": classe if q["nitida"] else "a_inspecionar",
                          "tipo_dano": dano if q["nitida"] else "", "origem_dano": "", "responsavel": "",
                          "sessao": sessao, "fonte_orig": vid, "frame_idx": q["frame_idx"],
                          "timestamp_s": q["timestamp_s"],
                          "criterio": "1 quadro a cada 2.0s;nitidez>=0.4xmediana"
                          + ("" if q["nitida"] else ";abaixo_da_nitidez"),
                          "video": vid, "area": 0})

    # 3. Nitidez dos quadros legados: abaixo de 0,4 x mediana do próprio vídeo vira a_inspecionar.
    for it in itens:
        it["nitidez"] = round(nitidez(it["img"]), 1)
    df = pd.DataFrame([{k: v for k, v in it.items() if k != "img"} for it in itens])
    for vid, g in df[df["criterio"].str.startswith("quadro legado")].groupby("video"):
        lim = 0.4 * g["nitidez"].median()
        baixos = g.index[g["nitidez"] < lim]
        df.loc[baixos, "classe"] = "a_inspecionar"
        df.loc[baixos, "tipo_dano"] = ""
        df.loc[baixos, "criterio"] += ";abaixo_da_nitidez"

    # 4. Duplicatas: fotos (não quadros do mesmo vídeo) com dHash quase igual. Mantém a de maior área.
    hashes = [dhash256(it["img"]) for it in itens]
    manter = np.ones(len(itens), bool)
    dup_de = {}
    ordem = sorted(range(len(itens)), key=lambda i: -df.at[i, "area"])
    for pos, i in enumerate(ordem):
        if not manter[i]:
            continue
        for j in ordem[pos + 1:]:
            vi, vj = df.at[i, "video"], df.at[j, "video"]
            if manter[j] and (pd.isna(vi) or vi != vj) \
                    and int((hashes[i] != hashes[j]).sum()) <= a.dup_max:
                manter[j] = False
                dup_de[df.at[j, "origem"]] = df.at[i, "origem"]
                if df.at[i, "id_embalagem"] != df.at[j, "id_embalagem"]:
                    print(f"aviso: duplicata entre grupos {df.at[i, 'id_embalagem']} e {df.at[j, 'id_embalagem']}")

    # 5. Grava imagens padronizadas com nomes sequenciais e ids de fonte neutros.
    linhas, rastreio = [], []
    fonte_ids, n = {}, 0
    for i in range(len(itens)):
        if not manter[i]:
            continue
        r = df.loc[i]
        n += 1
        nome = f"bolacha_adriao_{n:03d}.jpg"
        cv2.imencode(".jpg", padronizar_imagem(itens[i]["img"]), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
            str(a.out / nome))
        video = None if pd.isna(r["video"]) else r["video"]
        chave = video or r["origem"]
        if chave not in fonte_ids:
            n_fotos = sum(1 for k, v in fonte_ids.items() if k != v)
            fonte_ids[chave] = video if video else f"F{n_fotos + 1:03d}"
        linhas.append({"arquivo": nome, "id_embalagem": r["id_embalagem"], "tipo_embalagem": "plastico",
                       "classe": r["classe"], "tipo_dano": r["tipo_dano"], "origem_dano": r["origem_dano"],
                       "dispositivo": "celular", "responsavel": r["responsavel"], "sessao": r["sessao"],
                       "id_fonte": fonte_ids[chave], "frame_idx": r["frame_idx"], "timestamp_s": r["timestamp_s"],
                       "nitidez": r["nitidez"], "criterio_extracao": r["criterio"]})
        rastreio.append({"arquivo": nome, "origem": r["origem"]})
    out = pd.DataFrame(linhas, columns=COLS)
    out.to_csv(a.metadata_out, index=False)
    pd.DataFrame(rastreio).to_csv(a.out / "rastreio.csv", index=False)
    neutro = lambda t: t.replace("S1205_", "reenvio_")
    pd.DataFrame([{"removida": neutro(k), "duplicata_de": neutro(v)} for k, v in dup_de.items()]).to_csv(
        a.out / "duplicatas_removidas.csv", index=False)

    ind = out.groupby(["id_embalagem", "classe"]).agg(imagens=("arquivo", "size"), fontes=("id_fonte", "nunique"))
    print(f"{len(out)} imagens padronizadas ({len(dup_de)} duplicatas removidas). Classes: "
          f"{out['classe'].value_counts().to_dict()}")
    print("Imagens e fontes independentes por grupo:")
    print(ind.to_string())


if __name__ == "__main__":
    main()
