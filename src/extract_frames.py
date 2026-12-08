"""Extração versionada de quadros de vídeo (D6).

Regra da base (07/12/2026): uma foto do vídeo a cada 2 segundos (--intervalo 2). O vídeo em si não entra na base.
Critérios:
  1. um quadro a cada --intervalo segundos;
  2. opcional, desligado por padrão: descartar quadros quase iguais ao anterior (dHash, --hamming > 0);
  3. nitidez pela variância do Laplaciano. Quadros abaixo de --nitidez-rel x mediana do vídeo
     não são descartados em silêncio: recebem a classe `a_inspecionar`.

Todos os quadros de um vídeo recebem o mesmo id_fonte e o mesmo id_embalagem (sem vazamento).
Gera as imagens e um CSV com as colunas do metadata mais frame_idx, timestamp_s, nitidez e criterio_extracao.

Exemplo:
    python src/extract_frames.py --video data/raw/videos/video_2026-12-07_15-00-42.mp4 \
        --out data/raw/recusadas/sessao_2026-12-07 --id-fonte S1207_V1500 \
        --id-embalagem R21 --classe recusada --sessao sessao_2026-12-07

Requer opencv-python-headless (opcional no requirements.txt).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def dhash(frame, size=8):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def nitidez(frame):
    return float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def candidatos(video, passo_s):
    """Lê um quadro a cada passo_s segundos (amostragem fina, antes dos filtros)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    t = 0.0
    while t < dur:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            break
        yield int(round(t * fps)), t, fr
        t += passo_s
    cap.release()


def extrair(video, intervalo=2.0, hamming=0, nitidez_rel=0.4, passo=0.25):
    quadros = list(candidatos(video, passo))
    if not quadros:
        return []
    med = float(np.median([nitidez(f) for _, _, f in quadros]))
    escolhidos, ultimo_t, ultimo_h = [], -1e9, None
    for idx, t, fr in quadros:
        if t - ultimo_t < intervalo:
            continue
        h = dhash(fr)
        if ultimo_h is not None and int((h != ultimo_h).sum()) < hamming:
            continue
        n = nitidez(fr)
        escolhidos.append({"frame_idx": idx, "timestamp_s": round(t, 2), "nitidez": round(n, 1),
                           "nitida": n >= nitidez_rel * med, "img": fr})
        ultimo_t, ultimo_h = t, h
    return escolhidos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="pasta das imagens (dentro de data/raw)")
    ap.add_argument("--raw", type=Path, default=Path("data/raw"), help="raiz usada no caminho do metadata")
    ap.add_argument("--id-fonte", required=True)
    ap.add_argument("--id-embalagem", required=True)
    ap.add_argument("--classe", required=True, choices=["aprovada", "recusada", "a_inspecionar"])
    ap.add_argument("--tipo-dano", default="")
    ap.add_argument("--sessao", default="")
    ap.add_argument("--dispositivo", default="")
    ap.add_argument("--intervalo", type=float, default=2.0, help="segundos mínimos entre quadros")
    ap.add_argument("--hamming", type=int, default=0, help="distância mínima de dHash (0-64); 0 desliga o filtro")
    ap.add_argument("--nitidez-rel", type=float, default=0.4, help="fração da mediana de nitidez do vídeo")
    ap.add_argument("--csv", type=Path, default=None, help="CSV de saída (padrão: <out>/<id_fonte>_quadros.csv)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    criterio = f"1 quadro a cada {a.intervalo}s;" + (f"dhash>={a.hamming};" if a.hamming else "") + f"nitidez>={a.nitidez_rel}xmediana"
    linhas = []
    for i, q in enumerate(extrair(a.video, a.intervalo, a.hamming, a.nitidez_rel)):
        nome = f"{a.id_fonte}_{i:02d}.jpg"
        cv2.imwrite(str(a.out / nome), q["img"], [cv2.IMWRITE_JPEG_QUALITY, 95])
        classe = a.classe if q["nitida"] else "a_inspecionar"
        linhas.append({
            "arquivo": (a.out / nome).relative_to(a.raw).as_posix() if a.out.is_relative_to(a.raw) else nome,
            "id_embalagem": a.id_embalagem, "tipo_embalagem": "plastico", "classe": classe,
            "tipo_dano": a.tipo_dano if classe == "recusada" else "", "origem_dano": "",
            "dispositivo": a.dispositivo, "responsavel": "", "sessao": a.sessao, "id_fonte": a.id_fonte,
            "frame_idx": q["frame_idx"], "timestamp_s": q["timestamp_s"], "nitidez": q["nitidez"],
            "criterio_extracao": criterio if q["nitida"] else criterio + ";abaixo_da_nitidez",
        })
    df = pd.DataFrame(linhas)
    destino = a.csv or a.out / f"{a.id_fonte}_quadros.csv"
    df.to_csv(destino, index=False)
    n_rev = int((df["classe"] == "a_inspecionar").sum()) if len(df) else 0
    print(f"{len(df)} quadros de {a.video.name} ({n_rev} marcados como a_inspecionar por nitidez). CSV: {destino}")


if __name__ == "__main__":
    main()
