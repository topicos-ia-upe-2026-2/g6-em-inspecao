"""Exercita a câmera e o upload com fotos injetadas no Streamlit AppTest."""
import argparse
import io
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import torch
import torchvision  # Pré-carrega as extensões antes da thread do AppTest.
from streamlit.testing.v1 import AppTest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("outputs/propria_finetune"))
    parser.add_argument("--images", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model_dir = args.run / "model"
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    threshold = config["limiar"]
    margin = config.get("margem_revisar", 0.10)
    lower, upper = config.get("faixa_inspecionar", (threshold - margin, threshold + margin))
    predictions = pd.read_csv(args.run / "test_preds.csv")
    # Montagem de demonstração (fora da base) com pontuação na faixa A INSPECIONAR.
    demo = Path("demo_e4/revisar_montagem.png")
    if (args.images / demo).exists():
        predictions = pd.concat([predictions, pd.DataFrame(
            [{"arquivo": demo.as_posix(), "classe": "demonstracao", "prob": (lower + upper) / 2}])],
            ignore_index=True)
    cases = [
        ("Câmera", "camera_input", predictions["prob"].idxmin()),
        ("Arquivo", "file_uploader", predictions["prob"].idxmax()),
    ]
    if (args.images / demo).exists():
        cases.append(("Arquivo", "file_uploader", len(predictions) - 1))
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    with TemporaryDirectory() as directory:
        log_path = Path(directory) / "app.csv"
        operator_log = Path(directory) / "operador.csv"
        env = {"INSPECAO_MODEL_DIR": str(model_dir.resolve()), "INSPECAO_APP_LOG": str(log_path),
               "INSPECAO_OPERADOR_LOG": str(operator_log)}
        with patch.dict(os.environ, env):
            app = AppTest.from_file(str(app_path), default_timeout=90).run()
            assert not app.exception and app.get("camera_input")
            for mode, widget, index in cases:
                app.button[0].click().run()
                assert not app.exception
                app.radio[0].set_value(mode)
                case = predictions.loc[index]
                photo = io.BytesIO((args.images / case["arquivo"]).read_bytes())
                photo.file_id = case["arquivo"]
                with patch(f"streamlit.{widget}", return_value=photo):
                    app.run()
                    assert not app.exception
                    app.button[1].click().run()
                assert not app.exception
                p = case["prob"]
                expected = "APROVADA" if p < lower else ("RECUSADA" if p >= upper else "A INSPECIONAR")
                alerts = [alert.value for alert in [*app.success, *app.warning, *app.error]]
                assert any(expected in alert for alert in alerts), alerts
                # Decisão do operador e Grad-CAM de diagnóstico na mesma foto.
                with patch(f"streamlit.{widget}", return_value=photo):
                    next(b for b in app.button if b.label == "Operador: RECUSAR").click().run()
                    assert not app.exception
                    app.checkbox[0].check().run()
                    assert not app.exception, app.exception
                    assert sum(type(e).__name__ == "Image" for e in app.main) == 2  # foto + mapa
            log = pd.read_csv(log_path)
            operator = pd.read_csv(operator_log)
    assert len(operator) == len(cases) and operator["decisao_operador"].eq("RECUSADA").all()
    assert len(log) == len(cases)
    assert log["tempo_tarefa_s"].ge(log["tempo_inferencia_s"]).all()
    results = {
        "metodo": "Streamlit AppTest com fotos injetadas",
        "entradas": [mode for mode, _, _ in cases],
        "saidas": log["decisao"].tolist(),
        "decisoes_operador_registradas": int(len(operator)),
        "mediana_inferencia_s": median(log["tempo_inferencia_s"]),
        "exemplos": [
            {
                "entrada": mode,
                "arquivo": predictions.loc[index, "arquivo"],
                "classe_real": predictions.loc[index, "classe"],
                "prob_recusada": float(entry.prob_recusada),
                "decisao": entry.decisao,
            }
            for (mode, _, index), entry in zip(cases, log.itertuples(index=False))
        ],
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
