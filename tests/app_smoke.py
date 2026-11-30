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
    margin = config["margem_revisar"]
    predictions = pd.read_csv(args.run / "test_preds.csv")
    cases = [
        ("Câmera", "camera_input", (predictions["prob"] - threshold).abs().idxmin()),
        ("Arquivo", "file_uploader", predictions["prob"].idxmax()),
    ]
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    with TemporaryDirectory() as directory:
        log_path = Path(directory) / "app.csv"
        env = {"INSPECAO_MODEL_DIR": str(model_dir.resolve()), "INSPECAO_APP_LOG": str(log_path)}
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
                expected = "REVISAR" if abs(p - threshold) <= margin else (
                    "RECUSADA" if p >= threshold else "APROVADA"
                )
                alerts = [alert.value for alert in [*app.success, *app.warning, *app.error]]
                assert any(expected in alert for alert in alerts), alerts
            log = pd.read_csv(log_path)
    assert len(log) == len(cases)
    assert log["tempo_tarefa_s"].ge(log["tempo_inferencia_s"]).all()
    results = {
        "metodo": "Streamlit AppTest com fotos injetadas",
        "entradas": [mode for mode, _, _ in cases],
        "saidas": log["decisao"].tolist(),
        "mediana_inferencia_s": median(log["tempo_inferencia_s"]),
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results)


if __name__ == "__main__":
    main()
