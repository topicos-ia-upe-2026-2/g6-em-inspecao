"""Aplicação Streamlit (E3)."""
import csv, json, os, sys, time
from threading import Lock
from datetime import datetime
from pathlib import Path
import streamlit as st, torch, torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms
sys.path.insert(0, str(Path(__file__).parent / "src"))
from preprocess import MEAN, STD, letterbox

MODEL_DIR = Path(os.environ.get("INSPECAO_MODEL_DIR", "outputs/propria_finetune/model"))
CKPT, CFG = MODEL_DIR / "best.pt", MODEL_DIR / "config.json"
LOG = Path(os.environ.get("INSPECAO_APP_LOG", "outputs/app_log.csv"))


@st.cache_resource
def log_lock():
    return Lock()

@st.cache_resource
def carregar(versao):
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    m = models.mobilenet_v2(weights=None).to(memory_format=torch.channels_last)
    m.classifier[1] = nn.Linear(1280, 2)
    m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    return m.eval(), cfg

def prever(m, cfg, img):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    x = tf(letterbox(img, cfg["tamanho"])).unsqueeze(0).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        return float(torch.softmax(m(x), 1)[0, 1])

def decidir(p, limiar, margem):
    if abs(p - limiar) <= margem: return "REVISAR"
    return "RECUSADA" if p >= limiar else "APROVADA"

def registrar(linha):
    with log_lock():
        LOG.parent.mkdir(parents=True, exist_ok=True)
        novo = not LOG.exists() or LOG.stat().st_size == 0
        with LOG.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if novo:
                writer.writerow(["data_hora", "prob_recusada", "decisao", "tempo_inferencia_s",
                                 "tempo_tarefa_s"])
            writer.writerow(linha)

st.set_page_config(page_title="Inspeção de embalagens", layout="centered")
st.title("Inspeção de embalagens")
st.caption("Protótipo acadêmico. A indicação apoia o operador; a decisão final é do operador.")
if not (CKPT.exists() and CFG.exists()):
    st.error("Configure INSPECAO_MODEL_DIR com best.pt e config.json do modelo adaptado.")
    st.stop()

versao = (CKPT.stat().st_mtime_ns, CFG.stat().st_mtime_ns)
modelo, cfg = carregar(versao)
limiar, margem = cfg["limiar"], cfg.get("margem_revisar", 0.10)
if cfg.get("base") and cfg["base"] != "propria":
    st.info(f"Demonstração experimental com a base {cfg['base']}.")
if st.button("Iniciar novo pacote"):
    st.session_state["inicio"] = time.perf_counter()
    st.session_state["pacote"] = st.session_state.get("pacote", 0) + 1
    st.session_state.pop("resultado", None)

pacote = st.session_state.get("pacote", 0)
modo = st.radio("Entrada", ["Câmera", "Arquivo"], horizontal=True, key=f"entrada_{pacote}")
if modo == "Câmera":
    arquivo = st.camera_input("Fotografe a embalagem", key=f"camera_{pacote}")
else:
    arquivo = st.file_uploader("Envie uma fotografia", type=["jpg", "jpeg", "png"], key=f"arquivo_{pacote}")

if arquivo is not None:
    try:
        with Image.open(arquivo) as foto:
            img = ImageOps.exif_transpose(foto).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("A imagem não pôde ser lida. Tente outra foto.")
        st.stop()
    chave = (arquivo.file_id, versao)
    st.image(img, use_container_width=True)
    if st.button("Inspecionar", type="primary"):
        t0 = time.perf_counter()
        p = prever(modelo, cfg, img)
        fim = time.perf_counter()
        decisao = decidir(p, limiar, margem)
        inicio = st.session_state.get("inicio")
        tempo_tarefa = fim - inicio if inicio is not None else None
        registrar([datetime.now().isoformat(timespec="seconds"), f"{p:.4f}", decisao,
                   f"{fim - t0:.3f}", f"{tempo_tarefa:.3f}" if tempo_tarefa is not None else ""])
        st.session_state.update(resultado=chave, p=p, decisao=decisao, tempo_tarefa=tempo_tarefa)
    if st.session_state.get("resultado") != chave:
        st.stop()
    p, decisao = st.session_state["p"], st.session_state["decisao"]
    if st.session_state["tempo_tarefa"] is not None:
        st.caption(f"Tempo da tarefa: {st.session_state['tempo_tarefa']:.1f} s")
    {"RECUSADA": st.error, "APROVADA": st.success, "REVISAR": st.warning}[decisao](
        f"**{decisao}**  \nConfiança estimada de dano: {p:.0%} (não calibrada; limiar de decisão: {limiar:.2f})")
    if decisao == "REVISAR": st.info("A confiança está perto do limiar. Avalie a embalagem manualmente.")
