"""Aplicação Streamlit (E3/E4): decisão do modelo, decisão do operador e Grad-CAM de diagnóstico."""
import csv, json, os, sys, time
import numpy as np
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
LOG_OPERADOR = Path(os.environ.get("INSPECAO_OPERADOR_LOG", "outputs/app_operador.csv"))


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

def entrada(cfg, img):
    """Mesmo pré-processamento do treino. Modelos treinados na base padronizada (D9) pedem a
    padronização de luz antes do letterbox (config `padronizar_entrada`)."""
    if cfg.get("padronizar_entrada"):
        from padronizar_dataset import padronizar_imagem  # requer opencv-python-headless
        bgr = np.asarray(img)[..., ::-1].copy()
        img = Image.fromarray(padronizar_imagem(bgr)[..., ::-1].copy())
    return letterbox(img, cfg["tamanho"])

def tensor(img):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return tf(img).unsqueeze(0)

def prever(m, cfg, img):
    x = tensor(entrada(cfg, img)).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        return float(torch.softmax(m(x), 1)[0, 1])

def mapa_gradcam(m, cfg, img):
    """Grad-CAM só como diagnóstico: mostra as regiões que mais pesaram na pontuação de dano."""
    from gradcam import gradcam, overlay
    base = entrada(cfg, img)
    with torch.enable_grad():
        cam = gradcam(m, tensor(base).contiguous(memory_format=torch.channels_last))
    return overlay(base, cam)

def faixa(cfg):
    """Faixa A INSPECIONAR calibrada na validação (D5); sem ela, usa limiar ± margem."""
    if "faixa_inspecionar" in cfg:
        return tuple(cfg["faixa_inspecionar"])
    m = cfg.get("margem_revisar", 0.10)
    return cfg["limiar"] - m, cfg["limiar"] + m

def decidir(p, inferior, superior):
    if p < inferior: return "APROVADA"
    return "RECUSADA" if p >= superior else "A INSPECIONAR"

def gravar(caminho, cabecalho, linha):
    with log_lock():
        caminho.parent.mkdir(parents=True, exist_ok=True)
        novo = not caminho.exists() or caminho.stat().st_size == 0
        with caminho.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if novo:
                writer.writerow(cabecalho)
            writer.writerow(linha)

def registrar(linha):
    gravar(LOG, ["data_hora", "prob_recusada", "decisao", "tempo_inferencia_s", "tempo_tarefa_s"], linha)

def registrar_operador(linha):
    """Decisão humana ligada à inspeção (data_hora_inspecao) para medir concordância e tempo."""
    gravar(LOG_OPERADOR, ["data_hora", "data_hora_inspecao", "prob_recusada", "decisao_modelo",
                          "decisao_operador", "tempo_ate_decisao_s"], linha)

st.set_page_config(page_title="Bolacha Adrião Inspeção", layout="centered")
st.title("Bolacha Adrião Inspeção")
st.caption("Protótipo acadêmico. A indicação apoia o operador; a decisão final é do operador.")
if not (CKPT.exists() and CFG.exists()):
    st.error("Configure INSPECAO_MODEL_DIR com best.pt e config.json do modelo adaptado.")
    st.stop()

versao = (CKPT.stat().st_mtime_ns, CFG.stat().st_mtime_ns)
modelo, cfg = carregar(versao)
limiar = cfg["limiar"]
inferior, superior = faixa(cfg)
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
    st.image(img, width="stretch")
    if st.button("Inspecionar", type="primary"):
        t0 = time.perf_counter()
        p = prever(modelo, cfg, img)
        fim = time.perf_counter()
        decisao = decidir(p, inferior, superior)
        inicio = st.session_state.get("inicio")
        tempo_tarefa = fim - inicio if inicio is not None else None
        quando = datetime.now().isoformat(timespec="seconds")
        registrar([quando, f"{p:.4f}", decisao,
                   f"{fim - t0:.3f}", f"{tempo_tarefa:.3f}" if tempo_tarefa is not None else ""])
        st.session_state.update(resultado=chave, p=p, decisao=decisao, tempo_tarefa=tempo_tarefa,
                                quando=quando, operador=None)
    if st.session_state.get("resultado") != chave:
        st.stop()
    p, decisao = st.session_state["p"], st.session_state["decisao"]
    if st.session_state["tempo_tarefa"] is not None:
        st.caption(f"Tempo da tarefa: {st.session_state['tempo_tarefa']:.1f} s")
    {"RECUSADA": st.error, "APROVADA": st.success, "A INSPECIONAR": st.warning}[decisao](
        f"**{decisao}**  \nConfiança estimada de dano: {p:.0%} (não calibrada; limiar de decisão: {limiar:.2f})")
    if decisao == "A INSPECIONAR":
        st.info(f"Motivo: a pontuação de dano ficou entre {inferior:.0%} e {superior:.0%}, faixa em que o modelo "
                "não decide sozinho. Confira a selagem e a embalagem manualmente.")

    st.markdown("**Decisão do operador**")
    if st.session_state.get("operador"):
        st.caption(f"Registrada: {st.session_state['operador']}")
    else:
        c1, c2 = st.columns(2)
        escolha = "APROVADA" if c1.button("Operador: APROVAR") else ("RECUSADA" if c2.button("Operador: RECUSAR")
                                                                     else None)
        if escolha:
            inicio = st.session_state.get("inicio")
            espera = time.perf_counter() - inicio if inicio is not None else None
            registrar_operador([datetime.now().isoformat(timespec="seconds"), st.session_state["quando"],
                                f"{p:.4f}", decisao, escolha, f"{espera:.3f}" if espera is not None else ""])
            st.session_state["operador"] = escolha
            st.caption(f"Registrada: {escolha}")

    with st.expander("Diagnóstico do modelo (Grad-CAM)"):
        st.caption("Uso técnico, não é a decisão. Regiões quentes foram as que mais pesaram na pontuação de dano; "
                   "se ficarem no fundo e não na embalagem, a indicação merece desconfiança.")
        if st.checkbox("Gerar mapa", key=f"gradcam_{pacote}"):
            st.image(mapa_gradcam(modelo, cfg, img), width="stretch")
