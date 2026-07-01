from __future__ import annotations

import base64
import hashlib
import html
import io
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import requests
import streamlit as st

from prism_engine import PrismConfig, build_package, detect_rag_index_mode

BASE_DIR = Path(__file__).resolve().parent
RAG_V3_PATH = BASE_DIR / "data" / "rag_index_ready_v3.jsonl"
RAG_LEGACY_PATH = BASE_DIR / "data" / "rag_index_ready.jsonl"
PUBLIC_METADATA_RAG_PATH = BASE_DIR / "data" / "artifact_dataset" / "rag_index_metadata_sanitized.jsonl"
DEFAULT_RAG_PATH = RAG_V3_PATH if RAG_V3_PATH.exists() else (RAG_LEGACY_PATH if RAG_LEGACY_PATH.exists() else PUBLIC_METADATA_RAG_PATH)
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_CACHE_DIR = BASE_DIR / "cache"
PRISM_LOGO_PATH = BASE_DIR / "assets" / "prism_logo_oficial.png"

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "480"))
TOP_K = int(os.getenv("PRISM_TOP_K", "3"))
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "850"))
ADMIN_KEY = os.getenv("PRISM_ADMIN_KEY", "prism-admin")


st.set_page_config(
    page_title="PRISM Classroom Generator",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --prism-blue: #1f6feb;
        --prism-blue-soft: #eef5ff;
        --prism-blue-line: #c9dcff;
        --prism-text: #1f2d3d;
        --prism-muted: #5d6b79;
        --prism-line: #d9e1ea;
        --prism-warning-bg: #fff7ed;
        --prism-success-bg: #effaf3;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #ffffff !important;
        color: var(--prism-text) !important;
    }
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="collapsedControl"] {
        visibility: hidden !important;
        display: none !important;
        height: 0 !important;
    }
    .block-container {
        max-width: 1180px !important;
        padding-top: 2.0rem !important;
        padding-bottom: 2rem !important;
    }
    h1, h2, h3, h4, h5, h6, p, span, li, label, div {
        color: var(--prism-text);
    }
    .prism-hero {
        margin-top: 0;
        border-bottom: 1px solid var(--prism-line);
        padding-bottom: .95rem;
        margin-bottom: 1.05rem;
        display: flex;
        align-items: center;
        justify-content: flex-start;
    }
    .prism-logo-official {
        width: min(620px, 100%);
        max-width: 620px;
        height: auto;
        object-fit: contain;
        display: block;
    }
    .prism-logo-fallback {
        font-size: 3.15rem;
        line-height: 1.05;
        font-weight: 850;
        color: var(--prism-blue) !important;
        margin: 0;
        letter-spacing: .01em;
    }
    .info-box {
        background: var(--prism-blue-soft);
        border: 1px solid var(--prism-blue-line);
        border-left: 6px solid var(--prism-blue);
        color: #17324d !important;
        padding: 1rem 1.1rem;
        border-radius: 14px;
        margin: 0.5rem 0 1.2rem 0;
    }
    .helper-card {
        background: #fbfdff;
        border: 1px solid #d9e1ea;
        border-radius: 14px;
        padding: .9rem 1rem;
        margin: .4rem 0 1rem 0;
    }
    .field-label {
        margin: .55rem 0 .25rem 0;
        font-size: 1rem;
        font-weight: 700;
        color: var(--prism-text) !important;
    }
    .required-pill {
        display: inline-block;
        margin-left: .5rem;
        font-size: .74rem;
        font-weight: 700;
        letter-spacing: .02em;
        color: #9a3412 !important;
        background: #ffedd5;
        border: 1px solid #fdba74;
        border-radius: 999px;
        padding: .14rem .45rem;
        vertical-align: middle;
    }
    .status-box {
        background: #fff7ed;
        border: 2px solid #fdba74;
        border-left: 8px solid #f59e0b;
        border-radius: 16px;
        padding: 1rem 1.15rem;
        margin-top: .65rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(245, 158, 11, .10);
    }
    .success-box {
        background: var(--prism-success-bg);
        border: 1px solid #bbf7d0;
        border-left: 6px solid #22c55e;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-top: .65rem;
        margin-bottom: 1rem;
    }
    .small-note {
        color: var(--prism-muted) !important;
        font-size: .92rem;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="base-input"] > div,
    .stTextInput > div > div,
    .stNumberInput > div > div {
        background: #fcfdff !important;
        color: var(--prism-text) !important;
        border: 2px solid #bfd1ea !important;
        border-radius: 14px !important;
        box-shadow: 0 0 0 3px rgba(31,111,235,.05) !important;
    }
    div[data-baseweb="select"] input,
    .stTextInput input,
    .stNumberInput input {
        color: var(--prism-text) !important;
        -webkit-text-fill-color: var(--prism-text) !important;
    }
    div[data-testid="stTextArea"] textarea {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        font-size: .95rem;
        line-height: 1.45;
        background: #fcfdff !important;
        color: #1f2d3d !important;
        border-radius: 14px !important;
        border: 2px solid #bfd1ea !important;
        box-shadow: 0 0 0 3px rgba(31,111,235,.05) !important;
    }
    input::placeholder, textarea::placeholder,
    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder,
    [data-baseweb="base-input"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #c9d1db !important;
        opacity: 1 !important;
        font-weight: 400 !important;
        -webkit-text-fill-color: #c9d1db !important;
    }
    input::-webkit-input-placeholder,
    textarea::-webkit-input-placeholder {
        color: #c9d1db !important;
        -webkit-text-fill-color: #c9d1db !important;
    }
    .field-hint {
        color: #7b8794 !important;
        font-size: .88rem;
        margin: .18rem 0 .75rem 0;
        padding-left: .12rem;
    }
    .status-log-card {
        background: #f8fbff;
        border: 2px solid #bfd1ea;
        border-left: 8px solid var(--prism-blue);
        border-radius: 16px;
        padding: .85rem 1rem 1rem 1rem;
        margin-top: .8rem;
        box-shadow: 0 8px 24px rgba(31,111,235,.08);
    }
    .status-log-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: var(--prism-blue) !important;
        margin: 0 0 .55rem 0;
    }
    .status-log-note {
        color: var(--prism-muted) !important;
        font-size: .9rem;
        margin-bottom: .55rem;
    }
    .status-log-card textarea {
        background: #ffffff !important;
        border: 2px solid #bfd1ea !important;
        border-radius: 12px !important;
        color: #334155 !important;
        font-size: 1rem !important;
        line-height: 1.5 !important;
    }
    .persona-card {
        background: #fbfdff;
        border: 1.5px solid #d9e1ea;
        border-radius: 16px;
        padding: 1.05rem 1.15rem;
        margin: .9rem 0 1.2rem 0;
        box-shadow: 0 2px 10px rgba(15,23,42,.03);
    }
    .persona-card h3 {
        color: var(--prism-blue) !important;
        margin: 0 0 .75rem 0 !important;
        font-weight: 850 !important;
    }
    .persona-text {
        color: var(--prism-text) !important;
        font-size: 1rem;
        line-height: 1.58;
        white-space: pre-wrap;
    }
    .stButton > button, .stDownloadButton > button {
        background: #ffffff !important;
        color: var(--prism-text) !important;
        border: 1px solid #cfd8e3 !important;
        border-radius: 12px !important;
        box-shadow: none !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="primary"] {
        background: var(--prism-blue) !important;
        color: #ffffff !important;
        border: 1px solid var(--prism-blue) !important;
    }
    .stButton > button:disabled {
        opacity: .45 !important;
    }
    div[data-testid="stProgressBar"] > div > div {
        background-color: var(--prism-blue) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def split_lines(text: str) -> List[str]:
    raw = re.split(r"[\n;]+", text or "")
    return [item.strip(" -•\t") for item in raw if item.strip(" -•\t")]


def scenario_hash(payload: Dict[str, Any]) -> str:
    raw = "|".join([
        payload.get("titulo", ""),
        payload.get("sistema", ""),
        payload.get("usuario_focal", ""),
        payload.get("tarefa_principal", ""),
        payload.get("barreiras", ""),
        payload.get("aspectos_inclusao", ""),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def logo_html() -> str:
    if PRISM_LOGO_PATH.exists():
        encoded = base64.b64encode(PRISM_LOGO_PATH.read_bytes()).decode("ascii")
        return f'<img class="prism-logo-official" src="data:image/png;base64,{encoded}" alt="Logo PRISM" />'
    return '<div class="prism-logo-fallback">PRISM</div>'


def required_field_label(text_label: str) -> None:
    st.markdown(f'<div class="field-label">{text_label}<span class="required-pill">Obrigatório</span></div>', unsafe_allow_html=True)


def field_hint(text_value: str) -> None:
    st.markdown(f'<div class="field-hint">{html.escape(text_value)}</div>', unsafe_allow_html=True)


def render_persona(label: str, body: str) -> None:
    safe_label = html.escape(label)
    safe_body = html.escape(body or "").strip()
    st.markdown(
        f'<div class="persona-card"><h3><b>{safe_label}</b></h3><div class="persona-text">{safe_body}</div></div>',
        unsafe_allow_html=True,
    )


def get_query_param(name: str) -> str:
    try:
        value = st.query_params.get(name, "")
        if isinstance(value, list):
            return str(value[0]) if value else ""
        return str(value)
    except Exception:
        try:
            value = st.experimental_get_query_params().get(name, [""])
            return str(value[0]) if value else ""
        except Exception:
            return ""


def is_admin_mode() -> bool:
    return os.getenv("PRISM_SHOW_ADMIN", "0") == "1" or get_query_param("admin") == ADMIN_KEY


ADMIN_MODE = is_admin_mode()


st.markdown(
    f"""
    <div class="prism-hero">
      {logo_html()}
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="info-box">Preencha os dados do sistema, do usuário focal e do contexto de uso. O PRISM usará essas informações para gerar duas versões: <b>Persona sem dataset</b> e <b>Persona com dataset</b>.</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.subheader("1. Dados para geração das personas")
    st.markdown(
        '<div class="helper-card"><b>Preencha como uma equipe de desenvolvimento.</b><br>'
        'Informe o sistema, o usuário focal e o contexto de uso. Esses dados serão usados pelo PRISM para gerar duas personas que apoiem decisões de interface, acessibilidade, inclusão, privacidade e requisitos de IHC.</div>',
        unsafe_allow_html=True,
    )
    required_field_label("Nome do sistema ou app")
    system_name = st.text_input(
        "Nome do sistema ou app",
        placeholder="Ex.: App Laços de Cuidado",
        key="system_name",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: App Laços de Cuidado")
    required_field_label("O que esse sistema faz?")
    system_description = st.text_area(
        "O que esse sistema faz?",
        placeholder="Descreva aqui o objetivo do sistema",
        height=95,
        key="system_description",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: Aplicativo para organizar rede de apoio, consultas, medicamentos, emergências e contatos de confiança.")
    required_field_label("Quem é o usuário focal?")
    user_focus = st.text_input(
        "Quem é o usuário focal?",
        placeholder="Ex.: Homem gay idoso com mobilidade reduzida",
        key="user_focus",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: Homem gay idoso com mobilidade reduzida.")
    required_field_label("Qual tarefa ou situação principal essa pessoa precisa realizar no sistema?")
    main_task = st.text_area(
        "Qual tarefa ou situação principal essa pessoa precisa realizar no sistema?",
        placeholder="Descreva aqui a tarefa ou situação principal",
        height=115,
        key="main_task",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: Cadastrar seu marido e pessoas de confiança na rede de apoio, configurar permissões e receber lembretes.")
    required_field_label("Que barreiras de acessibilidade ou interação devem ser consideradas?")
    accessibility_barriers = st.text_area(
        "Que barreiras de acessibilidade ou interação devem ser consideradas?",
        placeholder="Liste barreiras de acessibilidade ou interação",
        height=105,
        key="accessibility_barriers",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: botões pequenos; contraste baixo; navegação difícil; pouca compatibilidade com leitor de tela; notificações confusas.")
    required_field_label("Que aspectos de diversidade, inclusão ou privacidade precisam ser considerados?")
    inclusion_aspects = st.text_area(
        "Que aspectos de diversidade, inclusão ou privacidade precisam ser considerados?",
        placeholder="Liste aspectos de diversidade, inclusão ou privacidade",
        height=105,
        key="inclusion_aspects",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: reconhecimento de cônjuge do mesmo gênero; família escolhida; privacidade de dados de saúde; linguagem não heteronormativa.")
    st.markdown('<div class="field-label">Tem algum cuidado que você quer que a ferramenta tenha?<span class="required-pill" style="color:#475569 !important;background:#f1f5f9;border-color:#cbd5e1;">Opcional</span></div>', unsafe_allow_html=True)
    cautions = st.text_area(
        "Tem algum cuidado que você quer que a ferramenta tenha?",
        placeholder="Digite aqui algum cuidado específico, se houver",
        height=95,
        key="cautions",
        label_visibility="collapsed",
    )
    field_hint("Exemplo: evitar reduzir a pessoa à identidade, deficiência, idade ou sofrimento; evitar linguagem estereotipada.")

    missing = []
    if not system_name.strip():
        missing.append("nome do sistema")
    if not system_description.strip():
        missing.append("descrição do sistema")
    if not user_focus.strip():
        missing.append("usuário focal")
    if not main_task.strip():
        missing.append("tarefa ou situação principal")
    if not accessibility_barriers.strip():
        missing.append("barreiras de acessibilidade/interação")
    if not inclusion_aspects.strip():
        missing.append("aspectos de diversidade/inclusão/privacidade")

    scenario_payload = {
        "titulo": system_name.strip(),
        "sistema": system_description.strip(),
        "usuario_focal": user_focus.strip(),
        "situacao": main_task.strip(),
        "tarefa_principal": main_task.strip(),
        "barreiras": accessibility_barriers.strip(),
        "barreiras_acessibilidade": accessibility_barriers.strip(),
        "aspectos_inclusao": inclusion_aspects.strip(),
        "cuidados_estereotipos": cautions.strip(),
        "pontos_de_atencao": split_lines(accessibility_barriers) + split_lines(inclusion_aspects),
        "filters": {},
    }
    scenario_payload["id"] = "custom_" + scenario_hash(scenario_payload)

    if not missing:
        with st.container(border=True):
            st.markdown("### Resumo dos dados informados")
            st.write(f"**Sistema:** {scenario_payload['titulo']}")
            st.write(f"**Usuário focal:** {scenario_payload['usuario_focal']}")
            st.write(f"**Tarefa/situação:** {scenario_payload['tarefa_principal']}")

with right:
    st.subheader("2. Gerar pacote de personas")
    st.markdown(
        """
        O PRISM cria automaticamente:

        - um código no formato **PACOTE-XXX**;
        - duas personas para os dados informados: uma **sem dataset** e uma **com dataset**;
        - atenção a IHC, acessibilidade, inclusão e privacidade;
        - uma saída organizada para leitura e download;
        - um manifesto privado com os metadados de geração de cada persona.
        """
    )
    st.markdown('<div class="small-note">Modelo padrão: <b>qwen2.5:3b</b>. Esta versão prioriza rapidez e estabilidade para uso em sala.</div>', unsafe_allow_html=True)
    generate = st.button("Gerar personas com e sem dataset", type="primary", use_container_width=True, disabled=bool(missing))
    if missing:
        st.markdown('<div class="small-note">Preencha os campos obrigatórios para habilitar a geração.</div>', unsafe_allow_html=True)

    status_area = st.container()

    if generate:
        with status_area:
            os.environ["OLLAMA_REQUEST_TIMEOUT"] = str(TIMEOUT)
            os.environ["OLLAMA_NUM_PREDICT"] = str(NUM_PREDICT)
            config = PrismConfig(
                rag_index_path=DEFAULT_RAG_PATH,
                output_dir=DEFAULT_OUTPUT_DIR,
                cache_dir=DEFAULT_CACHE_DIR,
                model=MODEL,
                ollama_base_url=OLLAMA_BASE_URL,
                top_k=TOP_K,
                prompt_version="prism_classroom_v16_interface_clara",
                dataset_version="dataset_final_reviewed_v3_2710",
                num_predict=NUM_PREDICT,
            )

            start_ts = time.time()
            progress_bar = st.progress(0, text="Preparando...")
            status_placeholder = st.empty()
            log_placeholder = st.container()
            event_log: list[str] = []

            def update_progress(message: str, value: float) -> None:
                value = max(0.0, min(1.0, float(value)))
                progress_bar.progress(value, text=message)
                elapsed = int(time.time() - start_ts)
                mins, secs = divmod(elapsed, 60)
                event_log.append(f"{mins:02d}:{secs:02d}: {message}")
                status_placeholder.markdown(
                    f'<div class="status-box"><b>Geração em andamento: {int(value * 100)}%</b><br>{message}<br><span class="small-note">Tempo decorrido: {mins:02d}:{secs:02d}. Não feche esta aba.</span></div>',
                    unsafe_allow_html=True,
                )
                recent = "\n".join(event_log[-8:])
                log_placeholder.text_area("Andamento da geração", value=recent, height=170, disabled=True)

            try:
                update_progress("Iniciando geração...", 0.02)
                result = build_package(
                    scenario=scenario_payload,
                    config=config,
                    use_cache=True,
                    cache_only=False,
                    progress_callback=update_progress,
                )
            except Exception as exc:
                st.markdown(
                    f'<div class="status-box"><b>Não foi possível concluir a geração.</b><br>{exc}<br><span class="small-note">Confira se o Ollama está aberto, se o modelo qwen2.5:3b foi baixado e se o índice RAG existe.</span></div>',
                    unsafe_allow_html=True,
                )
                st.stop()

            total_elapsed = int(time.time() - start_ts)
            mins, secs = divmod(total_elapsed, 60)
            progress_bar.progress(1.0, text="Pacote concluído")
            status_placeholder.markdown(
                f'<div class="success-box"><b>Pacote concluído com sucesso.</b><br>{result["package_id"]} gerado em {mins:02d}:{secs:02d}.</div>',
                unsafe_allow_html=True,
            )
            event_log.append(f"{mins:02d}:{secs:02d}: Pacote concluído.")
            log_placeholder.text_area("Resumo da execução", value="\n".join(event_log[-10:]), height=170, disabled=True)
            st.session_state["last_result"] = result

result = st.session_state.get("last_result")
if result:
    st.divider()
    st.subheader("3. Personas geradas")
    st.caption("As personas abaixo são somente para leitura. Use os botões de download se quiser salvar os textos.")

    package_id = result["package_id"]
    package_dir = Path(result["package_dir"])
    displayed_personas = result.get("clean_payload", {}).get("displayed_personas", [])
    for persona_item in displayed_personas:
        render_persona(persona_item.get("student_label", "Persona"), persona_item.get("text", ""))

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "Baixar personas em .txt",
            data=result["student_text"].encode("utf-8"),
            file_name=f"{package_id}_personas_geradas.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with c2:
        md_path = package_dir / "personas_geradas.md"
        md_data = md_path.read_bytes() if md_path.exists() else result["student_text"].encode("utf-8")
        st.download_button(
            "Baixar personas em .md",
            data=md_data,
            file_name=f"{package_id}_personas_geradas.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with c3:
        if ADMIN_MODE:
            manifest_path = package_dir / "manifesto_privado.json"
            if manifest_path.exists():
                st.download_button(
                    "Baixar manifesto privado",
                    data=manifest_path.read_bytes(),
                    file_name=f"{package_id}_manifesto_privado.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            st.empty()


if ADMIN_MODE:
    st.divider()
    st.subheader("Área do pesquisador")
    st.caption("Use estes arquivos para acompanhar os pacotes gerados e seus metadados.")

    manifest_csv = DEFAULT_OUTPUT_DIR / "manifest_all_packages.csv"
    if manifest_csv.exists():
        st.download_button(
            "Baixar manifest_all_packages.csv",
            data=manifest_csv.read_bytes(),
            file_name="manifest_all_packages.csv",
            mime="text/csv",
        )
    else:
        st.info("Nenhum manifesto geral encontrado ainda.")

    if DEFAULT_OUTPUT_DIR.exists():
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in DEFAULT_OUTPUT_DIR.rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(DEFAULT_OUTPUT_DIR.parent))
        st.download_button(
            "Baixar ZIP com todos os outputs",
            data=buffer.getvalue(),
            file_name="prism_outputs.zip",
            mime="application/zip",
        )
