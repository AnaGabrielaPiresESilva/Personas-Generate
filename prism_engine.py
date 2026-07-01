from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from run_persona_ab_test_v3_fair import (
    SimpleRAGIndex,
    infer_filters,
    load_jsonl,
    safe_parse_json,
    save_json,
)

ProgressCallback = Optional[Callable[[str, float], None]]


def _progress(callback: ProgressCallback, message: str, value: float) -> None:
    if callback is not None:
        try:
            callback(message, value)
        except Exception:
            pass


@dataclass
class PrismConfig:
    rag_index_path: Path
    output_dir: Path
    cache_dir: Path
    model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"
    top_k: int = 3
    prompt_version: str = "prism_classroom_v7_fast_text"
    dataset_version: str = "dataset_final_reviewed_v3_2710"
    temperature_no_dataset: float = 0.35
    temperature_dataset: float = 0.35
    num_predict: int = 850
    num_ctx: int = 4096


def load_scenarios(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        scenarios = json.load(f)
    if not isinstance(scenarios, list):
        raise ValueError("scenarios.json deve conter uma lista de cenários.")
    for scenario in scenarios:
        if "id" not in scenario or "titulo" not in scenario:
            raise ValueError("Cada cenário precisa ter pelo menos id e titulo.")
    return scenarios


def detect_rag_index_mode(path: Path, sample_size: int = 50) -> Dict[str, Any]:
    info = {
        "path": str(path),
        "exists": path.exists(),
        "mode": "missing",
        "sampled_records": 0,
        "records_with_text": 0,
        "has_chunk_text": False,
        "has_text_for_embedding": False,
        "has_text_for_keyword": False,
        "warning": "",
    }
    if not path.exists():
        info["warning"] = "Índice RAG não encontrado."
        return info

    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= sample_size:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            info["sampled_records"] += 1
            has_any_text = False
            for key in ("chunk_text", "text_for_embedding", "text_for_keyword"):
                value = rec.get(key)
                if isinstance(value, str) and value.strip():
                    has_any_text = True
                    info[f"has_{key}"] = True
            if has_any_text:
                info["records_with_text"] += 1

    if info["records_with_text"] > 0:
        info["mode"] = "text_bearing_rag_index"
    else:
        info["mode"] = "metadata_only_sanitized"
        info["warning"] = "Este índice parece conter apenas metadados sanitizados, sem texto documental."
    return info


def scenario_to_user_request(scenario: Dict[str, Any]) -> str:
    """Monta os dados usados como entrada do modelo.

    A função aceita cenários criados livremente na interface pelos alunos.
    """
    points = scenario.get("pontos_de_atencao") or []
    points_text = "\n".join(f"- {p}" for p in points if str(p).strip())

    tarefa = scenario.get("tarefa_principal") or ""
    barreiras = scenario.get("barreiras") or scenario.get("barreiras_acessibilidade") or ""
    aspectos = scenario.get("aspectos_inclusao") or ""
    cuidados = scenario.get("cuidados_estereotipos") or ""

    extra_parts = []
    if tarefa:
        extra_parts.append(f"Tarefa principal:\n{tarefa}")
    if barreiras:
        extra_parts.append(f"Barreiras de acessibilidade ou interação a considerar:\n{barreiras}")
    if aspectos:
        extra_parts.append(f"Aspectos de diversidade, inclusão ou privacidade:\n{aspectos}")
    if cuidados:
        extra_parts.append(f"Cuidados para evitar estereótipos ou reduções indevidas:\n{cuidados}")
    extra_text = "\n\n".join(extra_parts)

    return f"""
Crie uma persona inclusiva e com foco em acessibilidade para apoiar uma equipe de IHC e Engenharia de Software no projeto do seguinte sistema.

Sistema/app:
{scenario.get('titulo', '')}

O que o sistema faz:
{scenario.get('sistema', '')}

Usuário focal:
{scenario.get('usuario_focal', '')}

Situação de uso:
{scenario.get('situacao', '')}

{extra_text}

Pontos de atenção para o projeto:
{points_text}

A persona deve ajudar a equipe a pensar em objetivos, tarefas, necessidades, barreiras de interação, acessibilidade, privacidade, linguagem inclusiva, oportunidades de design e possíveis requisitos de IHC.

Não reduza a pessoa à identidade LGBTQIA+, deficiência, idade, discriminação ou sofrimento. Mostre contexto, agência, objetivos, estratégias, redes de apoio e necessidades concretas de interação.
""".strip()

def cache_key(scenario: Dict[str, Any], config: PrismConfig, setting: str) -> str:
    payload = {
        "scenario_id": scenario["id"],
        "setting": setting,
        "model": config.model,
        "prompt_version": config.prompt_version,
        "dataset_version": config.dataset_version,
        "top_k": config.top_k,
        "num_predict": config.num_predict,
        "request_hash": hashlib.sha256(scenario_to_user_request(scenario).encode("utf-8")).hexdigest(),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def sanitize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        return {"raw_output": str(payload)}
    cleaned = json.loads(json.dumps(payload, ensure_ascii=False))
    for key in [
        "evidence_trace", "retrieved", "retrieved_documents", "anchors", "raw_context",
        "chunk_text", "uncertain_points", "prompt_strategy"
    ]:
        cleaned.pop(key, None)
    if isinstance(cleaned.get("persona"), dict):
        for key in ["evidence_trace", "retrieved", "anchors", "raw_context", "chunk_text"]:
            cleaned["persona"].pop(key, None)
    return cleaned


@lru_cache(maxsize=4)
def _cached_records(rag_index_path_str: str) -> List[Dict[str, Any]]:
    return load_jsonl(Path(rag_index_path_str))


@lru_cache(maxsize=4)
def _cached_index(rag_index_path_str: str) -> SimpleRAGIndex:
    return SimpleRAGIndex(_cached_records(rag_index_path_str))


def _truncate(text: str, max_chars: int = 900) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


def _json_schema_instruction() -> str:
    return """
Retorne APENAS JSON válido, sem markdown, no formato:
{
  "title": "",
  "persona": {
    "nome_ficticio": "",
    "idade_aproximada": "",
    "identidade_contexto": "",
    "ocupacao_contexto": "",
    "local_contexto": "",
    "biografia": "",
    "objetivos": [""],
    "necessidades": [""],
    "dores_barreiras": [""],
    "redes_apoio": [""],
    "estrategias_enfrentamento": [""],
    "comportamentos_digitais": [""],
    "sensibilidades_inclusao": [""],
    "oportunidades_para_design": [""]
  }
}
""".strip()


def build_direct_prompt(user_request: str, setting: str, evidence_text: str = "") -> str:
    evidence_section = ""
    if evidence_text.strip():
        evidence_section = f"""
Evidências documentais recuperadas do dataset:
{evidence_text}

Use as evidências apenas como apoio contextual. Não cite documentos, não copie trechos longos e não diga que usou dataset.
""".strip()
    else:
        evidence_section = "Não use dataset documental. Gere a persona apenas a partir do cenário e de conhecimento geral, com inferências prudentes."

    return f"""
Você é um assistente de IHC, acessibilidade e engenharia de requisitos.

Gere UMA persona inclusiva em português do Brasil para apoiar uma equipe de desenvolvimento de software.

CENÁRIO
{user_request}

CONTEXTO DE GERAÇÃO
{evidence_section}

REGRAS
- A persona deve ajudar a pensar no sistema, nas tarefas, nas barreiras de interação, na acessibilidade, na inclusão e em requisitos de IHC.
- Não reduza a pessoa à identidade LGBTQIA+, deficiência, idade, discriminação ou sofrimento.
- Evite estereótipos, caricaturas e detalhes biográficos sem utilidade para o projeto.
- Não invente cidade, renda exata, religião, eventos traumáticos ou histórico familiar detalhado.
- Seja objetivo. Escreva de forma clara para estudantes de graduação.

FORMATO DA RESPOSTA
Nome fictício:
Idade aproximada:
Contexto:
Objetivos no sistema:
- 
Tarefas principais:
- 
Necessidades:
- 
Barreiras de interação, acessibilidade e inclusão:
- 
Estratégias, recursos ou rede de apoio:
- 
Oportunidades para design e requisitos de IHC:
- 
Citação representativa:
""".strip()

def call_ollama_text(model: str, prompt: str, base_url: str, temperature: float, config: PrismConfig) -> str:
    """Chama o Ollama e retorna texto livre.

    Esta versão evita forçar JSON, porque em alguns Macs isso deixou a geração
    mais lenta ou frágil. Para a atividade, o PRISM precisa entregar texto
    limpo para leitura e download.
    """
    url = base_url.rstrip("/") + "/api/generate"
    timeout = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "480"))
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", str(config.num_predict))),
            "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", str(config.num_ctx))),
        },
    }
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            f"Ollama demorou mais que {timeout}s para responder. Verifique se o modelo qwen2.5:3b foi baixado ou tente novamente."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"Não foi possível conectar ao Ollama em {base_url}. Abra o app do Ollama ou execute `ollama serve`."
        ) from exc
    data = response.json()
    if "response" not in data:
        raise ValueError(f"Resposta inesperada do Ollama: {data}")
    text = str(data["response"]).strip()
    if not text:
        raise ValueError("Ollama respondeu, mas a resposta veio vazia.")
    return text



def retrieve_evidence(user_request: str, scenario: Dict[str, Any], config: PrismConfig) -> Tuple[List[Any], Dict[str, Any]]:
    if not config.rag_index_path.exists():
        raise FileNotFoundError(
            f"Arquivo de índice RAG não encontrado: {config.rag_index_path}. Coloque data/rag_index_ready_v3.jsonl na pasta do PRISM."
        )
    records = _cached_records(str(config.rag_index_path))
    if not records:
        raise ValueError("O índice RAG está vazio.")
    scenario_filters = scenario.get("filters") or {}
    filters = infer_filters(
        user_request=user_request,
        group=scenario_filters.get("group"),
        domain=scenario_filters.get("domain"),
        tema=scenario_filters.get("tema"),
        subtema=scenario_filters.get("subtema"),
        publico_etario=scenario_filters.get("publico_etario"),
    )
    index = _cached_index(str(config.rag_index_path))
    retrieved = index.search(user_request, k=config.top_k, filters=filters)
    return retrieved, filters


def generate_no_dataset(user_request: str, config: PrismConfig, progress_callback: ProgressCallback = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    _progress(progress_callback, "Chamando o modelo para gerar a persona sem dataset...", 0.22)
    prompt = build_direct_prompt(user_request, setting="no_dataset_baseline")
    raw = call_ollama_text(
        model=config.model,
        prompt=prompt,
        base_url=config.ollama_base_url,
        temperature=config.temperature_no_dataset,
        config=config,
    )
    persona = {"raw_output": raw}
    context = {"persona_raw": raw, "setting": "no_dataset_baseline", "generation_mode": "direct_fast_text"}
    _progress(progress_callback, "Persona sem dataset concluída.", 0.46)
    return persona, context


def generate_with_dataset(user_request: str, scenario: Dict[str, Any], config: PrismConfig, progress_callback: ProgressCallback = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    _progress(progress_callback, "Carregando e buscando evidências do dataset...", 0.54)
    retrieved, filters = retrieve_evidence(user_request, scenario, config)
    if not retrieved:
        evidence_text = "Nenhuma evidência textual foi recuperada com pontuação positiva para este cenário."
    else:
        blocks = []
        for idx, item in enumerate(retrieved, start=1):
            blocks.append(
                f"Evidência {idx}: grupo={item.group_focal_primary}; domínio={item.domain_primary}; tema={item.tema_controlado}; texto={_truncate(item.chunk_text, 450)}"
            )
        evidence_text = "\n".join(blocks)

    _progress(progress_callback, "Chamando o modelo para gerar a persona com dataset...", 0.66)
    prompt = build_direct_prompt(user_request, setting="document_grounded", evidence_text=evidence_text)
    raw = call_ollama_text(
        model=config.model,
        prompt=prompt,
        base_url=config.ollama_base_url,
        temperature=config.temperature_dataset,
        config=config,
    )
    persona = {"raw_output": raw}
    context = {
        "persona_raw": raw,
        "setting": "document_grounded",
        "generation_mode": "direct_fast_text",
        "filters": filters,
        "retrieved": [
            {
                "record_id": item.record_id,
                "score": round(item.score, 4),
                "source_doc": item.source_doc,
                "page_start": item.page_start,
                "page_end": item.page_end,
                "group_focal_primary": item.group_focal_primary,
                "domain_primary": item.domain_primary,
                "tema_controlado": item.tema_controlado,
                "subtema_controlado": item.subtema_controlado,
                "publico_etario": item.publico_etario,
                "field_targets": item.field_targets,
                "statement_ids": item.statement_ids,
                "chunk_text": item.chunk_text,
            }
            for item in retrieved
        ],
    }
    _progress(progress_callback, "Persona com dataset concluída.", 0.88)
    return persona, context


def get_or_generate_persona(
    scenario: Dict[str, Any],
    config: PrismConfig,
    setting: str,
    use_cache: bool = True,
    cache_only: bool = False,
    progress_callback: ProgressCallback = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(scenario, config, setting)
    cache_path = config.cache_dir / f"{scenario['id']}__{setting}__{key}.json"
    if use_cache and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        _progress(progress_callback, f"Cache encontrado para {setting}.", 0.25 if setting == "no_dataset_baseline" else 0.62)
        return data["persona"], data.get("private_context", {}), True

    if cache_only:
        raise FileNotFoundError(f"Cache não encontrado para {scenario['titulo']} / {setting}: {cache_path}")

    user_request = scenario_to_user_request(scenario)
    if setting == "no_dataset_baseline":
        persona, private_context = generate_no_dataset(user_request, config, progress_callback=progress_callback)
    elif setting == "document_grounded":
        persona, private_context = generate_with_dataset(user_request, scenario, config, progress_callback=progress_callback)
    else:
        raise ValueError(f"Setting desconhecido: {setting}")

    payload = {
        "scenario_id": scenario["id"],
        "setting": setting,
        "model": config.model,
        "prompt_version": config.prompt_version,
        "dataset_version": config.dataset_version,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "persona": persona,
        "private_context": private_context,
    }
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return persona, private_context, False


def next_package_id(output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = []
    for path in output_dir.glob("PACOTE-*"):
        if path.is_dir():
            m = re.search(r"PACOTE-(\d+)", path.name)
            if m:
                existing.append(int(m.group(1)))
    next_num = (max(existing) + 1) if existing else 1
    return f"PACOTE-{next_num:03d}"


def allocate_package_dir(output_dir: Path, package_id: Optional[str] = None) -> Tuple[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if package_id:
        package_dir = output_dir / package_id
        package_dir.mkdir(parents=True, exist_ok=False)
        return package_id, package_dir

    for _ in range(1000):
        candidate = next_package_id(output_dir)
        package_dir = output_dir / candidate
        try:
            package_dir.mkdir(parents=True, exist_ok=False)
            return candidate, package_dir
        except FileExistsError:
            continue
    suffix = datetime.now().strftime("%Y%m%d%H%M%S")
    candidate = f"PACOTE-{suffix}"
    package_dir = output_dir / candidate
    package_dir.mkdir(parents=True, exist_ok=False)
    return candidate, package_dir


def format_persona_text(payload: Dict[str, Any]) -> str:
    if "raw_output" in payload and not payload.get("persona"):
        return str(payload["raw_output"])

    title = payload.get("title") or ""
    persona = payload.get("persona") if isinstance(payload.get("persona"), dict) else payload

    def list_lines(label: str, values: Any) -> List[str]:
        if not values:
            return []
        if isinstance(values, str):
            values = [values]
        return [f"{label}:"] + [f"- {v}" for v in values if str(v).strip()]

    parts: List[str] = []
    if title:
        parts.append(str(title))

    simple_fields = [
        ("Nome fictício", "nome_ficticio"),
        ("Idade aproximada", "idade_aproximada"),
        ("Identidade e contexto", "identidade_contexto"),
        ("Ocupação/contexto", "ocupacao_contexto"),
        ("Local/contexto", "local_contexto"),
        ("Biografia", "biografia"),
    ]
    for label, key in simple_fields:
        value = persona.get(key)
        if value:
            parts.append(f"{label}: {value}")

    list_fields = [
        ("Objetivos", "objetivos"),
        ("Necessidades", "necessidades"),
        ("Dores e barreiras", "dores_barreiras"),
        ("Redes de apoio", "redes_apoio"),
        ("Estratégias de enfrentamento", "estrategias_enfrentamento"),
        ("Comportamentos digitais", "comportamentos_digitais"),
        ("Sensibilidades de inclusão", "sensibilidades_inclusao"),
        ("Oportunidades para design", "oportunidades_para_design"),
    ]
    for label, key in list_fields:
        lines = list_lines(label, persona.get(key))
        if lines:
            parts.append("\n".join(lines))

    if not parts:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    return "\n\n".join(parts).strip()


def format_scenario_text(scenario: Dict[str, Any]) -> str:
    points = scenario.get("pontos_de_atencao") or []
    points_text = "\n".join(f"- {p}" for p in points if str(p).strip())

    parts = [str(scenario.get('titulo', '')).strip()]
    if scenario.get("sistema"):
        parts.append(f"Sistema/app:\n{scenario.get('sistema', '')}")
    if scenario.get("usuario_focal"):
        parts.append(f"Usuário focal:\n{scenario.get('usuario_focal', '')}")
    if scenario.get("tarefa_principal"):
        parts.append(f"Tarefa principal:\n{scenario.get('tarefa_principal', '')}")
    if scenario.get("situacao"):
        parts.append(f"Situação de uso:\n{scenario.get('situacao', '')}")
    barreiras_text = scenario.get("barreiras") or scenario.get("barreiras_acessibilidade")
    if barreiras_text:
        parts.append(f"Barreiras de acessibilidade ou interação:\n{barreiras_text}")
    if scenario.get("aspectos_inclusao"):
        parts.append(f"Aspectos de diversidade, inclusão ou privacidade:\n{scenario.get('aspectos_inclusao', '')}")
    if scenario.get("cuidados_estereotipos"):
        parts.append(f"Cuidados para evitar estereótipos:\n{scenario.get('cuidados_estereotipos', '')}")
    if points_text:
        parts.append(f"Pontos de atenção:\n{points_text}")
    return "\n\n".join(p for p in parts if p.strip()).strip()

def append_manifest_csv(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "package_id", "scenario_id", "scenario_title", "generated_at", "student_label",
        "origin", "display_order", "model", "prompt_version", "dataset_version", "rag_index_mode",
        "cache_used", "output_dir",
    ]
    exists = csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def build_package(
    scenario: Dict[str, Any],
    config: PrismConfig,
    use_cache: bool = True,
    cache_only: bool = False,
    package_id: Optional[str] = None,
    seed: Optional[int] = None,
    progress_callback: ProgressCallback = None,
) -> Dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _progress(progress_callback, "Preparando geração do pacote...", 0.05)
    package_id, package_dir = allocate_package_dir(config.output_dir, package_id=package_id)
    generated_at = datetime.now().isoformat(timespec="seconds")
    rag_index_info = detect_rag_index_mode(config.rag_index_path)

    _progress(progress_callback, "Iniciando persona sem dataset...", 0.12)
    no_dataset, ctx_no, cache_no = get_or_generate_persona(
        scenario, config, "no_dataset_baseline", use_cache=use_cache, cache_only=cache_only, progress_callback=progress_callback
    )
    _progress(progress_callback, "Iniciando persona com dataset...", 0.50)
    with_dataset, ctx_with, cache_with = get_or_generate_persona(
        scenario, config, "document_grounded", use_cache=use_cache, cache_only=cache_only, progress_callback=progress_callback
    )

    # Para a atividade atual, a saída mostra explicitamente a origem da persona.
    # Mantemos também o campo `origin` no manifesto para facilitar a análise posterior.
    items = [
        {
            "origin": "no_dataset_baseline",
            "student_label": "Persona sem dataset",
            "raw_persona": no_dataset,
            "clean_persona": sanitize_payload(no_dataset),
            "private_context": ctx_no,
            "cache_used": cache_no,
        },
        {
            "origin": "document_grounded",
            "student_label": "Persona com dataset",
            "raw_persona": with_dataset,
            "clean_persona": sanitize_payload(with_dataset),
            "private_context": ctx_with,
            "cache_used": cache_with,
        },
    ]
    for idx, item in enumerate(items, start=1):
        item["display_order"] = idx
        item["text"] = format_persona_text(item["clean_persona"])

    # A saída exibida aos alunos contém apenas as duas personas geradas.
    # O cenário completo continua salvo nos arquivos estruturados e no manifesto privado.
    student_text_parts = []
    for item in items:
        student_text_parts.append(item["student_label"].upper())
        student_text_parts.append(item["text"])
        student_text_parts.append("")
    student_text = "\n".join(student_text_parts).strip() + "\n"

    student_md_parts = []
    for item in items:
        student_md_parts.append(f"## {item['student_label']}")
        student_md_parts.append(item["text"])
        student_md_parts.append("")
    student_md = "\n".join(student_md_parts).strip() + "\n"

    clean_payload = {
        "package_id": package_id,
        "scenario": scenario,
        "generated_at": generated_at,
        "displayed_personas": [
            {
                "student_label": item["student_label"],
                "display_order": item["display_order"],
                "text": item["text"],
                "clean_persona": item["clean_persona"],
            }
            for item in items
        ],
    }
    private_manifest = {
        "package_id": package_id,
        "scenario_id": scenario["id"],
        "scenario_title": scenario.get("titulo"),
        "generated_at": generated_at,
        "model": config.model,
        "ollama_base_url": config.ollama_base_url,
        "prompt_version": config.prompt_version,
        "dataset_version": config.dataset_version,
        "top_k": config.top_k,
        "rag_index_path": str(config.rag_index_path),
        "rag_index_mode": rag_index_info.get("mode"),
        "display_mapping": [
            {
                "student_label": item["student_label"],
                "origin": item["origin"],
                "display_order": item["display_order"],
                "cache_used": item["cache_used"],
                "private_context": item["private_context"],
            }
            for item in items
        ],
    }

    (package_dir / "personas_geradas.txt").write_text(student_text, encoding="utf-8")
    (package_dir / "personas_geradas.md").write_text(student_md, encoding="utf-8")
    save_json(package_dir / "personas_limpas.json", clean_payload)
    save_json(package_dir / "manifesto_privado.json", private_manifest)

    manifest_rows = [
        {
            "package_id": package_id,
            "scenario_id": scenario["id"],
            "scenario_title": scenario.get("titulo"),
            "generated_at": generated_at,
            "student_label": item["student_label"],
            "origin": item["origin"],
            "display_order": item["display_order"],
            "model": config.model,
            "prompt_version": config.prompt_version,
            "dataset_version": config.dataset_version,
            "rag_index_mode": rag_index_info.get("mode"),
            "cache_used": item["cache_used"],
            "output_dir": str(package_dir),
        }
        for item in items
    ]
    append_manifest_csv(config.output_dir / "manifest_all_packages.csv", manifest_rows)

    _progress(progress_callback, "Pacote salvo com sucesso.", 0.96)
    return {
        "package_id": package_id,
        "package_dir": str(package_dir),
        "student_text": student_text,
        "manifest": private_manifest,
        "clean_payload": clean_payload,
    }
