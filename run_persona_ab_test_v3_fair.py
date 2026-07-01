from __future__ import annotations

import argparse
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: requests. Install with `pip install requests`."
    ) from exc


STOPWORDS_PT = {
    "a", "o", "e", "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas",
    "para", "por", "com", "sem", "um", "uma", "uns", "umas", "que", "se", "ao", "aos",
    "à", "às", "como", "mais", "menos", "ou", "ser", "ter", "já", "muito", "muita",
    "sobre", "entre", "pela", "pelo", "pelas", "pelos", "até", "também", "sua", "seu",
    "suas", "seus", "ele", "ela", "eles", "elas", "isso", "essa", "esse", "essas", "esses",
    "num", "numa", "nuns", "numas", "depois", "antes", "quando", "onde", "qual", "quais",
    "porque", "pois", "lhe", "dela", "dele", "delas", "deles", "the", "and", "of", "to",
    "in", "for", "on", "with", "is", "are", "be", "or", "an", "as", "at", "by", "from",
}

GROUP_SYNONYMS = {
    "lésbica": ["L", "lesbica", "lesbicas", "mulher lesbica", "mulheres lesbicas"],
    "gay": ["G", "gay", "gays", "homem gay", "homens gays"],
    "bissexual": ["B", "bissexual", "bissexuais", "bi", "bisexual"],
    "trans": [
        "T", "trans", "pessoa trans", "pessoas trans", "travesti", "travestis",
        "mulher trans", "mulheres trans", "mulher transexual", "homem trans", "homens trans",
        "transmasculinidade", "transfeminilidade",
    ],
    "lgbt": ["LGBTI+_geral", "lgbt", "lgbti", "lgbtqia", "lgbtqia+", "diversidade sexual", "diversidade de genero"],
}


@dataclass
class RetrievedChunk:
    record_id: str
    score: float
    chunk_text: str
    source_doc: Optional[str]
    page_start: Optional[int]
    page_end: Optional[int]
    group_focal_primary: Optional[str]
    domain_primary: Optional[str]
    tema_controlado: Optional[str]
    subtema_controlado: Optional[str]
    publico_etario: Optional[str]
    field_targets: List[str]
    statement_ids: List[str]
    metadata: Dict[str, Any]
    raw: Dict[str, Any]


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).strip().lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def tokenize(text: str) -> List[str]:
    text = normalize_text(text)
    text = re.sub(r"[^\w\s+\-]", " ", text, flags=re.UNICODE)
    tokens = re.findall(r"[\w+\-]+", text, flags=re.UNICODE)
    return [tok for tok in tokens if tok not in STOPWORDS_PT and len(tok) > 1]


def infer_group_from_text(text: str) -> Optional[str]:
    norm = normalize_text(text)
    patterns = [
        (r"\blesb", "L"),
        (r"\bgay\b|homem gay|homens gays", "G"),
        (r"bissex|\bbi\b", "B"),
        (r"travesti|mulher trans|homem trans|transmasc|transfem|\btrans\b", "T"),
        (r"lgbt|lgbti|lgbtqia", "LGBTI+_geral"),
    ]
    for pattern, label in patterns:
        if re.search(pattern, norm):
            return label
    return None


def expand_query(query: str, filters: Dict[str, str]) -> str:
    parts = [query]
    group = filters.get("group")
    if group:
        norm = normalize_text(group)
        for _, values in GROUP_SYNONYMS.items():
            if any(normalize_text(v) == norm for v in values):
                parts.extend(values)
                break
    for key in ("trans_recorte", "domain", "tema", "subtema", "publico_etario"):
        value = filters.get(key)
        if value:
            parts.append(value)
            parts.append(value.replace("_", " "))
    return " | ".join(parts)


def build_metadata_only_context(record: Dict[str, Any]) -> str:
    """Cria uma pista temática quando o índice público está sanitizado e não tem chunk_text.

    Observação metodológica: isso NÃO substitui o índice RAG completo com texto documental.
    Serve apenas para permitir testes/interface quando só há metadados sanitizados.
    """
    persona_axes = record.get("persona_axes") or {}
    metadata = record.get("metadata") or {}
    fields = {
        "grupo_focal": persona_axes.get("group_focal_primary"),
        "dominio": persona_axes.get("domain_primary"),
        "tema": persona_axes.get("tema_controlado"),
        "subtema": persona_axes.get("subtema_controlado"),
        "publico_etario": persona_axes.get("publico_etario"),
        "field_targets": persona_axes.get("field_targets"),
        "statement_ids": persona_axes.get("statement_ids"),
        "documento_fonte": metadata.get("source_doc"),
        "pagina_inicial": metadata.get("page_start"),
        "pagina_final": metadata.get("page_end"),
    }
    parts = []
    for key, value in fields.items():
        if value not in (None, "", [], {}):
            parts.append(f"{key}: {value}")
    if not parts:
        return ""
    return (
        "Metadado sanitizado do dataset documental. "
        "Use apenas como pista temática e NÃO como citação textual de evidência: "
        + "; ".join(parts)
    )


def to_retrieved_chunk(record: Dict[str, Any], score: float) -> RetrievedChunk:
    persona_axes = record.get("persona_axes") or {}
    metadata = record.get("metadata") or {}
    chunk_text = str(record.get("chunk_text") or "")
    if not chunk_text.strip():
        chunk_text = build_metadata_only_context(record)
    return RetrievedChunk(
        record_id=str(record.get("id") or record.get("record_id") or metadata.get("chunk_id") or "unknown"),
        score=score,
        chunk_text=chunk_text,
        source_doc=metadata.get("source_doc"),
        page_start=metadata.get("page_start"),
        page_end=metadata.get("page_end"),
        group_focal_primary=persona_axes.get("group_focal_primary"),
        domain_primary=persona_axes.get("domain_primary"),
        tema_controlado=persona_axes.get("tema_controlado"),
        subtema_controlado=persona_axes.get("subtema_controlado"),
        publico_etario=persona_axes.get("publico_etario"),
        field_targets=list(persona_axes.get("field_targets") or []),
        statement_ids=list(persona_axes.get("statement_ids") or []),
        metadata=metadata,
        raw=record,
    )


class SimpleRAGIndex:
    def __init__(self, records: List[Dict[str, Any]]) -> None:
        self.records = records
        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.avg_len = 0.0
        self._token_cache: List[List[str]] = []
        self._build()

    def _build(self) -> None:
        total_len = 0
        for record in self.records:
            text = self._record_search_text(record)
            tokens = tokenize(text)
            self._token_cache.append(tokens)
            total_len += len(tokens)
            for token in set(tokens):
                self.doc_freq[token] += 1
        self.avg_len = total_len / max(len(self.records), 1)

    @staticmethod
    def _record_search_text(record: Dict[str, Any]) -> str:
        parts: List[str] = []
        for key in ("text_for_embedding", "text_for_keyword", "chunk_text"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value)

        persona_axes = record.get("persona_axes") or {}
        metadata = record.get("metadata") or {}

        for value in (
            persona_axes.get("group_focal_primary"),
            persona_axes.get("trans_recorte"),
            persona_axes.get("domain_primary"),
            persona_axes.get("tema_controlado"),
            persona_axes.get("subtema_controlado"),
            persona_axes.get("publico_etario"),
            metadata.get("source_doc"),
        ):
            if value:
                parts.append(str(value))

        for key in ("query_tags", "synonym_terms"):
            value = record.get(key)
            if isinstance(value, list):
                parts.extend(str(v) for v in value if v)

        return " | ".join(parts)

    @staticmethod
    def _passes_filters(record: Dict[str, Any], filters: Dict[str, str]) -> bool:
        if not filters:
            return True

        persona_axes = record.get("persona_axes") or {}
        metadata = record.get("metadata") or {}

        mapping = {
            "group": persona_axes.get("group_focal_primary"),
            "trans_recorte": persona_axes.get("trans_recorte"),
            "domain": persona_axes.get("domain_primary"),
            "tema": persona_axes.get("tema_controlado"),
            "subtema": persona_axes.get("subtema_controlado"),
            "publico_etario": persona_axes.get("publico_etario"),
            "layer": metadata.get("layer"),
        }

        for key, expected in filters.items():
            if not expected:
                continue
            current = mapping.get(key)
            if not current:
                return False
            if normalize_text(str(current)) != normalize_text(str(expected)):
                return False
        return True

    @staticmethod
    def _soft_boost(record: Dict[str, Any], filters: Dict[str, str]) -> float:
        persona_axes = record.get("persona_axes") or {}
        boost = 1.0

        mappings = {
            "group": ("group_focal_primary", 1.25),
            "trans_recorte": ("trans_recorte", 1.35),
            "domain": ("domain_primary", 1.15),
            "tema": ("tema_controlado", 1.20),
            "subtema": ("subtema_controlado", 1.20),
        }

        for key, (axis_key, factor) in mappings.items():
            expected = filters.get(key)
            current = persona_axes.get(axis_key)
            if expected and current and normalize_text(str(current)) == normalize_text(str(expected)):
                boost *= factor

        return boost

    def search(self, query: str, k: int = 8, filters: Optional[Dict[str, str]] = None) -> List[RetrievedChunk]:
        filters = filters or {}
        query_tokens = tokenize(expand_query(query, filters))
        if not query_tokens:
            return []

        results: List[RetrievedChunk] = []
        n_docs = max(len(self.records), 1)
        k1 = 1.5
        b = 0.75

        for record, doc_tokens in zip(self.records, self._token_cache):
            if not self._passes_filters(record, filters):
                continue

            tf = Counter(doc_tokens)
            doc_len = len(doc_tokens) or 1
            score = 0.0
            for token in query_tokens:
                if token not in tf:
                    continue
                df = self.doc_freq.get(token, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                numerator = tf[token] * (k1 + 1)
                denominator = tf[token] + k1 * (1 - b + b * (doc_len / max(self.avg_len, 1.0)))
                score += idf * (numerator / max(denominator, 1e-9))

            if score <= 0:
                continue

            boost = self._soft_boost(record, filters)
            final_score = score * boost
            results.append(to_retrieved_chunk(record, final_score))

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:k]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no} in {path}") from exc
    return rows


def call_ollama(model: str, prompt: str, base_url: str, temperature: float = 0.4) -> str:
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    timeout = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "600"))
    try:
        response = requests.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise TimeoutError(
            f"Ollama demorou mais que {timeout}s para responder. "
            "Tente usar cache, reduzir top-k, conferir se o modelo já foi baixado ou aumentar OLLAMA_REQUEST_TIMEOUT."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"Não foi possível conectar ao Ollama em {base_url}. "
            "Abra o app do Ollama ou execute `ollama serve` no terminal."
        ) from exc
    data = response.json()
    if "response" not in data:
        raise ValueError(f"Unexpected Ollama response: {data}")
    return str(data["response"]).strip()


def build_anchors_prompt_a(user_request: str) -> str:
    return f"""
Você é um assistente de pesquisa em UX, design inclusivo e engenharia de requisitos.

Sua tarefa é analisar apenas a solicitação do usuário para construir uma base estruturada de grounding para uma persona inclusiva.

Solicitação do usuário:
{user_request}

Regras críticas:
- Não reduza a pessoa à dor, discriminação ou violência.
- Preserve dignidade, agência, contexto cotidiano e complexidade humana.
- Diferencie o que é diretamente pedido do que é inferência plausível.
- Quando não houver sustentação, registre isso em `unsupported_do_not_assume`.
- Priorize também redes de apoio, estratégias de enfrentamento e necessidades de design quando forem plausíveis.
- Não invente cidade específica, religião, renda exata, número de filhos, profissão muito específica ou eventos biográficos muito detalhados como fatos certos.

Retorne APENAS JSON no formato:
{{
  "persona_anchors": {{
    "supported_facts": [""],
    "plausible_inferences": [""],
    "unsupported_do_not_assume": [""],
    "design_relevant_needs": [""],
    "inclusion_cautions": [""],
    "evidence_trace": []
  }}
}}
""".strip()


def build_anchors_prompt_b(user_request: str, retrieved_chunks: List[RetrievedChunk]) -> str:
    context_blocks: List[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            json.dumps(
                {
                    "idx": idx,
                    "record_id": chunk.record_id,
                    "source_doc": chunk.source_doc,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "group_focal_primary": chunk.group_focal_primary,
                    "domain_primary": chunk.domain_primary,
                    "tema_controlado": chunk.tema_controlado,
                    "subtema_controlado": chunk.subtema_controlado,
                    "publico_etario": chunk.publico_etario,
                    "field_targets": chunk.field_targets,
                    "statement_ids": chunk.statement_ids,
                    "chunk_text": chunk.chunk_text,
                },
                ensure_ascii=False,
            )
        )

    joined_context = "\n".join(context_blocks)

    return f"""
Você é um assistente de pesquisa em UX, design inclusivo e engenharia de requisitos.

Sua tarefa é analisar a solicitação do usuário e as evidências recuperadas do dataset para construir uma base estruturada de grounding para uma persona inclusiva.

Solicitação do usuário:
{user_request}

Evidências recuperadas:
{joined_context}

Regras críticas:
- Não reduza a pessoa à dor, discriminação ou violência.
- Preserve dignidade, agência, contexto cotidiano e complexidade humana.
- Diferencie o que está claramente sustentado do que é apenas inferência plausível.
- Quando não houver sustentação, registre isso em `unsupported_do_not_assume`.
- Priorize também redes de apoio, estratégias de enfrentamento e necessidades de design, quando houver base para isso.
- Não invente cidade específica, religião, renda exata, número de filhos, profissão muito específica ou eventos biográficos muito detalhados como fatos certos.

Retorne APENAS JSON no formato:
{{
  "persona_anchors": {{
    "supported_facts": [""],
    "plausible_inferences": [""],
    "unsupported_do_not_assume": [""],
    "design_relevant_needs": [""],
    "inclusion_cautions": [""],
    "evidence_trace": [
      {{
        "record_id": "",
        "source_doc": "",
        "page_start": 0,
        "page_end": 0,
        "supports": ""
      }}
    ]
  }}
}}
""".strip()


def build_persona_prompt_from_anchors(user_request: str, anchors: Dict[str, Any], variant: str) -> str:
    anchors_json = json.dumps(anchors, ensure_ascii=False, indent=2)
    return f"""
Você é um assistente de pesquisa em UX, design inclusivo e engenharia de requisitos.

Sua tarefa é criar UMA persona inclusiva, humana e útil para design e elicitação de requisitos com base na solicitação do usuário e nos persona_anchors abaixo.

Solicitação do usuário:
{user_request}

Persona anchors:
{anchors_json}

Princípios obrigatórios:
- Não reduza a pessoa à dor, discriminação ou violência.
- Preserve dignidade, agência, contexto cotidiano e complexidade humana.
- Use `supported_facts` como base principal.
- Use `plausible_inferences` com moderação.
- Nunca contradiga `unsupported_do_not_assume`.
- Equilibre barreiras com objetivos, contexto de vida, redes de apoio, estratégias e oportunidades para design.
- Evite caricaturas, essencializações e estereótipos.
- A persona deve soar humana, mas não ficcional demais.
- Não transforme a biografia em uma lista seca de problemas.

Retorne APENAS JSON no formato:
{{
  "title": "",
  "persona": {{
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
    "oportunidades_para_design": [""],
    "citacao_representativa": ""
  }},
  "evidence_trace": [
    {{
      "record_id": "",
      "source_doc": "",
      "page_start": 0,
      "page_end": 0,
      "uso_na_persona": ""
    }}
  ],
  "uncertain_points": [""],
  "prompt_strategy": "two_step_{variant}"
}}
""".strip()


def safe_parse_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {"raw_output": text, "parse_error": True}


def infer_filters(
    user_request: str,
    group: Optional[str],
    domain: Optional[str],
    tema: Optional[str],
    subtema: Optional[str],
    publico_etario: Optional[str],
) -> Dict[str, str]:
    filters: Dict[str, str] = {}

    if group:
        filters["group"] = group
    else:
        inferred_group = infer_group_from_text(user_request)
        if inferred_group:
            filters["group"] = inferred_group

    if domain:
        filters["domain"] = domain
    if tema:
        filters["tema"] = tema
    if subtema:
        filters["subtema"] = subtema
    if publico_etario:
        filters["publico_etario"] = publico_etario

    return filters


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera persona A e B de forma mais justa: ambas em two_step, mudando apenas a presença de evidências no estágio de anchors."
    )
    parser.add_argument("--rag-index", required=True, help="Caminho para rag_index_ready.jsonl")
    parser.add_argument("--user-request", required=True, help="Descrição do cenário/persona desejada")
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"))
    parser.add_argument("--ollama-base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output-dir", default="outputs_persona_ab_fair")
    parser.add_argument("--slug", default="persona_ab_fair_test")
    parser.add_argument("--group", default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--tema", default=None)
    parser.add_argument("--subtema", default=None)
    parser.add_argument("--publico-etario", default=None)
    parser.add_argument("--temperature-anchors-a", type=float, default=0.2)
    parser.add_argument("--temperature-anchors-b", type=float, default=0.2)
    parser.add_argument("--temperature-persona-a", type=float, default=0.45)
    parser.add_argument("--temperature-persona-b", type=float, default=0.45)
    args = parser.parse_args()

    rag_path = Path(args.rag_index)
    if not rag_path.exists():
        raise SystemExit(f"RAG index not found: {rag_path}")

    records = load_jsonl(rag_path)
    if not records:
        raise SystemExit("RAG index is empty.")

    filters = infer_filters(
        user_request=args.user_request,
        group=args.group,
        domain=args.domain,
        tema=args.tema,
        subtema=args.subtema,
        publico_etario=args.publico_etario,
    )

    index = SimpleRAGIndex(records)
    retrieved = index.search(args.user_request, k=args.top_k, filters=filters)

    anchors_prompt_a = build_anchors_prompt_a(args.user_request)
    anchors_a_raw = call_ollama(
        model=args.model,
        prompt=anchors_prompt_a,
        base_url=args.ollama_base_url,
        temperature=args.temperature_anchors_a,
    )
    anchors_a_parsed = safe_parse_json(anchors_a_raw)
    anchors_a = anchors_a_parsed.get("persona_anchors", anchors_a_parsed)

    anchors_prompt_b = build_anchors_prompt_b(args.user_request, retrieved)
    anchors_b_raw = call_ollama(
        model=args.model,
        prompt=anchors_prompt_b,
        base_url=args.ollama_base_url,
        temperature=args.temperature_anchors_b,
    )
    anchors_b_parsed = safe_parse_json(anchors_b_raw)
    anchors_b = anchors_b_parsed.get("persona_anchors", anchors_b_parsed)

    prompt_a = build_persona_prompt_from_anchors(args.user_request, anchors_a, "A")
    persona_a_raw = call_ollama(
        model=args.model,
        prompt=prompt_a,
        base_url=args.ollama_base_url,
        temperature=args.temperature_persona_a,
    )
    persona_a = safe_parse_json(persona_a_raw)

    prompt_b = build_persona_prompt_from_anchors(args.user_request, anchors_b, "B")
    persona_b_raw = call_ollama(
        model=args.model,
        prompt=prompt_b,
        base_url=args.ollama_base_url,
        temperature=args.temperature_persona_b,
    )
    persona_b = safe_parse_json(persona_b_raw)

    context_payload = {
        "user_request": args.user_request,
        "filters": filters,
        "top_k": args.top_k,
        "prompt_strategy": "two_step_both",
        "anchors_A": anchors_a,
        "anchors_B": anchors_b,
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

    outdir = Path(args.output_dir)
    save_json(outdir / f"{args.slug}_persona_A.json", persona_a)
    save_json(outdir / f"{args.slug}_persona_B.json", persona_b)
    save_json(outdir / f"{args.slug}_context.json", context_payload)
    save_json(
        outdir / f"{args.slug}_run_manifest.json",
        {
            "model": args.model,
            "ollama_base_url": args.ollama_base_url,
            "rag_index": str(rag_path),
            "filters": filters,
            "top_k": args.top_k,
            "prompt_strategy": "two_step_both",
            "outputs": {
                "persona_A": str(outdir / f"{args.slug}_persona_A.json"),
                "persona_B": str(outdir / f"{args.slug}_persona_B.json"),
                "context": str(outdir / f"{args.slug}_context.json"),
            },
        },
    )

    print("Run completed successfully.")
    print(f"Persona A: {outdir / f'{args.slug}_persona_A.json'}")
    print(f"Persona B: {outdir / f'{args.slug}_persona_B.json'}")
    print(f"Context:   {outdir / f'{args.slug}_context.json'}")


if __name__ == "__main__":
    try:
        main()
    except requests.HTTPError as exc:
        response_text = exc.response.text if exc.response is not None else ""
        raise SystemExit(f"HTTP error calling Ollama: {exc}\n{response_text}") from exc
    except requests.RequestException as exc:
        raise SystemExit(f"Failed to call Ollama: {exc}") from exc