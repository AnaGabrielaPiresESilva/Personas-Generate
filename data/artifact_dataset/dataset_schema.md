# Dataset schema

The dataset is a structured document-based evidence base used to support inclusive persona generation with RAG.

## Main fields in dataset records

- `record_id`: unique record identifier.
- `layer`: dataset layer, such as seed/manual or silver/reviewed.
- `source_layer`: source layer from which the record originated.
- `review_status`: review decision for the record.
- `keep_for_rag`: whether the record was kept for retrieval.
- `decision_source`: source of the keep/reject decision.
- `source_doc`: source document name.
- `arquivo_pdf`: original PDF/file name when available.
- `page_start`, `page_end`: page range associated with the evidence.
- `group_focal_primary`: primary focal group, e.g., `LGBTI+_geral`, `T`, `G`, `L`, `B`.
- `domain_primary`: primary domain, when applicable.
- `tema_controlado`: controlled theme.
- `subtema_controlado`: controlled subtheme.
- `publico_etario`: age/life-cycle category, when applicable.
- `field_targets`: persona fields for which the record may be useful.
- `statement_ids`: identifiers of statement categories.
- `rag_utility_score`: retrieval utility score when available.
- `grounding_strength`: estimated grounding strength when available.
- `llm_model`: model used in automatic generation when applicable.
- `signals`: auxiliary content signals.

## Sanitization

The public/supplementary metadata files remove long text fields such as `chunk_text`, `text_for_embedding`, and `text_for_keyword` to reduce copyright and sensitivity risks. The full original documentary corpus is not included in this artifact package.
