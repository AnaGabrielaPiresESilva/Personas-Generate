from __future__ import annotations

import argparse
from pathlib import Path

from prism_engine import PrismConfig, get_or_generate_persona, load_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description="Pré-gera cache de personas para todos os cenários do PRISM.")
    parser.add_argument("--scenarios", default="scenarios.json")
    parser.add_argument("--rag-index", default="data/rag_index_ready_v3.jsonl")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model", default="qwen2.5:7b-instruct")
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    config = PrismConfig(
        rag_index_path=Path(args.rag_index),
        output_dir=Path(args.output_dir),
        cache_dir=Path(args.cache_dir),
        model=args.model,
        ollama_base_url=args.ollama_base_url,
        top_k=args.top_k,
        prompt_version="prism_classroom_v4",
        dataset_version="dataset_final_reviewed_v3_2710",
    )
    scenarios = load_scenarios(Path(args.scenarios))
    for scenario in scenarios:
        print(f"\nCenário: {scenario['titulo']}")
        for setting in ["no_dataset_baseline", "document_grounded"]:
            print(f"  Gerando cache: {setting}...")
            _, _, cache_used = get_or_generate_persona(
                scenario=scenario,
                config=config,
                setting=setting,
                use_cache=True,
                cache_only=False,
            )
            print("  OK" + (" (já estava em cache)" if cache_used else ""))


if __name__ == "__main__":
    main()
