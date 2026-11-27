"""CLI RAG P4 : question française et image locale optionnelle."""
import argparse
from pathlib import Path
import json
import sys

from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.rag.schemas import RAGOptions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--access-group", action="append", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--document-id")
    parser.add_argument("--mode", choices=["multimodal", "text_only"], default="multimodal")
    parser.add_argument("--max-images", type=int, default=1)
    parser.add_argument("--max-image-side", type=int, default=512)
    parser.add_argument("--rrf-k", type=int, default=60)
    for flag, default in [("text-candidates",5),("table-candidates",3),("visual-candidates",3),("image-candidates",3),("max-evidence",5),("max-context-chars",7200),("num-ctx",4096),("num-predict",640),("request-timeout-seconds",180)]:
        parser.add_argument("--" + flag, type=int, default=default)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--output", type=Path, help="Enregistrer aussi le résultat JSON localement.")
    args = parser.parse_args()
    try:
        options = RAGOptions(max_images=args.max_images, max_image_side=args.max_image_side, rrf_k=args.rrf_k,
                             **{name:getattr(args,name) for name in ["text_candidates","table_candidates","visual_candidates","image_candidates","max_evidence","max_context_chars","num_ctx","num_predict","request_timeout_seconds"]})
        result = MultimodalRAG(options).ask(args.question, args.access_group, image_path=args.image,
                                            document_id=args.document_id, mode=args.mode)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        display = result if args.diagnostics else {
            **result["response"], "retrieved_evidence_ids": result["diagnostics"].get("retrieved_evidence_ids", []),
            "execution_seconds": result["diagnostics"]["total_seconds"],
        }
        print(json.dumps(display,ensure_ascii=True,indent=2))
        return 0
    except Exception as exc:
        print(f"RAG impossible ({type(exc).__name__}).",file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
