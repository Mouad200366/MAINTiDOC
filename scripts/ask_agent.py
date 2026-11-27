"""CLI P5 : sélection native LangChain, outils de recherche puis réponse documentaire P4."""
import argparse
from pathlib import Path
import json
import sys
from maintidoc.agents.pipeline import AgenticRAG
from maintidoc.agents.policy import AgentLimits
from maintidoc.rag.schemas import RAGOptions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question')
    parser.add_argument('--access-group',action='append',required=True)
    parser.add_argument('--document-id',action='append')
    parser.add_argument('--image',type=Path)
    parser.add_argument('--budget-seconds',type=float,default=60)
    parser.add_argument('--max-tool-calls',type=int,default=4)
    parser.add_argument('--max-model-calls',type=int,default=6)
    parser.add_argument('--max-image-side',type=int,default=512)
    parser.add_argument('--max-images',type=int,default=1)
    parser.add_argument('--diagnostics',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        engine=AgenticRAG(options=RAGOptions(max_images=args.max_images,max_image_side=args.max_image_side),limits=AgentLimits(max_tool_calls=args.max_tool_calls,max_model_calls=args.max_model_calls,processing_seconds=args.budget_seconds))
        result=engine.ask(args.question,args.access_group,document_ids=args.document_id,image_path=args.image)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        display=result if args.diagnostics else {**result['response'],'selected_tools':result['diagnostics'].get('planner',{}).get('selected_tools',[]),'tool_outcomes':[{key:t.get(key) for key in ['order','tool','outcome','wall_seconds']} for t in result['diagnostics']['tools']],'execution_seconds':result['diagnostics']['total_seconds'],'budget':result['diagnostics']['budget']}
        print(json.dumps(display,ensure_ascii=True,indent=2))
        return 0
    except Exception as exc:
        print('Agent indisponible ('+type(exc).__name__+').',file=sys.stderr)
        return 1


if __name__=='__main__':raise SystemExit(main())
