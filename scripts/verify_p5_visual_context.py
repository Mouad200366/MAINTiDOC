"""Essai contrôlé : mêmes preuves déjà récupérées, crop original plus détaillé ; pas de réindexation."""
from hashlib import sha256
import json
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.agents.clients import BudgetedOllamaClient
from maintidoc.agents.evidence import EvidenceGate
from maintidoc.agents.pipeline import context_audit,generation_audit
from maintidoc.agents.policy import RequestBudget
from maintidoc.indexing.embeddings import load_registry
from maintidoc.rag.context import build_context
from maintidoc.rag.generation import GeneratorSession
from maintidoc.rag.repository import EvidenceRepository
from maintidoc.rag.schemas import RAGOptions
from p5_checkpoint import checkpoint


def main():
    evaluation=json.loads((ROOT/'results/p5_evaluation.json').read_text(encoding='utf-8'))
    case=next(r for r in evaluation['scenarios'] if r['id']=='figure1')
    registry=load_registry();options=RAGOptions(max_image_side=768)
    ids=case['result']['diagnostics']['context']['selected_evidence_ids']
    budget=RequestBudget()
    repository=EvidenceRepository(registry)
    evidence=repository.hydrate(ids,['academic-demo'])
    context=build_context(case['question'],[{'evidence_id':eid} for eid in ids],evidence,options,asset_loader=repository.asset)
    gate=EvidenceGate();context=gate.filter_context(context)
    session=GeneratorSession(registry,options,client=BudgetedOllamaClient(budget,purpose='visual_context_followup'))
    try:response,generation=session.generate(context,['academic-demo'])
    finally:session.close()
    response,policy=gate.filter_response(response)
    result={'kind':'controlled_followup_not_full_agent_rerun','question':case['question'],'reuse_measured_agent_sources':True,'same_evidence_ids':ids,'options':options.model_dump(),'context':context_audit(context),'response':response.model_dump(),'generation':generation_audit(generation),'security':gate.public(),'output_policy':policy,'budget':budget.public(),'limit':'Selected authorized sources rehydrated and context rebuilt; image and text budgeting may both differ. Not a pure resolution ablation. No expected answer enters prompt.','semantic_review':'pending'}
    (ROOT/'results/p5_figure1_followup.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('figure1-context-followup','Essai réel à 768 px maximum avec les preuves déjà récupérées, sans recalcul des embeddings ; résultat conservé.',files=['scripts/verify_p5_visual_context.py','results/p5_figure1_followup.json'],tests={'status':response.status,'model_calls':generation['model_calls'],'images':len(context.images)})
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':main()
