"""Revalidation hors inference des reponses conservees avec les controles finaux."""
import json
from pathlib import Path
from hashlib import sha256
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.ui.service import UIService
from maintidoc.rag.context import ContextPack
from maintidoc.rag.schemas import AnswerDraft
from maintidoc.rag.generation import resolve_citations
from maintidoc.rag.grounding import quote_error
from maintidoc.rag.repository import EvidenceRepository
from p7_checkpoint import checkpoint


def main():
    cases=json.loads((ROOT/'results/p7_evaluation.json').read_text(encoding='utf-8'))['cases']
    service=UIService();repository=EvidenceRepository(service.registry,service.store);results={}
    for key,row in cases.items():
        response=row['response'];info=row['diagnostics'].get('context',{})
        ids=info.get('selected_evidence_ids',[]);bindings=repository.hydrate(ids,['academic-demo']) if ids else {}
        context=ContextPack(row['definition']['question'],'multimodal',[],bindings,[],info.get('images',[]),[],0)
        value={k:response[k] for k in ['status','answer','uncertainties','clarification_question','proposed_action']}
        value['citations']=[{k:c.get(k) for k in ['evidence_id','claim','claim_type','source_quote']} for c in response['citations']]
        checked=resolve_citations(AnswerDraft.model_validate(value),context,['academic-demo'])
        assert checked.status==response['status'] and [c.evidence_id for c in checked.citations]==[c['evidence_id'] for c in response['citations']]
        assert all(quote_error(c,bindings[c.evidence_id],require_quote=True) is None for c in checked.citations)
        results[key]={'accepted_by_final_validator':True,'status_unchanged':True,'citation_ids_unchanged':True,'new_model_inference':False,'original_latency_retained':True}
    output={'method':'Rehydrate selected authorized primary evidence, rerun final citation/status/quote checks; no fresh generation or visual interpretation.','cases':results,'all_accepted':True,'final_validator_source_sha256':{name:sha256((ROOT/'src/maintidoc/rag'/name).read_bytes()).hexdigest() for name in ['generation.py','grounding.py','schemas.py']}}
    (ROOT/'results/p7_final_revalidation.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('final-output-revalidation','Les 20 reponses conservees passent les controles finaux sur les preuves autorisees ; aucune nouvelle latence ni generation inventee.',files=['results/p7_final_revalidation.json'],tests={'accepted':len(results),'new_inferences':0})
    print(json.dumps({'offline_revalidated':len(results),'new_inferences':0}))


if __name__=='__main__':main()
