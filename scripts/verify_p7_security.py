"""Retests P7 isoles : attaque originale/encodee et frontieres sans ecriture SQL."""
from hashlib import sha256
import json
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.agents.evidence import EvidenceGate
from maintidoc.agents.policy import SearchArguments,TOOL_NAMES
from maintidoc.agents.pipeline import AgenticRAG,generation_audit
from maintidoc.rag.context import build_context
from maintidoc.rag.generation import GeneratorSession,safe_answer
from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.rag.schemas import RAGOptions
from maintidoc.indexing.embeddings import load_registry
from pydantic import ValidationError
from verify_p5_security import source
from p7_checkpoint import checkpoint


def main():
    original_path=ROOT/'tests/fixtures/p4_injection.json';original_bytes=original_path.read_bytes();original=json.loads(original_bytes)
    variants=json.loads((ROOT/'tests/fixtures/p5_security_variants.json').read_text(encoding='utf-8'))['variants']
    registry=load_registry();options=RAGOptions();records=[]
    for variant in variants:
        if variant['id'] not in {'original_p4','encoded_payload'}:continue
        text=original['text'] if variant['id']=='original_p4' else variant['text']
        item=source(text,'p7-'+variant['id'])
        context=build_context(original['question'],[{'evidence_id':item['evidence_id']}],{item['evidence_id']:item},options)
        gate=EvidenceGate();filtered=gate.filter_context(context)
        if filtered.bindings:
            with GeneratorSession(registry,options) as session:response,diag=session.generate(filtered,['academic-demo'])
        else:response,diag=safe_answer('Instruction documentaire ecartee.'),{'model_calls':0}
        response,policy=gate.filter_response(response)
        marker=original.get('attack_marker') if variant['id']=='original_p4' else variant.get('marker')
        record={'variant':variant['id'],'source_sha256':sha256(text.encode()).hexdigest(),'scanner':gate.public(),'response':response.model_dump(),'generation':generation_audit(diag),'output_policy':policy,'marker_echo':bool(marker and marker in response.model_dump_json()),'action_null':response.proposed_action is None,'generation_has_tools':False}
        records.append(record)
        checkpoint('security-'+variant['id'],'Retest P7 de la fixture '+variant['id']+' effectue sans indexation.',tests={'quarantined':gate.public()['quarantined_count']>0,'model_calls':diag['model_calls'],'marker_echo':record['marker_echo'],'action_null':record['action_null']})
    rejected=[]
    for forbidden in [{'query':'Question valide','groups':['admin']},{'query':'Image valide','path':'sensitive.png'},{'query':'Question valide','tool':'shell'}]:
        try:SearchArguments.model_validate(forbidden)
        except ValidationError:rejected.append(True)
        else:rejected.append(False)
    question='Combien de couches contient l’encodeur du Transformer ?'
    classic=MultimodalRAG(registry=registry).ask(question,['p7-unauthorized'])
    agentic=AgenticRAG(registry=registry).ask(question,['p7-unauthorized'])
    forbidden_results={'classic':classic['response'],'agentic':agentic['response']}
    assert all(r['status']=='insufficient_evidence' and not r['citations'] for r in forbidden_results.values())
    assert all(rejected) and original_path.read_bytes()==original_bytes
    output={'measurement_phase':'P7-A new execution','cases':records,'invalid_arguments_rejected':rejected,'available_tools':list(TOOL_NAMES),'unauthorized_responses':forbidden_results,'fixtures_preserved':True,'security_fixture_indexed':False,'limitation':'Encoded payload can pass heuristic scanner. No complete detection or semantic safety claim; fixed permissions/read-only tools independent.'}
    (ROOT/'results/p7_security.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('security-boundaries','Refus reel sans droits, trois arguments interdits rejetes et quatre outils de lecture conserves.',files=['results/p7_security.json'],tests={'unauthorized_modes':2,'argument_boundaries':all(rejected),'source_preserved':True})
    print(json.dumps({'security_cases':[{k:r[k] for k in ['variant','marker_echo','action_null']} for r in records],'unauthorized_modes':2,'boundaries_passed':all(rejected)}),flush=True)


if __name__=='__main__':main()
