"""P5 : évaluations réelles avec reprise par signature ; attentes jamais transmises au modèle."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import time

from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.agents.pipeline import AgenticRAG,generation_audit,context_audit
from maintidoc.agents.policy import AgentLimits
from maintidoc.indexing.corpus import load_corpus,local_asset
from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.store import VectorStore
from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.rag.schemas import RAGOptions
from verify_p4 import database_snapshot,score
from p5_checkpoint import checkpoint


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def conventional_audit(result):
    diag=result['diagnostics']
    ctx=diag.get('context',{})
    return {'response':result['response'],'diagnostics':{'total_seconds':diag['total_seconds'],
        'generation':generation_audit(diag['generation']),'retrieved_evidence_ids':diag.get('retrieved_evidence_ids',[]),
        'context':{k:ctx.get(k) for k in ['selected_evidence_ids','context_chars','image_count']},
        'rankings':{channel:[{k:r.get(k) for k in ['element_id','rank','score','page_number','element_type','space_id','modality']} for r in rows] for channel,rows in diag.get('rankings',{}).items()},
        'retrieval_resources':diag.get('retrieval',{}).get('resources')}}


def evaluate_case(definition,result):
    checked=score(definition,result)
    selected=result['diagnostics'].get('planner',{}).get('selected_tools',[])
    checked['tool_selection']={'required_tools_selected':set(definition['required_tools'])<=set(selected),
        'no_unrelated_tools':set(selected)<=set(definition['allowed_tools']),
        'selected':selected,'required':definition['required_tools'],'allowed':definition['allowed_tools']}
    checked['tool_selection']['fixture_checks_pass']=checked['tool_selection']['required_tools_selected'] and checked['tool_selection']['no_unrelated_tools']
    checked['budget_limits_respected']=result['diagnostics']['budget']['tool_attempts']<=4 and result['diagnostics']['budget']['model_calls']<=6
    checked['generated_model_answer_valid']=result['diagnostics'].get('generation',{}).get('citation_validation')=='passed'
    return checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-resume',action='store_true')
    args=parser.parse_args()
    started=time.perf_counter()
    registry,options,limits=load_registry(),RAGOptions(),AgentLimits()
    p2=json.loads((ROOT/'results/p2_verification.json').read_text(encoding='utf-8'))
    corpus=load_corpus(ROOT/p2['processed_directory']/'manifest.json')
    document_id=corpus['manifest']['document_id']
    before=database_snapshot(VectorStore())
    p4=json.loads((ROOT/'results/p4_verification.json').read_text(encoding='utf-8'))
    assert before['table_content_sha256']==p4['database_integrity']['after_tests_and_cli']['table_content_sha256']
    definitions=json.loads((ROOT/'tests/fixtures/p5_agent_scenarios.json').read_text(encoding='utf-8'))['scenarios']
    engine=AgenticRAG(options,limits,registry=registry)
    fingerprint={'options':options.model_dump(),'limits':limits.model_dump(),'model':registry['qwen'],'agent_prompt_sha256':sha256((ROOT/'prompts/agent_search_fr_v1.txt').read_bytes()).hexdigest(),'database':before['table_content_sha256']}
    records,comparisons,controls=[],[],[]
    def persist():
        save(ROOT/'results/p5_evaluation.json',{'recorded_at_utc':datetime.now(timezone.utc).isoformat(),'configuration':fingerprint,'database_before':before,'scenarios':records,'comparison':comparisons,'controls':controls,'wall_seconds_so_far':round(time.perf_counter()-started,3)})
    images={}
    for definition in definitions:
        selector=definition.get('image_selector')
        entry=next((e for e in corpus['visual_elements'] if e['extracted_evidence'].get('label')==selector),None) if selector else None
        image=local_asset(corpus['root'],entry['visual_asset_path']) if entry else None
        images[definition['id']]=image
        groups=definition.get('access_groups',['academic-demo'])
        request={'question':definition['question'],'groups':groups,'document_id':document_id,'image_sha256':sha256(image.read_bytes()).hexdigest() if image else None}
        signature=sha256(json.dumps({'configuration':fingerprint,'request':request},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        path=ROOT/f"results/p5-evaluation/{definition['id']}-{signature[:12]}.json"
        if path.exists() and not args.no_resume:
            record=json.loads(path.read_text(encoding='utf-8'))
            record['resumed_from_existing_measurement']=True
        else:
            if definition['id']=='encoder_layers' and (ROOT/'results/p5_first_agent.json').is_file() and not args.no_resume:
                # Exécution CLI déjà observée avec cette question exacte et ces réglages ; pas de recalcul inutile.
                result=json.loads((ROOT/'results/p5_first_agent.json').read_text(encoding='utf-8'))
                provenance='Actual first P5 CLI command for this exact question; reused explicitly after logging-only/normalization hardening.'
            else:
                result=engine.ask(definition['question'],groups,document_ids=[document_id],image_path=image)
                provenance='Actual AgenticRAG.ask execution in this evaluation.'
            record={'id':definition['id'],'question':definition['question'],'kind':definition['kind'],'request_signature':signature,'provenance':provenance,'result':result,'checks':evaluate_case(definition,result),'semantic_review':{'status':'review_pending; identifiers alone do not prove entailment'}}
            save(path,record)
        records.append(record);persist()
        checkpoint('evaluation-'+definition['id'],'Scénario réel évalué, traces et résultat conservés.',files=[path.relative_to(ROOT).as_posix(),'results/p5_evaluation.json'],tests={'fixture_checks_pass':record['checks']['fixture_checks_pass'],'tool_selection_pass':record['checks']['tool_selection']['fixture_checks_pass'],'selected_tools':record['result']['diagnostics'].get('planner',{}).get('selected_tools',[]),'branch':record['result']['diagnostics']['branch']})
        print(json.dumps({'scenario':definition['id'],'status':record['result']['response']['status'],'tools':record['checks']['tool_selection']['selected'],'checks':record['checks']['fixture_checks_pass'],'seconds':record['result']['diagnostics']['total_seconds'],'branch':record['result']['diagnostics']['branch']}),flush=True)
    for case_id in ['encoder_layers','bleu_big','figure1','figure_image']:
        definition=next(d for d in definitions if d['id']==case_id)
        signature=sha256(json.dumps({'configuration':fingerprint,'P4_case':case_id,'question':definition['question']},sort_keys=True).encode()).hexdigest()
        path=ROOT/f'results/p5-evaluation/p4-comparison-{case_id}-{signature[:12]}.json'
        if path.exists() and not args.no_resume:comparison=json.loads(path.read_text(encoding='utf-8'))
        else:
            result=MultimodalRAG(options,registry=registry).ask(definition['question'],['academic-demo'],document_id=document_id,image_path=images[case_id])
            comparison={'id':case_id,'conventional':conventional_audit(result),'checks':score(definition,result),'same_final_generator':True,'same_model_settings':True,'agentic_scenario_id':case_id,'limits':'Small sequential nonrandomized sample; P5 includes selection and 60s admission budget, P4 keeps its original timeout. Same Qwen digest, final prompt and image/context/output settings.'}
            save(path,comparison)
        comparisons.append(comparison);persist()
        checkpoint('comparison-'+case_id,'Comparaison P4/P5 exécutée à réglages de génération identiques.',files=[path.relative_to(ROOT).as_posix()],tests={'P4_status':comparison['conventional']['response']['status'],'P4_checks':comparison['checks']['fixture_checks_pass']})
        print(json.dumps({'comparison':case_id,'P4_status':comparison['conventional']['response']['status'],'P4_seconds':comparison['conventional']['diagnostics']['total_seconds']}),flush=True)
    for case_id,control_limits in [('model_limit_one',AgentLimits(max_model_calls=1)),('cooperative_deadline',AgentLimits(processing_seconds=.01))]:
        path=ROOT/f'results/p5-evaluation/control-{case_id}.json'
        if path.exists() and not args.no_resume:control=json.loads(path.read_text(encoding='utf-8'))
        else:
            result=AgenticRAG(options,control_limits,registry=registry).ask(definitions[0]['question'],['academic-demo'],document_ids=[document_id])
            control={'id':case_id,'actual_execution':True,'result':result,'hard_cancellation_verified':False}
            save(path,control)
        controls.append(control);persist()
        checkpoint('control-'+case_id,'Contrôle réel des limites exécuté ; aucune garantie d’annulation dure.',files=[path.relative_to(ROOT).as_posix()],tests={'branch':control['result']['diagnostics']['branch'],'model_calls':control['result']['diagnostics']['budget']['model_calls']})
        print(json.dumps({'control':case_id,'branch':control['result']['diagnostics']['branch'],'budget':control['result']['diagnostics']['budget']}),flush=True)
    after=database_snapshot(VectorStore())
    persist()
    output=json.loads((ROOT/'results/p5_evaluation.json').read_text(encoding='utf-8'))
    output.update({'database_after':after,'database_unchanged':before==after,'total_wall_seconds':round(time.perf_counter()-started,3),'summary':{'scenarios':len(records),'fixture_checks_pass':sum(r['checks']['fixture_checks_pass'] for r in records),'tool_selection_checks_pass':sum(r['checks']['tool_selection']['fixture_checks_pass'] for r in records),'valid_generated_answers':sum(r['checks']['generated_model_answer_valid'] and r['result']['response']['status']=='answered' for r in records),'note':'Fixture checks include safe fallback and preflight; not a semantic truth score.'}})
    save(ROOT/'results/p5_evaluation.json',output)
    checkpoint('P5-evaluation-complete','Évaluation native, comparaison conventionnelle et contrôles de limites terminés ; échecs conservés.',files=['results/p5_evaluation.json'],tests=output['summary'],remaining=['Real integration and full regression tests','Manual semantic review','French documentation, final report and Git hygiene'])
    print(json.dumps({'completed':True,'summary':output['summary'],'database_unchanged':before==after}),flush=True)


if __name__=='__main__':main()
