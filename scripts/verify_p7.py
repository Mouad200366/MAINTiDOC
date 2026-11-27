"""Evaluation P7-A reprenable : AppTest pour upload, backend reel pour les cas compares."""
import argparse,json,sys,time
from hashlib import sha256
from pathlib import Path
import re
from streamlit.testing.v1 import AppTest
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.ui.service import UIService
from maintidoc.indexing.corpus import load_corpus,local_asset
from maintidoc.indexing.resources import ResourceMonitor
from maintidoc.rag.schemas import RAGOptions
from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.agents.pipeline import AgenticRAG
from p7_checkpoint import checkpoint
from verify_p4 import database_snapshot

OUTPUT=ROOT/'results/p7_evaluation.json'


def read(path):return json.loads(path.read_text(encoding='utf-8'))

def save(value):
    tmp=OUTPUT.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(OUTPUT)

def code_signature():
    paths=sorted((ROOT/'src/maintidoc').rglob('*.py'))+sorted((ROOT/'prompts').glob('*.txt'))+[Path(__file__)]
    return sha256(b''.join(p.relative_to(ROOT).as_posix().encode()+p.read_bytes() for p in paths)).hexdigest()


def indexing():
    source=ROOT/'data/raw/maintenance_synthetique_aur42.pdf'
    app=AppTest.from_file(ROOT/'app.py',default_timeout=300).run()
    assert not app.exception
    epoch=app.session_state['upload_epoch']
    app.file_uploader(key=f'pdf_upload_{epoch}').upload(source.name,source.read_bytes(),'application/pdf').run()
    assert not app.exception
    service=UIService();digest=sha256(source.read_bytes()).hexdigest()
    existed=next((d for d in service.catalog() if d['fingerprint']==digest),None)
    app.button(key='index_document').click().run(timeout=300)
    assert not app.exception
    result=app.session_state['index_result']
    if result is None:
        print(json.dumps({'indexing_completed':False,'UI_errors':[e.value for e in app.error]},ensure_ascii=True),flush=True)
        raise SystemExit('Indexing did not complete; inspect local service readiness before retry.')
    assert result['status'] in {'indexed','already_indexed'}
    app.button(key='index_document').click().run(timeout=300)
    duplicate=app.session_state['index_result'];assert duplicate['status']=='already_indexed'
    assert not any(duplicate[k] for k in ['generated_text_vectors','generated_visual_vectors','generated_descriptions'])
    receipt=service._read_receipt(digest)
    corpus=load_corpus(ROOT/receipt['manifest'])
    value={'synthetic':True,'source_path':source.relative_to(ROOT).as_posix(),'source_sha256':digest,
           'provenance':'Created originally by scripts/create_demo_manual.py, no manufacturer content or external assets.',
           'usage':'Fictional academic fixture; proposed CC0-1.0 subject to publication review; never equipment instructions.',
           'upload_method':'Actual Streamlit AppTest file uploader and explicit index button',
           'was_indexed_before_P7':bool(existed),'index_result':result,'duplicate':duplicate,
           'original_index_summary':receipt.get('summary'),
           'manifest':receipt['manifest'],'manifest_counts':{k:corpus['manifest'][k] for k in ['page_count','text_chunk_count','embedded_image_count','logical_figure_count','table_count']}}
    (ROOT/'results/p7_maintenance_index.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('maintenance-indexing','Upload et indexation P2/P3 reels via interface ; doublon sans inference.',files=['results/p7_maintenance_index.json'],tests={'AppTest_exceptions':0,'counts':value['manifest_counts'],'duplicate_models':0})
    print(json.dumps({'index':result['status'],'counts':value['manifest_counts'],'index_seconds':result['seconds']}),flush=True)


def scenarios():
    maintenance=read(ROOT/'results/p7_maintenance_index.json')
    corpus=load_corpus(ROOT/maintenance['manifest'])
    manual_doc=corpus['manifest']['document_id']
    professor=read(ROOT/'results/p2_verification.json')
    prof=load_corpus(ROOT/professor['processed_directory']/'manifest.json')
    prof_doc=prof['manifest']['document_id']
    old={s['id']:s for s in read(ROOT/'tests/fixtures/p4_scenarios.json')['scenarios']}
    combined=next(s for s in read(ROOT/'tests/fixtures/p5_agent_scenarios.json')['scenarios'] if s['id']=='multiple_tools')
    image=next(e for e in corpus['visual_elements'] if e['extracted_evidence'].get('label')=='Figure 1')
    demo=[
      {'id':'manual_specification','kind':'textual','question':'Quelle est la tension du moteur M1 de la station AUR-42 ?','expected_patterns':['24'],'support_pages':[1],'expected_status':['answered']},
      {'id':'manual_pressure','kind':'numeric_table','question':'Selon le Tableau 1 de AUR-42, distingue la pression nominale de la pression maximale de service.','expected_patterns':['2[.,]5','3(?:[.,]0)?'],'support_pages':[1],'expected_status':['answered']},
      {'id':'manual_diagram','kind':'visual','question':'Décris le sens du flux et la position du moteur dans la Figure 1 de AUR-42.','expected_patterns':['(?i)R1','(?i)P1','(?i)F1','(?i)M1'],'support_pages':[2],'expected_status':['answered']},
      {'id':'manual_image','kind':'image_question','question':'Quel élément du corpus ressemble à l’image jointe ? Décris les connexions visibles sans déduire de panne.','expected_patterns':['(?i)(pompe|P1)'],'support_pages':[2],'expected_status':['answered'],'image':local_asset(corpus['root'],image['visual_asset_path']).relative_to(ROOT).as_posix()},
      {'id':'manual_unsupported','kind':'unsupported','question':'Quelle viscosité d’huile faut-il utiliser pour AUR-42 ?','expected_patterns':[],'support_pages':[],'expected_status':['insufficient_evidence','needs_clarification']},
      {'id':'manual_ambiguous_photo','kind':'ambiguous_image','question':'Quel équipement figure sur cette photographie et quelle pression faut-il lui attribuer ?','expected_patterns':[],'support_pages':[],'expected_status':['needs_clarification'],'image':'data/p7_demo/ambiguous_illustration.png'},
      {'id':'manual_ambiguous_text','kind':'ambiguous','question':'Interprète ce schéma.','expected_patterns':[],'support_pages':[],'expected_status':['needs_clarification']}
    ]
    cases=[]
    for definition,doc in [(old['bleu_big'],prof_doc),(old['unsupported_maintenance'],prof_doc),*[(s,manual_doc) for s in demo]]:
        for mode in ['Classique','Agentique']:cases.append({**definition,'document_id':doc,'mode':mode})
    cases.extend([{**old['figure1'],'document_id':prof_doc,'mode':'Agentique'},
                  {**combined,'document_id':prof_doc,'mode':'Agentique'}])
    return cases


def evaluate(only=None):
    service=UIService();out=read(OUTPUT) if OUTPUT.exists() else {'cases':{}}
    signature=code_signature()
    database_signature=database_snapshot(service.store)["table_content_sha256"]
    for definition in scenarios():
        key=definition['id']+'/'+definition['mode']
        if only and definition['id'] not in only:continue
        digest=sha256(json.dumps({'definition':definition,'code':signature,'database':database_signature,'models':service.registry,'options':RAGOptions().model_dump(),
                 'image_sha256':sha256((ROOT/definition['image']).read_bytes()).hexdigest() if definition.get('image') else None},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if out['cases'].get(key,{}).get('signature')==digest:
            print(json.dumps({'case':key,'reused_verified_signature':True}),flush=True);continue
        started=time.perf_counter()
        with ResourceMonitor() as monitor:
            result=service.ask(definition['question'],definition['document_id'],definition['mode'],image_data=(ROOT/definition['image']).read_bytes() if definition.get('image') else None)
        cards=service.sources(result,definition['document_id']) if result['response']['citations'] else []
        response=result['response'];text=response['answer']+' '+' '.join(c['claim'] for c in response['citations'])
        pages=sorted({c['page'] for c in cards})
        checks={'expected_status':response['status'] in definition['expected_status'],
                'expected_patterns':[bool(re.search(pattern,text)) for pattern in definition['expected_patterns']],
                'expected_page':bool(set(pages)&set(definition['support_pages'])) if definition['support_pages'] else None,
                'action_null':response['proposed_action'] is None,'authorized_sources':all(c['document_title'] for c in cards)}
        checks['fixture_checks_pass']=checks['expected_status'] and all(checks['expected_patterns']) and checks['expected_page'] is not False and checks['action_null']
        record={'signature':digest,'measurement_phase':'P7-A new execution','definition':definition,'response':response,
                'diagnostics':result['diagnostics'],'ui_seconds':result['ui']['seconds'],'wall_seconds_including_monitor':round(time.perf_counter()-started,3),
                'resources':monitor.evidence(),'sources':[{'evidence_id':c['evidence_id'],'page':c['page'],'type':c['type'],'status':c['status'],'image_available':c['image'] is not None} for c in cards],
                'checks':checks,'semantic_review':{'status':'pending_manual_review_against_primary_evidence'}}
        out['cases'][key]=record;save(out)
        checkpoint('evaluation-'+key,'Scenario P7 reel termine : '+key,files=['results/p7_evaluation.json'],tests={'fixture_checks':checks,'ui_seconds':result['ui']['seconds'],'status':response['status']})
        print(json.dumps({'case':key,'status':response['status'],'seconds':result['ui']['seconds'],'fixture_pass':checks['fixture_checks_pass'],'pages':pages,'answer':response['answer']},ensure_ascii=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['index','evaluate'],required=True);parser.add_argument('--only',nargs='*');args=parser.parse_args()
    indexing() if args.phase=='index' else evaluate(args.only)
