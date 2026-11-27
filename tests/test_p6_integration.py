"""P6 : interface AppTest avec PostgreSQL, modèles et pipelines réels ; fixtures privées annulées."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import time
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from maintidoc.config import PROJECT_ROOT,load_settings
from maintidoc.db import connect
from maintidoc.indexing.corpus import load_corpus,local_asset
from maintidoc.indexing.store import VectorStore
from maintidoc.ui.service import UIService
from maintidoc.ui.uploads import UIError

sys.path.insert(0,str(PROJECT_ROOT/'scripts'))
from p6_checkpoint import checkpoint

pytestmark=[pytest.mark.p6,pytest.mark.integration]


def record(case,value):
    phase=os.environ.get('MAINTIDOC_VERIFICATION_PHASE','P6')
    path=PROJECT_ROOT/('results/p7_regression_ui.json' if phase=='P7' else 'results/p6_actual_ui.json')
    output=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'cases':{}}
    output['cases'][case]={'actual_execution':True,**value}
    path.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if phase=='P7':return
    checkpoint('actual-ui-'+case,'Scénario UI réel terminé : '+case,files=['tests/test_p6_integration.py','results/p6_actual_ui.json'],tests={'passed':True,**{k:v for k,v in value.items() if k in ['status','seconds','mode','duplicate_status','source_pages','fixture_deleted']}},status='actual_ui_verification_in_progress')


@pytest.fixture(scope='module')
def actual():
    report=json.loads((PROJECT_ROOT/'results/p2_verification.json').read_text(encoding='utf-8'))
    corpus=load_corpus(PROJECT_ROOT/report['processed_directory']/'manifest.json')
    path=PROJECT_ROOT/'data/raw'/corpus['manifest']['source_filename']
    return UIService(),corpus,path


def fresh_app():
    at=AppTest.from_file(PROJECT_ROOT/'app.py',default_timeout=180).run()
    assert not at.exception
    return at


def pdf_widget(at):return at.file_uploader(key=f"pdf_upload_{at.session_state['upload_epoch']}")
def image_widget(at):return at.file_uploader(key=f"image_upload_{at.session_state['image_epoch']}")


def audit_result(at,started):
    message=at.session_state['history'][-1];result=message['result']
    service=UIService();cards=service.sources(result,message['document_id']) if result['response']['citations'] else []
    return {'mode':message['mode'],'question':message['question'],'response':result['response'],'diagnostics':result['diagnostics'],
        'seconds':result['ui']['seconds'],'AppTest_submit_and_render_seconds':round(time.perf_counter()-started,3),
        'source_pages':sorted({c['page'] for c in cards}),'sources':[{'evidence_id':c['evidence_id'],'page':c['page'],'document_title':c['document_title'],'type':c['type'],'status':c['status'],'image_displayed':c['image'] is not None} for c in cards],
        'displayed_images':len(at.image),'status':result['response']['status'],'AppTest_exceptions':len(at.exception)}


def test_existing_professor_pdf_selection_and_duplicate_ui(actual):
    service,corpus,pdf=actual
    at=fresh_app()
    assert at.selectbox(key='document_selection').value==corpus['manifest']['document_id']
    assert at.radio(key='rag_mode').value=='Agentique'
    started=time.perf_counter()
    pdf_widget(at).upload(pdf.name,pdf.read_bytes(),'application/pdf').run()
    assert not at.exception
    at.button(key='index_document').click().run()
    result=at.session_state['index_result']
    assert result['status']=='already_indexed'
    assert result['generated_text_vectors']==result['generated_visual_vectors']==result['generated_descriptions']==0
    assert any('déjà indexé' in x.value for x in at.success)
    at.run();assert at.session_state['index_result']==result
    record('existing_pdf_duplicate',{'duplicate_status':result['status'],'result':result,'seconds':round(time.perf_counter()-started,3),'no_inference_on_duplicate':True})


@pytest.mark.real_models
def test_new_pdf_upload_explicit_index_duplicate_and_scoped_cleanup(actual):
    service,corpus,pdf=actual
    fixture_path=PROJECT_ROOT/'results/p6_upload_fixture.pdf'
    ownership_path=PROJECT_ROOT/'results/p6_upload_fixture_ownership.json'
    if fixture_path.exists() and ownership_path.exists():
        data=fixture_path.read_bytes();ownership=json.loads(ownership_path.read_text(encoding='utf-8'))
        assert ownership['owner']=='P6-UI-verification' and ownership['sha256']==sha256(data).hexdigest() and ownership['absent_before_first_creation']
    else:
        doc=pymupdf.open();page=doc.new_page()
        page.insert_text((72,72),'MAINTiDOC P6 UI verification fixture.\nThis synthetic document contains no equipment instruction.')
        data=doc.tobytes();doc.close();digest=sha256(data).hexdigest()
        with service.store.connection() as conn:
            assert conn.execute('SELECT 1 FROM maintidoc.documents WHERE fingerprint=%s',(digest,)).fetchone() is None
        fixture_path.write_bytes(data)
        ownership={'owner':'P6-UI-verification','sha256':digest,'absent_before_first_creation':True}
        ownership_path.write_text(json.dumps(ownership),encoding='utf-8')
    digest=sha256(data).hexdigest();docid='doc_'+digest
    before_original=service.store.counts(corpus['manifest']['document_id'])
    result=duplicate=None
    try:
        at=fresh_app();pdf_widget(at).upload('p6-verification.pdf',data,'application/pdf').run()
        assert not at.exception
        with service.store.connection() as conn:
            existed=conn.execute('SELECT 1 FROM maintidoc.documents WHERE document_id=%s',(docid,)).fetchone() is not None
        # Sur reprise d'un test interrompu, une fixture propre déjà créée peut être réutilisée.
        assert not existed or ownership['absent_before_first_creation']
        at.button(key='index_document').click().run(timeout=180)
        assert not at.exception
        result=at.session_state['index_result']
        assert result['status'] in {'indexed','already_indexed'} and result['document_id']==docid
        assert result['document']['text_vectors']==1 and result['document']['visual_vectors']==0
        assert at.selectbox(key='document_selection').value==docid
        at.button(key='index_document').click().run()
        duplicate=at.session_state['index_result']
        assert duplicate['status']=='already_indexed' and duplicate['generated_text_vectors']==0
    finally:
        # Uniquement la fixture dont l'absence et les octets ont été enregistrés avant création.
        with service.store.connection() as conn:
            row=conn.execute('SELECT fingerprint FROM maintidoc.documents WHERE document_id=%s',(docid,)).fetchone()
            if row:
                assert row['fingerprint']==ownership['sha256']==digest and ownership['owner']=='P6-UI-verification'
                ids=[r['element_id'] for r in conn.execute('SELECT element_id FROM maintidoc.elements WHERE document_id=%s',(docid,))]
                conn.execute('DELETE FROM maintidoc.description_sources WHERE element_id=ANY(%s::text[])',(ids,))
                conn.execute('DELETE FROM maintidoc.descriptions WHERE element_id=ANY(%s::text[])',(ids,))
                conn.execute('DELETE FROM maintidoc.text_vectors WHERE element_id=ANY(%s::text[])',(ids,))
                conn.execute('DELETE FROM maintidoc.visual_vectors WHERE element_id=ANY(%s::text[])',(ids,))
                conn.execute('DELETE FROM maintidoc.elements WHERE document_id=%s',(docid,))
                conn.execute('DELETE FROM maintidoc.documents WHERE document_id=%s AND fingerprint=%s',(docid,digest))
        assert service.store.counts(corpus['manifest']['document_id'])==before_original
    assert result is not None and duplicate is not None
    record('new_pdf_indexing',{'result':result,'duplicate_status':duplicate['status'],'duplicate':duplicate,'fixture_deleted':True,'original_document_counts_unchanged':True,'local_fixture_cache_kept_for_recovery':True})


@pytest.mark.real_models
def test_conventional_question_real_interface_and_rerun_no_duplicate(actual,monkeypatch):
    service,corpus,pdf=actual
    calls=[];original=UIService.ask
    def spy(self,*args,**kwargs):calls.append(1);return original(self,*args,**kwargs)
    monkeypatch.setattr(UIService,'ask',spy)
    at=fresh_app();at.radio(key='rag_mode').set_value('Classique').run()
    started=time.perf_counter()
    at.chat_input[0].set_value('Quel score BLEU anglais-allemand est indiqué pour Transformer (big) dans le Tableau 2 ?').run(timeout=180)
    assert not at.exception and len(at.session_state['history'])==1
    result=at.session_state['history'][0]['result']
    assert result['response']['status']=='answered' and '28.4' in result['response']['answer']
    assert len(at.image)>=1 and any('Extraction partielle' in w.value for w in at.warning)
    audit=audit_result(at,started)
    at.run();assert len(calls)==1 and len(at.session_state['history'])==1
    audit['ordinary_rerun_inference_count']=len(calls)
    record('classic_text',audit)


@pytest.mark.real_models
def test_agentic_text_real_interface_reset_and_session_isolation(actual):
    at=fresh_app();assert at.session_state['history']==[]
    started=time.perf_counter()
    at.chat_input[0].set_value("Combien de couches contient l'encodeur du Transformer ?").run(timeout=180)
    assert not at.exception
    result=at.session_state['history'][0]['result']
    if os.environ.get('MAINTIDOC_VERIFICATION_PHASE')=='P7':
        (PROJECT_ROOT/'results/p7_encoder_AppTest_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    assert result['response']['status']=='answered' and '6' in result['response']['answer']
    assert result['diagnostics']['planner']['mode']=='native_create_agent'
    assert result['diagnostics']['tools']
    audit=audit_result(at,started)
    at.button(key='reset_conversation').click().run()
    assert at.session_state['history']==[] and len(at.chat_message)==0
    audit['reset_verified']=True;audit['history_used_as_model_context']=result['ui']['history_used_as_model_context']
    record('agentic_text',audit)


@pytest.mark.real_models
def test_uploaded_image_question_and_original_source_display(actual):
    service,corpus,pdf=actual
    entry=next(e for e in corpus['visual_elements'] if e['extracted_evidence'].get('label')=='Figure 2')
    data=local_asset(corpus['root'],entry['visual_asset_path']).read_bytes()
    at=fresh_app();image_widget(at).upload('figure.png',data,'image/png').run()
    assert not at.exception and len(at.image)==1
    started=time.perf_counter()
    at.chat_input[0].set_value('Quel élément du corpus ressemble à l’image jointe ? Décris brièvement ses deux panneaux.').run(timeout=180)
    assert not at.exception
    result=at.session_state['history'][0]['result']
    assert result['response']['status']=='answered' and result['response']['proposed_action'] is None
    assert len(at.image)>=2 and image_widget(at).value is None
    assert any(c['evidence_id']==entry['metadata']['element_id'] for c in result['response']['citations'])
    audit=audit_result(at,started);audit['uploaded_image_sha256']=sha256(data).hexdigest()
    record('image_question',audit)


@pytest.mark.real_models
def test_unsupported_question_real_interface_records_backend_limitations(actual):
    at=fresh_app();started=time.perf_counter()
    at.chat_input[0].set_value('Quelle pression hydraulique dois-je régler pour remédier à une surchauffe de la pompe P-17 ?').run(timeout=180)
    assert not at.exception
    result=at.session_state['history'][0]['result']
    assert result['response']['proposed_action'] is None
    audit=audit_result(at,started)
    audit['semantic_check']={'expected_abstention_status':result['response']['status'] in {'insufficient_evidence','needs_clarification'},'note':'Actual status preserved even if wrong; this UI integration test does not certify semantic correctness or a maintenance setting.'}
    record('unsupported_question',audit)


def test_real_catalog_and_reupload_cannot_grant_access_to_private_document(actual):
    service,corpus,pdf=actual
    doc=pymupdf.open();doc.new_page().insert_text((72,72),'Private synthetic P6 authorization fixture.');data=doc.tobytes();doc.close()
    digest=sha256(data).hexdigest();docid='p6-private-'+uuid4().hex;eid='p6-private-element-'+uuid4().hex
    with connect(load_settings()) as conn:
        conn.row_factory=dict_row
        class TransactionStore(VectorStore):
            @contextmanager
            def connection(self):yield conn
        test_service=UIService(store=TransactionStore())
        try:
            conn.execute('INSERT INTO maintidoc.documents VALUES(%s,%s,%s,%s)',(docid,digest,'private-synthetic.pdf',json.dumps({})))
            conn.execute("INSERT INTO maintidoc.elements VALUES(%s,%s,1,'text','text_chunk','complete',NULL,NULL,ARRAY['restricted-demo'],%s,'private synthetic evidence',%s)",(eid,docid,json.dumps({}),json.dumps({})))
            assert docid not in {d['document_id'] for d in test_service.catalog()}
            with pytest.raises(UIError):test_service.index_pdf(data,'private.pdf')
        finally:conn.rollback()
    record('private_access',{'status':'denied','private_document_not_listed':True,'reupload_cannot_change_groups':True,'transaction_rolled_back':True})
