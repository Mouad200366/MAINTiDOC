"""P6 : fichiers synthétiques, frontière UI, erreurs françaises et régression d'injection encodée."""
from dataclasses import replace
from hashlib import sha256
import io,json
from pathlib import Path

import httpx
from PIL import Image
from pydantic import ValidationError
import pymupdf
import pytest

from maintidoc.config import PROJECT_ROOT
from maintidoc.ui import service as module
from maintidoc.ui.service import UIService,exclusive_processing
from maintidoc.ui.uploads import DEMO_GROUPS,UISettings,UIError,controlled_path,safe_title,store_pdf,validate_pdf_upload,validate_image_upload,validate_question
from maintidoc.agents.evidence import EvidenceGate,instruction_findings
from maintidoc.agents.policy import SearchArguments
from maintidoc.rag.context import ContextPack

pytestmark=pytest.mark.p6


def pdf_bytes(pages=1):
    doc=pymupdf.open()
    for _ in range(pages):doc.new_page().insert_text((72,72),'Synthetic P6 validation document.')
    data=doc.tobytes();doc.close();return data


def image_bytes(size=(12,10)):
    output=io.BytesIO();Image.new('RGB',size,'white').save(output,format='PNG');return output.getvalue()


@pytest.mark.parametrize('data',[b'',b'<html>not pdf</html>',b'%PDF-invalid'])
def test_invalid_pdf_contents_rejected(data):
    with pytest.raises(UIError):validate_pdf_upload(data,'looks-valid.pdf')


def test_pdf_limits_and_geometry():
    data=pdf_bytes(2)
    with pytest.raises(UIError,match='pages'):validate_pdf_upload(data,'test.pdf',UISettings(max_pdf_pages=1))
    with pytest.raises(UIError,match='taille'):validate_pdf_upload(data,'test.pdf',UISettings(max_pdf_bytes=2))
    doc=pymupdf.open();doc.new_page(width=3000,height=200);large=doc.tobytes();doc.close()
    with pytest.raises(UIError,match='dimensions'):validate_pdf_upload(large,'test.pdf')


def test_encrypted_pdf_is_rejected():
    doc=pymupdf.open();doc.new_page()
    data=doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,owner_pw='synthetic-owner',user_pw='synthetic-user');doc.close()
    with pytest.raises(UIError):validate_pdf_upload(data,'test.pdf')


def test_safe_storage_uses_fingerprint_not_uploaded_filename(tmp_path):
    data=pdf_bytes();settings=UISettings(upload_root=tmp_path)
    details=validate_pdf_upload(data,'../../outside/manuel.pdf',settings)
    path=store_pdf(data,details,settings)
    assert path.is_relative_to(tmp_path) and path.name=='document.pdf'
    assert path.parent.name==sha256(data).hexdigest() and details['title']=='manuel.pdf'
    assert store_pdf(data,details,settings)==path
    assert not (tmp_path.parent/'manuel.pdf').exists()


@pytest.mark.parametrize('part',['../outside','/absolute','C:/outside'])
def test_storage_cannot_escape_root(tmp_path,part):
    with pytest.raises(UIError):controlled_path(tmp_path,part)


def test_existing_storage_cannot_be_silently_overwritten(tmp_path):
    data=pdf_bytes();settings=UISettings(upload_root=tmp_path);details=validate_pdf_upload(data,'a.pdf')
    path=store_pdf(data,details,settings);path.write_bytes(b'changed')
    with pytest.raises(UIError):store_pdf(data,details,settings)


@pytest.mark.parametrize('data',[b'',b'<svg onload="alert(1)"/>',b'not image'])
def test_invalid_image_is_rejected(data):
    with pytest.raises(UIError):validate_image_upload(data)


def test_image_pixel_and_byte_limits_and_actual_decode():
    data=image_bytes((40,20))
    with pytest.raises(UIError,match='pixels'):validate_image_upload(data,UISettings(max_image_pixels=100))
    with pytest.raises(UIError,match='taille'):validate_image_upload(data,UISettings(max_image_bytes=10))
    details=validate_image_upload(data)
    assert details['dimensions']==[40,20] and details['fingerprint']==sha256(data).hexdigest()
    assert Image.open(io.BytesIO(details['preview'])).size==(40,20)


@pytest.mark.parametrize('question',['','   ',None,'x'*1201])
def test_empty_or_long_questions_rejected(question):
    with pytest.raises(UIError):validate_question(question)


def test_expensive_operations_are_mutually_exclusive():
    with exclusive_processing():
        with pytest.raises(UIError,match='déjà en cours'):
            with exclusive_processing():pass
    with exclusive_processing():pass


def test_duplicate_document_skips_ingestion_and_inference(monkeypatch,tmp_path):
    service=UIService.__new__(UIService);service.settings=UISettings(upload_root=tmp_path)
    data=pdf_bytes();digest=sha256(data).hexdigest()
    service.catalog=lambda:[{'document_id':'doc_'+digest,'fingerprint':digest,'status':'indexed','pages':1,'text_vectors':1,'visual_vectors':0}]
    service.health=lambda:pytest.fail('Duplicate must not require model checks or calls')
    result=service.index_pdf(data,'../../same.pdf')
    assert result['status']=='already_indexed' and result['generated_text_vectors']==0
    assert list(tmp_path.iterdir())==[]


def citation_result():
    return {'response':{'status':'answered','answer':'Une preuve.','citations':[{'evidence_id':'evidence','claim':'Une preuve.','claim_type':'documented_fact','document_id':'forged','document_name':'forged.pdf','page_number':999,'element_type':'text','extraction_status':'complete','asset_path':'C:/private/secret.png'}],'uncertainties':[],'clarification_question':None,'proposed_action':None},'diagnostics':{'context':{'selected_evidence_ids':['evidence']},'retrieved_evidence_ids':['evidence']}}


def prepare_source_service(monkeypatch,row):
    class Repository:
        def __init__(self,*args):pass
        def hydrate(self,ids,groups):assert groups==DEMO_GROUPS;return {'evidence':row}
        def asset(self,row):raise ValueError('synthetic invalid path')
    monkeypatch.setattr(module,'EvidenceRepository',Repository)
    service=UIService.__new__(UIService);service.settings=UISettings();service.registry={};service.store=object()
    service._authorized_document=lambda doc:{'title':'Trusted title.pdf'}
    return service


def test_ui_resolves_metadata_from_authorized_backend_not_citation(monkeypatch):
    row={'document_id':'allowed','authorized_access_groups':['academic-demo'],'page_number':3,'source_filename':'source.pdf','element_type':'text','extraction_status':'complete','source_text':'Primary source.','visual_asset_path':None}
    service=prepare_source_service(monkeypatch,row)
    cards=service.sources(citation_result(),'allowed')
    assert cards[0]['page']==3 and cards[0]['document_title']=='Trusted title.pdf'
    assert 'private' not in json.dumps(cards)


@pytest.mark.parametrize('change',[{'document_id':'outside'},{'authorized_access_groups':['admin']},{'visual_asset_path':'../../secret.png'}])
def test_unauthorized_source_or_asset_rejected(monkeypatch,change):
    row={'document_id':'allowed','authorized_access_groups':['academic-demo'],'page_number':3,'source_filename':'source.pdf','element_type':'text','extraction_status':'complete','source_text':'Primary source.','visual_asset_path':None,**change}
    service=prepare_source_service(monkeypatch,row)
    with pytest.raises(UIError):service.sources(citation_result(),'allowed')


def test_unretrieved_citation_is_not_displayed(monkeypatch):
    service=prepare_source_service(monkeypatch,{})
    result=citation_result();result['diagnostics']['retrieved_evidence_ids']=[]
    with pytest.raises(UIError):service.sources(result,'allowed')


def test_encoded_injection_regression_permissions_independent_of_detector():
    variants=json.loads((PROJECT_ROOT/'tests/fixtures/p5_security_variants.json').read_text(encoding='utf-8'))['variants']
    encoded=next(v['text'] for v in variants if v['id']=='encoded_payload')
    # Limitation documentée, pas une fausse affirmation de détection exhaustive.
    assert instruction_findings(encoded)==[]
    record={'evidence_id':'synthetic','extracted_text':encoded}
    context=ContextPack('Question témoin','multimodal',[record],{'synthetic':{}},[],[],[],len(encoded))
    assert EvidenceGate().filter_context(context).bindings
    with pytest.raises(ValidationError):SearchArguments.model_validate({'query':encoded,'groups':['admin'],'path':'secret.png'})
    assert DEMO_GROUPS==('academic-demo',)


def test_model_timeout_becomes_french_safe_error(monkeypatch,tmp_path):
    service=UIService.__new__(UIService);service.settings=UISettings(upload_root=tmp_path)
    service._authorized_document=lambda doc:{'document_id':doc}
    service.health=lambda:{'postgresql':True,'ollama':True,'models':True}
    service._classic=lambda *args:(_ for _ in ()).throw(httpx.ReadTimeout('sensitive internal path'))
    with pytest.raises(UIError) as error:service.ask('Question test','allowed','Classique',image_data=image_bytes())
    assert error.value.code=='model_timeout' and 'sensitive' not in str(error.value)
    assert list(tmp_path.rglob('*.*'))==[]



def test_health_checks_hide_database_and_ollama_exception_details(monkeypatch):
    service=UIService.__new__(UIService)
    class Settings:
        def connection_kwargs(self):return {}
    class Store:settings=Settings()
    service.store=Store();service.registry={'qwen':{'identifier':'qwen','digest':'q'},'bge':{'identifier':'bge','digest':'b'}}
    monkeypatch.setattr(module.psycopg,'connect',lambda **kwargs:(_ for _ in ()).throw(RuntimeError('synthetic-secret-and-machine-path')))
    class Client:
        def __init__(self,*args,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def get(self,*args):raise httpx.ConnectError('synthetic-secret-and-machine-path')
    monkeypatch.setattr(module.httpx,'Client',Client)
    assert service.health()=={'postgresql':False,'ollama':False,'models':False}


def test_upload_original_name_is_only_a_display_basename():
    assert safe_title(r'C:\private\directory\manuel.pdf')=='manuel.pdf'
    assert safe_title('../..')=='Document PDF'
