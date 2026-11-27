"""P6 AppTest : interactions et erreurs avec backend factice explicite, sans modèle réel."""
from copy import deepcopy
import io
from pathlib import Path
import time

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from maintidoc.config import PROJECT_ROOT
from maintidoc.ui import app as module
from maintidoc.ui.uploads import UIError,UISettings,validate_pdf_upload
from test_p6_unit import pdf_bytes,image_bytes

pytestmark=pytest.mark.p6


class FakeService:
    def __init__(self):
        self.settings=UISettings();self.ask_calls=0;self.index_calls=0;self.error=None
        self.state={'postgresql':True,'ollama':True,'models':True};self.docs=True
    def health(self):return self.state.copy()
    def busy(self):return False
    def catalog(self):return [{'document_id':'synthetic-doc','fingerprint':'a'*64,'title':'Document témoin.pdf','pages':1,'text_vectors':1,'visual_vectors':1,'partial_elements':1,'status':'indexed'}] if self.docs else []
    def model_information(self):return {'qwen':'Qwen local','bge':'BGE local','clip_image':'CLIP image','clip_text':'CLIP français'}
    def index_pdf(self,data,filename,progress=None):
        self.index_calls+=1
        validate_pdf_upload(data,filename)
        return {'status':'already_indexed','document_id':'synthetic-doc','document':self.catalog()[0],'seconds':.01,'generated_text_vectors':0}
    def ask(self,question,document_id,mode,image_data=None,progress=None):
        self.ask_calls+=1
        if self.error:raise UIError(self.error)
        return {'response':{'status':'answered','answer':'Réponse synthétique avec source.','citations':[{'evidence_id':'synthetic-evidence','claim':'Affirmation synthétique.','claim_type':'documented_fact','document_id':document_id,'document_name':'Synthetic.pdf','page_number':1,'element_type':'table','extraction_status':'partial','asset_path':'tables/fixture.png'}],'uncertainties':['Extraction partielle.'],'clarification_question':None,'proposed_action':None},'diagnostics':{'context':{'selected_evidence_ids':['synthetic-evidence']},'retrieved_evidence_ids':['synthetic-evidence'],'planner':{'selected_tools':['search_tables']},'tools':[{'order':1,'tool':'search_tables','outcome':'completed','result_count':1,'wall_seconds':.01}],'generation':{'citation_validation':'passed'}},'ui':{'seconds':.02,'document_id':document_id,'mode':mode,'history_used_as_model_context':False}}
    def sources(self,result,document_id):return [{'evidence_id':'synthetic-evidence','document_title':'Source contrôlée.pdf','page':1,'type':'table','status':'partial','excerpt':'Extrait synthétique original.','image':image_bytes(),'claims':['Affirmation synthétique.']}]


@pytest.fixture
def app(monkeypatch):
    service=FakeService();monkeypatch.setattr(module,'get_service',lambda:service)
    at=AppTest.from_file(PROJECT_ROOT/'app.py',default_timeout=20).run()
    assert not at.exception
    return at,service


def test_default_mode_and_no_ui_permission_selector(app):
    at,service=app
    assert at.radio(key='rag_mode').value=='Agentique'
    assert at.selectbox(key='document_selection').options==['Document témoin.pdf']
    labels=[x.label for x in at.selectbox]+[x.label for x in at.radio]
    assert not any('permission' in label.lower() or 'groupe' in label.lower() for label in labels)
    assert any('technicien habilité' in x.value for x in at.info)


def test_reruns_do_not_repeat_inference_and_reset_is_session_local(app):
    at,service=app
    at.chat_input[0].set_value('Question témoin').run()
    assert service.ask_calls==1 and len(at.session_state['history'])==1
    at.run();at.radio(key='rag_mode').set_value('Classique').run()
    assert service.ask_calls==1 and len(at.chat_message)==2
    at.button(key='reset_conversation').click().run()
    assert service.ask_calls==1 and at.session_state['history']==[]
    assert at.file_uploader(key=f"image_upload_{at.session_state['image_epoch']}").value is None


def test_upload_requires_explicit_index_button_and_duplicate_is_visible(app):
    at,service=app
    at.file_uploader(key=f"pdf_upload_{at.session_state['upload_epoch']}").upload('document.pdf',pdf_bytes(),'application/pdf').run()
    assert service.index_calls==0
    at.button(key='index_document').click().run()
    assert service.index_calls==1 and any('déjà indexé' in x.value for x in at.success)
    at.run()
    assert service.index_calls==1


def test_invalid_pdf_has_french_error_without_traceback(app):
    at,service=app
    at.file_uploader(key=f"pdf_upload_{at.session_state['upload_epoch']}").upload('fake.pdf',b'not PDF','application/pdf').run()
    at.button(key='index_document').click().run()
    assert any('PDF lisible' in x.value for x in at.error) and not at.exception


def test_invalid_image_disables_submission(app):
    at,service=app
    at.file_uploader(key=f"image_upload_{at.session_state['image_epoch']}").upload('image.png',b'invalid image','image/png').run()
    assert at.chat_input[0].disabled and any('décodée' in x.value for x in at.error)
    assert service.ask_calls==0


def test_image_preview_sources_partial_warning_and_tool_details(app):
    at,service=app
    at.file_uploader(key=f"image_upload_{at.session_state['image_epoch']}").upload('image.png',image_bytes(),'image/png').run()
    assert len(at.image)==1
    at.chat_input[0].set_value('Décris cette image').run()
    assert len(at.image)>=2 and at.file_uploader(key=f"image_upload_{at.session_state['image_epoch']}").value is None
    assert any('Extraction partielle' in x.value for x in at.warning)
    assert any('Recherches effectuées' in x.label for x in at.expander)
    assert any('search_tables' in x.value.replace('\\_','_') for x in at.markdown)
    assert not at.exception


@pytest.mark.parametrize('component',['postgresql','ollama'])
def test_infrastructure_unavailable_disables_request_with_clean_message(app,component):
    at,service=app;service.state[component]=False;at.run()
    assert at.chat_input[0].disabled
    assert at.error if component=='postgresql' else at.warning
    assert not at.exception and service.ask_calls==0


def test_model_timeout_and_no_evidence_are_displayed(app):
    at,service=app;service.error='model_timeout'
    at.chat_input[0].set_value('Question témoin').run()
    assert any('délai prévu' in x.value for x in at.error) and not at.exception
    service.error=None;service.docs=False;at.run()
    assert at.chat_input[0].disabled and any('Ajoutez un PDF' in x.value for x in at.info)


def test_interrupted_pending_request_is_not_automatically_restarted(app):
    at,service=app
    at.session_state['pending_request']={'id':'synthetic-interrupted','state':'running'};at.run()
    assert service.ask_calls==0 and at.chat_input[0].disabled
    at.button(key='discard_pending').click().run()
    assert service.ask_calls==0 and at.session_state['pending_request'] is None


def test_untrusted_content_is_text_not_html_or_remote_image(app):
    at,service=app
    original=service.ask
    def malicious(*args,**kwargs):
        result=original(*args,**kwargs)
        result['response']['answer']='<script>alert(1)</script> ![x](https://example.com/pixel)'
        return result
    service.ask=malicious
    at.chat_input[0].set_value('<img src=x onerror=alert(1)>').run()
    assert not at.exception
    assert any('&lt;script&gt;' in x.value for x in at.markdown)
    assert all('alert(1)' not in x.value for x in at.html)
    assert len(at.image)==1 # uniquement la source contrôlée du backend factice
