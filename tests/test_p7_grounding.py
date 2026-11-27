"""P7 : suffisance documentaire et citations primaires, sans réseau ni GPU."""
import json
from types import SimpleNamespace
import pytest
from maintidoc.rag.grounding import missing_subject,quote_error,refusal_as_answer
from maintidoc.rag.generation import GeneratorSession,resolve_citations,CitationValidationError
from maintidoc.rag.schemas import AnswerDraft,RAGOptions,generation_schema
from maintidoc.rag.context import ContextPack

pytestmark=pytest.mark.p7


def context(question='Quelle tension pour AUR-42 ?',text='AUR-42 : tension 24 V. Pression nominale 2.5 bar.'):
    item={'source_text':text,'caption':None,'extracted_evidence':{},'authorized_access_groups':['demo'],'document_id':'synthetic','source_filename':'synthetic.pdf','page_number':1,'element_type':'text','extraction_status':'complete','document_metadata':{}}
    return ContextPack(question,'multimodal',[],{'real':item},[],[],[],0)


def draft(**changes):
    value={'status':'answered','answer':'La tension est 24 V.','citations':[{'evidence_id':'real','claim':'La tension est 24 V.','claim_type':'documented_fact','source_quote':'AUR-42 : tension 24 V.'}],'uncertainties':[],'clarification_question':None,'proposed_action':None}
    value.update(changes);return AnswerDraft.model_validate(value)


@pytest.mark.parametrize('reference',['P-17','VALVE-998','X_765'])
def test_unknown_subject_blocks_independent_of_equipment_fixture(reference):
    assert missing_subject(context('Quelle tension pour '+reference+' ?'))
    class NoModel:
        def request(self,*args):pytest.fail('Unknown subject must not call Qwen')
    answer,diag=GeneratorSession({'qwen':{}},RAGOptions(),NoModel()).generate(context('Quelle tension pour '+reference+' ?'),['demo'])
    assert answer.status=='insufficient_evidence' and not answer.citations and diag['model_calls']==0


def test_known_subject_does_not_force_abstention():assert not missing_subject(context())


@pytest.mark.parametrize('answer',['Aucune preuve ne mentionne cette valeur.','La pression ne figure pas dans les documents fournis.','Les informations sont insuffisantes pour déterminer cette valeur.'])
def test_refusal_with_irrelevant_citation_cannot_be_answered(answer):
    result=resolve_citations(draft(answer=answer),context(),['demo'])
    assert result.status=='insufficient_evidence' and not result.citations


def test_supported_answer_retains_status_and_quote():
    assert resolve_citations(draft(),context(),['demo']).status=='answered'
    ctx=context();identifier='741fcfc87d7b1057b1f6c7b8ea636c8c';ctx.bindings[identifier]=ctx.bindings.pop('real')
    value=draft(answer='La tension est 24 V (evidence_id: '+identifier+').');value.citations[0].evidence_id=identifier
    assert resolve_citations(value,ctx,['demo']).status=='answered'


@pytest.mark.parametrize('quote',['Une citation inventée qui contient 24 V.','Une description secondaire 24 V.'])
def test_forged_or_secondary_quote_rejected(quote):
    value=draft();value.citations[0].source_quote=quote
    with pytest.raises(CitationValidationError):resolve_citations(value,context(),['demo'])


def test_numeric_hallucination_is_rejected_despite_valid_identifier():
    value=draft();value.citations[0].claim='La tension est 999 V.'
    with pytest.raises(CitationValidationError):resolve_citations(value,context(),['demo'])


def test_whitespace_and_accents_do_not_forge_quote():
    value=draft();value.citations[0].source_quote='AUR-42 :\n tension 24 V.'
    assert quote_error(value.citations[0],context().bindings['real']) is None


def test_ollama_schema_requires_quote_field():
    assert 'source_quote' in generation_schema(['real'])['$defs']['DraftCitation']['required']


def test_hypotheses_alone_do_not_support_answered():
    value=draft();value.citations[0].claim_type='hypothesis'
    assert resolve_citations(value,context(),['demo']).status=='insufficient_evidence'


def test_ambiguous_unverified_image_asks_for_identification():
    ctx=context('Quel équipement figure sur cette photographie ?');ctx.image_info=[{'role':'user_image_unverified'}]
    result,diag=GeneratorSession({'qwen':{}},RAGOptions(),object()).generate(ctx,['demo'])
    assert result.status=='needs_clarification' and diag['model_calls']==0


def test_valid_quote_does_not_prove_semantic_entailment():
    value=draft();value.answer='La tension nominale est une mesure de débit.';value.citations[0].claim=value.answer
    # Limite explicite : un extrait exact ne démontre pas la relation sémantique.
    assert resolve_citations(value,context(),['demo']).status=='answered'


def test_failed_quote_validation_cannot_reuse_rejected_candidate(monkeypatch):
    import maintidoc.rag.generation as module
    class Monitor:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def evidence(self):return {'mock':True}
    monkeypatch.setattr(module,'ResourceMonitor',Monitor)
    payload=draft().model_dump();payload['citations'][0].pop('source_quote')
    class Client:
        def verify_identity(self,*a):pass
        def require_exclusive(self,*a):pass
        def request(self,*a):return {'message':{'content':json.dumps(payload)},'done_reason':'stop'}
    answer,diag=GeneratorSession({'qwen':{'identifier':'mock','digest':'mock'}},RAGOptions(),Client()).generate(context(),['demo'])
    assert answer.status=='insufficient_evidence' and not answer.citations
    assert all(a['validation']=='rejected' for a in diag['attempts'])


def test_answer_number_cannot_hide_outside_citation_claim():
    with pytest.raises(CitationValidationError):resolve_citations(draft(answer='La tension est 999 V.'),context(),['demo'])


def test_explicit_table_reference_does_not_anchor_unrelated_page():
    from maintidoc.rag.pipeline import MultimodalRAG
    def item(eid,page,kind,caption=None):
        return {'evidence_id':eid,'document_id':'same-doc','page_number':page,'element_type':kind,'element_role':'table' if kind=='table' else 'text_chunk','extraction_status':'complete','source_filename':'fixture.pdf','source_text':'Texte primaire de la page.','caption':caption,'metadata':{},'extracted_evidence':{},'generated_descriptions':[]}
    rows={'table':item('table',1,'table','Table 1: Parametres'),'near':item('near',1,'text'),'far':item('far',3,'text')}
    class Repository:
        def aliases(self,*a):return {}
        def hydrate(self,*a):return rows
        def asset(self,*a):return None
    engine=MultimodalRAG(options=RAGOptions(max_images=0),registry={},retriever=object(),repository=Repository())
    prepared=engine.from_rankings('Explique le Tableau 1.',['demo'],{'table':[{'element_id':'table','rank':1,'metadata':{}}],'text':[{'element_id':'far','rank':1,'metadata':{}},{'element_id':'near','rank':2,'metadata':{}}]})
    assert 'table' in prepared.context.bindings and 'near' in prepared.context.bindings
    assert 'far' not in prepared.context.bindings


def test_quote_from_model_rechecked_before_ui_display(monkeypatch):
    from maintidoc.ui import service as module
    from maintidoc.ui.uploads import UISettings,UIError
    row={**context().bindings['real'],'document_id':'allowed','authorized_access_groups':['academic-demo'],'visual_asset_path':None}
    class Repository:
        def __init__(self,*a):pass
        def hydrate(self,*a):return {'real':row}
    monkeypatch.setattr(module,'EvidenceRepository',Repository)
    service=module.UIService.__new__(module.UIService);service.settings=UISettings();service.registry={};service.store=None
    service._authorized_document=lambda _: {'title':'Titre controle'}
    value=resolve_citations(draft(),context(),['demo']).model_dump();value['citations'][0]['source_quote']='Une citation fabriquee.'
    result={'response':value,'diagnostics':{'context':{'selected_evidence_ids':['real']},'retrieved_evidence_ids':['real']}}
    with pytest.raises(UIError):service.sources(result,'allowed')


def test_wrong_selected_id_rebound_only_by_unique_primary_quote():
    ctx=context();ctx.bindings['actual-source']={**ctx.bindings['real'],'page_number':2}
    ctx.bindings['real']={**ctx.bindings['real'],'source_text':'Autre sujet documentaire primaire.'}
    value=resolve_citations(draft(answer='La tension vaut 24 V, selon une autre source.'),ctx,['demo'])
    assert value.answer=='La tension est 24 V.'
    assert value.citations[0].evidence_id=='actual-source' and value.citations[0].page_number==2


@pytest.mark.parametrize('case',['multiple_matching_sources','unauthorized_matching_source'])
def test_quote_rebinding_cannot_choose_ambiguous_or_unauthorized_source(case):
    ctx=context();ctx.bindings['actual']={**ctx.bindings['real'],'page_number':2}
    if case=='multiple_matching_sources':ctx.bindings['duplicate']={**ctx.bindings['real'],'page_number':3}
    else:ctx.bindings['actual']['authorized_access_groups']=['admin']
    ctx.bindings['real']={**ctx.bindings['real'],'source_text':'Autre sujet documentaire primaire.'}
    with pytest.raises(CitationValidationError):resolve_citations(draft(),ctx,['demo'])
