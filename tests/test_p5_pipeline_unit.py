"""P5 : orchestration avec doubles explicitement synthétiques, sans modèles réels."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json

import httpx
from pydantic import ValidationError
import pytest

from maintidoc.agents import pipeline as module
from maintidoc.agents.clients import BudgetedOllamaClient,PlannerTransport
from maintidoc.agents.policy import AgentLimits,BoundaryError,BudgetExceeded,RequestBudget
from maintidoc.rag.generation import resolve_citations
from maintidoc.rag.schemas import AnswerDraft

pytestmark=pytest.mark.p5
EID=sha256(b'unit-p5-source').hexdigest()[:32]


class StoreFixture:
    def __init__(self):self.open_connections=0
    @contextmanager
    def connection(self):
        self.open_connections+=1
        store=self
        class Connection:
            def execute(self,sql,params):
                class Result:
                    def fetchall(self):return [{'document_id':'approved'}] if params[0]==['allowed'] else []
                return Result()
        try:yield Connection()
        finally:self.open_connections-=1


def source():
    return {'evidence_id':EID,'element_id':EID,'source_filename':'synthetic.pdf','fingerprint':'a'*64,'document_metadata':{'profile_id':'unit'},'document_id':'approved','page_number':1,'element_type':'text','element_role':'text_chunk','extraction_status':'complete','authorized_access_groups':['allowed'],'source_text':'VERY_PRIVATE_SOURCE_TEXT: preuve synthétique disponible.','metadata':{'document_kind':'synthetic','asset_path':'text/page.txt'},'caption':None,'asset_path':'text/page.txt','visual_asset_path':None,'generated_descriptions':[],'extracted_evidence':{}}


class RepositoryFixture:
    def __init__(self,*args):pass
    def visible_count(self,groups,doc):return int('allowed' in groups and doc=='approved')
    def aliases(self,*args):return {}
    def hydrate(self,ids,groups):return {EID:source()} if EID in ids and 'allowed' in groups else {}
    def asset(self,row):return None


class RetrieverFixture:
    def __init__(self,registry,store,**kwargs):self.store=store;self.calls=[];self.empty=False
    def search(self,query,groups,**kwargs):
        self.calls.append((query,groups,kwargs))
        if self.empty:return []
        row=source()
        return [{**row,'rank':1,'score':.9,'content_text':row['source_text'],'representation':'extracted_text'}]
    text=table=text_to_image=image_to_image=search


class PlannerFixture:
    """Décisions fixées pour vérifier les contrôles, jamais présentées comme sélection réelle."""
    def __init__(self,calls=None,error=None):
        self.calls=calls if calls is not None else [{'name':'search_text','args':{'query':'Question témoin'}}]
        self.error=error;self.invocations=0;self.expire=False
    def select(self,question,gateway,budget):
        self.invocations+=1
        assert gateway.retriever.store.open_connections==0
        budget.reserve_model('mock_planner')
        if self.expire:budget.started-=61
        if self.error:raise self.error
        return self.calls,{'mode':'mock_unit_only','selected_tools':[c['name'] for c in self.calls]}


class MonitorFixture:
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def evidence(self):return {'measurement':'mock_unit_only'}


@pytest.fixture
def setup(monkeypatch):
    instances=[]
    class Retriever(RetrieverFixture):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);instances.append(self)
    monkeypatch.setattr(module,'Retriever',Retriever)
    monkeypatch.setattr(module,'EvidenceRepository',RepositoryFixture)
    monkeypatch.setattr(module,'ResourceMonitor',MonitorFixture)
    store=StoreFixture()
    class Session:
        calls=0;cleanup_error=None
        def __init__(self,registry,options,client):self.client=client
        def generate(self,context,groups):
            assert store.open_connections==0
            Session.calls+=1;self.client.budget.reserve_model('mock_generation')
            draft=AnswerDraft(status='answered',answer='Une preuve synthétique est disponible.',citations=[{'evidence_id':EID,'claim':'Une preuve synthétique est disponible.','claim_type':'documented_fact'}],uncertainties=[],clarification_question=None,proposed_action=None)
            return resolve_citations(draft,context,groups),{'model_calls':1,'attempts':[{'raw_output':'VERY_PRIVATE_SOURCE_TEXT','validation':'passed'}],'citation_validation':'passed'}
        def close(self):self.client.close()
    monkeypatch.setattr(module,'GeneratorSession',Session)
    def engine(planner=None,limits=None):return module.AgenticRAG(registry={},store=store,planner=planner or PlannerFixture(),limits=limits)
    return engine,instances,Session


def test_execution_order_scope_citations_and_trace_redaction(setup):
    engine,instances,session=setup
    result=engine().ask('Question documentaire',['allowed'])
    assert result['response']['status']=='answered'
    assert result['diagnostics']['phase_order']==['planner','planner_unloaded','retrieval_encoders_released','database_reads_closed','generation']
    assert instances[0].calls[0][1]==('allowed',)
    assert 'VERY_PRIVATE_SOURCE_TEXT' not in json.dumps(result['diagnostics'])
    assert result['diagnostics']['generation']['attempts'][0]['output_sha256']
    assert session.calls==1


@pytest.mark.parametrize('groups,docs',[(['denied'],None),(['allowed'],['outside']),([],None)])
def test_unauthorized_scope_never_reaches_planner_or_model(setup,groups,docs):
    engine,instances,session=setup;planner=PlannerFixture()
    result=engine(planner).ask('Question documentaire',groups,document_ids=docs)
    assert result['response']['status']=='insufficient_evidence'
    assert planner.invocations==session.calls==0 and not instances


@pytest.mark.parametrize('args',[{'query':'Question','groups':['admin']},{'query':'Question','path':'private.png'},{'query':12}])
def test_invalid_arguments_reject_entire_plan_before_tools(setup,args):
    engine,instances,session=setup;planner=PlannerFixture([{'name':'search_text','args':args}])
    result=engine(planner).ask('Question documentaire',['allowed'])
    assert result['diagnostics']['branch']=='controlled_fallback'
    assert not instances[0].calls and session.calls==0


def test_repeated_tool_call_cannot_repeat_retrieval(setup):
    engine,instances,session=setup
    call={'name':'search_text','args':{'query':'Question témoin'}}
    result=engine(PlannerFixture([call,deepcopy(call)])).ask('Question documentaire',['allowed'])
    assert len(instances[0].calls)==1 and session.calls==0
    assert result['diagnostics']['error']['reason']=='duplicate_tool_call'


def test_selected_five_calls_never_execute(setup):
    engine,instances,session=setup
    calls=[{'name':'search_text','args':{'query':'Question '+str(i)}} for i in range(5)]
    result=engine(PlannerFixture(calls)).ask('Question documentaire',['allowed'])
    assert not instances[0].calls and session.calls==0
    assert result['diagnostics']['error']['reason']=='selected_tool_count_exceeded'


def test_deadline_covers_planner_time_and_stops_before_retrieval(setup):
    engine,instances,session=setup;planner=PlannerFixture();planner.expire=True
    result=engine(planner).ask('Question documentaire',['allowed'])
    assert result['diagnostics']['budget']['expired']
    assert result['diagnostics']['branch']=='processing_budget_fallback'
    assert not instances[0].calls and session.calls==0


def test_model_error_yields_safe_fallback(setup):
    engine,instances,session=setup
    result=engine(PlannerFixture(error=TimeoutError())).ask('Question documentaire',['allowed'])
    assert result['response']['status']=='insufficient_evidence'
    assert result['diagnostics']['error']['type']=='TimeoutError'
    assert not instances[0].calls and session.calls==0


def test_unsupported_search_agent_answer_is_not_final_answer(setup):
    engine,instances,session=setup
    result=engine(PlannerFixture([])).ask('Question documentaire',['allowed'])
    assert result['response']['status']=='insufficient_evidence' and session.calls==0


def test_ambiguous_visual_request_uses_existing_clarification(setup):
    engine,instances,session=setup;planner=PlannerFixture()
    result=engine(planner).ask('Interprète ce schéma.',['allowed'])
    assert result['response']['status']=='needs_clarification'
    assert planner.invocations==session.calls==0


def test_planner_transport_has_no_external_network_capability():
    budget=RequestBudget();calls=[]
    delegate=httpx.MockTransport(lambda r:(calls.append(r.url.host) or httpx.Response(200,json={})))
    with httpx.Client(transport=PlannerTransport(budget,delegate)) as client:
        with pytest.raises(BoundaryError):client.post('https://example.com/api/chat',json={})
        client.post('http://127.0.0.1:11434/api/chat',json={})
    assert calls==['127.0.0.1'] and budget.model_calls==1


def test_embedding_and_final_retries_share_budget_but_unload_does_not_count():
    budget=RequestBudget(AgentLimits(max_model_calls=1))
    with_client=BudgetedOllamaClient(budget,purpose='test_inference',transport=httpx.MockTransport(lambda r:httpx.Response(200,json={})))
    try:
        with_client.request('/api/embed',{'input':['fixture']})
        with pytest.raises(BudgetExceeded):with_client.request('/api/chat',{'messages':[{'role':'user','content':'fixture'}]})
        with_client.request('/api/embed',{'input':[],'keep_alive':0})
    finally:with_client.close()
    assert budget.model_calls==1


def test_external_tracing_is_disabled_even_with_enabled_caller_context(setup,monkeypatch):
    from langsmith import Client,tracing_context
    from langsmith.run_helpers import get_tracing_context
    monkeypatch.setenv('LANGSMITH_TRACING','true')
    monkeypatch.setenv('LANGCHAIN_TRACING_V2','true')
    emissions=[]
    monkeypatch.setattr(Client,'create_run',lambda *args,**kwargs:emissions.append(True))
    engine,instances,session=setup
    class Planner(PlannerFixture):
        def select(self,*args):
            assert get_tracing_context()['enabled'] is False
            return super().select(*args)
    with tracing_context(enabled=True):
        result=engine(Planner()).ask('Question documentaire',['allowed'])
    assert result['response']['status']=='answered' and emissions==[]
