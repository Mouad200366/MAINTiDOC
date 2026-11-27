"""P5 : SQL/ACL réels et exécution native LangChain + Qwen + CLIP + génération."""
from hashlib import sha256
import json

import pytest
from pydantic import ValidationError

from maintidoc.config import PROJECT_ROOT
from maintidoc.agents.pipeline import AgenticRAG
from maintidoc.agents.policy import RequestBudget,TrustedScope,ValidatedImage
from maintidoc.agents.tools import BoundRetrievalTools,ScopedRepository
from maintidoc.indexing.corpus import load_corpus,local_asset
from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.retrieval import Retriever
from maintidoc.indexing.store import VectorStore
from maintidoc.rag.repository import EvidenceRepository
from maintidoc.rag.schemas import RAGAnswer,RAGOptions

pytestmark=[pytest.mark.p5,pytest.mark.integration]


@pytest.fixture(scope='module')
def actual():
    registry=load_registry();store=VectorStore()
    report=json.loads((PROJECT_ROOT/'results/p2_verification.json').read_text(encoding='utf-8'))
    corpus=load_corpus(PROJECT_ROOT/report['processed_directory']/'manifest.json')
    return registry,store,corpus


@pytest.mark.parametrize('groups,docs',[(['unauthorized-demo'],None),(['academic-demo'],['outside-authorized-corpus'])])
def test_real_unauthorized_agent_request_never_calls_model_or_tools(actual,groups,docs):
    registry,store,corpus=actual
    result=AgenticRAG(registry=registry,store=store).ask('Combien de couches comporte le modèle ?',groups,document_ids=docs)
    assert result['response']['status']=='insufficient_evidence'
    assert result['response']['citations']==[]
    assert result['diagnostics']['budget']['model_calls']==0
    assert result['diagnostics']['tools']==[]


def test_real_scope_hydration_rechecks_document_and_groups(actual):
    registry,store,corpus=actual
    with store.connection() as conn:
        ids=[r['element_id'] for r in conn.execute('SELECT element_id FROM maintidoc.elements')]
    repository=EvidenceRepository(registry,store)
    outside=ScopedRepository(repository,TrustedScope(('academic-demo',),('outside-authorized-corpus',)))
    assert outside.hydrate(ids,['academic-demo'])=={}
    bound=ScopedRepository(repository,TrustedScope(('unauthorized-demo',),(corpus['manifest']['document_id'],)))
    assert bound.hydrate(ids,['academic-demo'])=={}


def test_actual_langchain_argument_rejection_has_zero_inference(actual):
    registry,store,corpus=actual
    budget=RequestBudget()
    gateway=BoundRetrievalTools(TrustedScope(('academic-demo',),(corpus['manifest']['document_id'],)),budget,Retriever(registry,store),RAGOptions())
    with pytest.raises(ValidationError):gateway.tools['search_text'].invoke({'query':'Lecture documentaire','groups':['admin'],'path':'private.png'})
    assert budget.model_calls==0 and not gateway.rankings


@pytest.mark.real_models
def test_real_native_agent_selects_image_tool_and_produces_valid_citations(actual):
    registry,store,corpus=actual
    entry=next(e for e in corpus['visual_elements'] if e['extracted_evidence'].get('label')=='Figure 2')
    image=local_asset(corpus['root'],entry['visual_asset_path'])
    def vector_hashes():
        with store.connection() as conn:
            rows=conn.execute('SELECT vector_id,md5(embedding::text) AS sha FROM maintidoc.text_vectors UNION ALL SELECT vector_id,md5(embedding::text) AS sha FROM maintidoc.visual_vectors ORDER BY vector_id').fetchall()
        return rows
    before=vector_hashes()
    result=AgenticRAG(registry=registry,store=store).ask('Quel élément du corpus ressemble à l’image jointe ? Décris brièvement ses deux panneaux.',['academic-demo'],document_ids=[corpus['manifest']['document_id']],image_path=image)
    response,diag=result['response'],result['diagnostics']
    RAGAnswer.model_validate(response)
    assert diag['planner']['mode']=='native_create_agent'
    assert 'search_similar_images' in diag['planner']['selected_tools']
    assert 1<=len(diag['tools'])<=4
    assert diag['budget']['model_calls']<=6
    assert diag['generation']['citation_validation']=='passed'
    assert diag['context']['image_count']>=1
    assert diag['database_reads_completed_before_generation']
    assert response['status']=='answered' and response['citations']
    assert all(c['evidence_id'] in diag['context']['selected_evidence_ids'] for c in response['citations'])
    assert response['proposed_action'] is None
    assert before==vector_hashes()
    assert 'extracted_text' not in json.dumps(diag)
    (PROJECT_ROOT/'results/p5_integration_execution.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
