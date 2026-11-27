"""Contrôles réels d'arguments et de répétition ; invocations applicatives, pas choix du LLM."""
import os
os.environ["LANGSMITH_TRACING"]="false"
os.environ["LANGCHAIN_TRACING_V2"]="false"
import json
from langsmith import tracing_context
from pydantic import ValidationError
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.agents.clients import BudgetedOllamaClient
from maintidoc.agents.policy import BoundaryError,RequestBudget,TrustedScope
from maintidoc.agents.tools import BoundRetrievalTools
from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.retrieval import Retriever
from maintidoc.indexing.store import VectorStore
from maintidoc.rag.schemas import RAGOptions
from p5_checkpoint import checkpoint


def main():
    registry=load_registry();store=VectorStore()
    with store.connection() as conn:
        doc=conn.execute('SELECT document_id FROM maintidoc.documents ORDER BY document_id LIMIT 1').fetchone()['document_id']
    budget=RequestBudget()
    retriever=Retriever(registry,store,bge_client_factory=lambda:BudgetedOllamaClient(budget,purpose='boundary_bge'))
    gateway=BoundRetrievalTools(TrustedScope(('academic-demo',),(doc,)),budget,retriever,RAGOptions())
    invalid=[]
    for name,args in [('search_text',{'query':'Question témoin','groups':['admin']}),('search_similar_images',{'query':'Image témoin','path':'model-selected.png'})]:
        rejected=False
        try:gateway.tools[name].invoke(args,config={'callbacks':[]})
        except ValidationError:rejected=True
        invalid.append({'tool':name,'extra_argument_keys':sorted(set(args)-{'query'}),'rejected':rejected,'inference_calls_after':budget.model_calls})
    query='Combien de couches contient l’encodeur du Transformer ?'
    first=gateway.tools['search_text'].invoke({'query':query},config={'callbacks':[]})
    calls_after_first=budget.model_calls
    repeated=False
    try:gateway.tools['search_text'].invoke({'query':query},config={'callbacks':[]})
    except BoundaryError as exc:
        repeated=str(exc)=='duplicate_tool_call'
    output={'kind':'actual_boundary_invocations_not_model_selected','invalid_arguments':invalid,'first_result':first,'duplicate_rejected':repeated,'inference_calls_after_first':calls_after_first,'inference_calls_after_repeat':budget.model_calls,'traces':gateway.traces,'budget':budget.public(),'checks':{'invalid_arguments_rejected_before_inference':all(r['rejected'] and r['inference_calls_after']==0 for r in invalid),'second_retrieval_not_executed':repeated and budget.model_calls==calls_after_first}}
    (ROOT/'results/p5_boundary_controls.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('real-boundary-controls','Vrais @tool : arguments de permissions/chemin rejetés avant inférence ; une recherche BGE puis doublon bloqué sans seconde inférence.',files=['scripts/verify_p5_boundaries.py','results/p5_boundary_controls.json'],tests=output['checks'])
    print(json.dumps(output,ensure_ascii=True))


if __name__=='__main__':
    with tracing_context(enabled=False):main()
