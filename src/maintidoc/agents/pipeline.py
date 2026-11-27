"""Recherche agentique bornée puis génération P4 à partir des seules preuves autorisées."""
from hashlib import sha256
import threading
import time

from langsmith import tracing_context

from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.retrieval import Retriever
from maintidoc.indexing.resources import ResourceMonitor
from maintidoc.indexing.store import VectorStore
from maintidoc.rag.generation import GeneratorSession,safe_answer
from maintidoc.rag.pipeline import MultimodalRAG
from maintidoc.rag.repository import EvidenceRepository
from maintidoc.rag.schemas import RAGOptions
from .clients import BudgetedOllamaClient
from .evidence import EvidenceGate
from .planner import NativeToolPlanner
from .policy import AgentLimits,BoundaryError,BudgetExceeded,RequestBudget,SearchArguments,TrustedScope,ValidatedImage
from .tools import BoundRetrievalTools,ScopedRepository

_REQUEST_LOCK=threading.Lock()


def generation_audit(diag):
    """Ne persister ni texte source, ni sortie brute, ni raisonnement caché."""
    output={key:value for key,value in diag.items() if key!='attempts'}
    output['attempts']=[]
    for attempt in diag.get('attempts',[]):
        clean={key:value for key,value in attempt.items() if key!='raw_output'}
        if 'raw_output' in attempt:clean['output_sha256']=sha256(attempt['raw_output'].encode()).hexdigest()
        output['attempts'].append(clean)
    return output


def context_audit(context):
    return {'selected_evidence_ids':list(context.bindings),'context_chars':context.context_chars,
            'image_count':len(context.images),'images':context.image_info,
            'extraction_status':{r['evidence_id']:r['extraction_status'] for r in context.records}}


class AgenticRAG:
    def __init__(self,options=None,limits=None,registry=None,store=None,planner=None):
        self.options=options or RAGOptions()
        self.limits=limits or AgentLimits()
        self.registry=registry if registry is not None else load_registry()
        self.store=store or VectorStore()
        self.planner=planner or NativeToolPlanner(self.registry,self.options)

    def resolve_documents(self,groups,document_ids):
        if not groups:return ()
        with self.store.connection() as conn:
            rows=conn.execute('SELECT DISTINCT document_id FROM maintidoc.elements WHERE authorized_access_groups && %s::text[] ORDER BY document_id',(list(groups),)).fetchall()
        allowed={r['document_id'] for r in rows}
        if document_ids is not None:
            requested=tuple(dict.fromkeys(document_ids))
            if not requested or not set(requested)<=allowed:raise BoundaryError('requested_document_scope_not_authorized')
            return requested
        return tuple(sorted(allowed))

    def ask(self,question,groups,*,document_ids=None,image_path=None):
        budget=RequestBudget(self.limits)
        diagnostics={'phase_order':[],'tools':[],'external_tracing':False,'native_tool_calling':True}
        response=safe_answer('La recherche n’a pas produit de preuves utilisables.')
        gate=EvidenceGate()
        lock_held=False
        started=time.perf_counter()
        with ResourceMonitor() as monitor,tracing_context(enabled=False):
            try:
                lock_held=_REQUEST_LOCK.acquire(timeout=max(.001,budget.remaining))
                if not lock_held:raise BudgetExceeded('request_lock_timeout')
                budget.check('request_start')
                docs=self.resolve_documents(groups,document_ids)
                image=ValidatedImage.from_path(image_path) if image_path is not None else None
                scope=TrustedScope(tuple(dict.fromkeys(groups)),docs,image)
                if not docs:
                    response=safe_answer('Aucune preuve accessible dans le périmètre autorisé.')
                    diagnostics['branch']='authorization_preflight'
                else:
                    retriever=Retriever(self.registry,self.store,bge_client_factory=lambda:BudgetedOllamaClient(budget,purpose='bge_embedding'))
                    repository=ScopedRepository(EvidenceRepository(self.registry,self.store),scope)
                    rag=MultimodalRAG(self.options,self.registry,retriever,repository)
                    preflight=rag.preflight(question,scope.groups,image.path if image else None)
                    if preflight:
                        response=preflight;diagnostics['branch']='application_preflight'
                    else:
                        gateway=BoundRetrievalTools(scope,budget,retriever,self.options)
                        diagnostics['tools']=gateway.traces
                        diagnostics['phase_order'].append('planner')
                        phase=time.perf_counter()
                        calls,plan_diag=self.planner.select(question,gateway,budget)
                        diagnostics['planner']={**plan_diag,'wall_seconds':round(time.perf_counter()-phase,3)}
                        diagnostics['phase_order'].append('planner_unloaded')
                        budget.check('before_tools')
                        # Une seule sélection native, aucune boucle modèle sur les résultats d'outils.
                        if len(calls)>self.limits.max_tool_calls:raise BoundaryError('selected_tool_count_exceeded')
                        for call in calls:
                            if call['name'] not in gateway.tools:raise BoundaryError('unavailable_tool')
                            SearchArguments.model_validate(call['args'])
                        for call in calls:
                            budget.check('before_tool')
                            gateway.tools[call['name']].invoke(call['args'],config={'callbacks':[]})
                        diagnostics['phase_order'].append('retrieval_encoders_released')
                        budget.check('context')
                        phase=time.perf_counter()
                        prepared=rag.from_rankings(question,scope.groups,gateway.rankings,image_path=image.path if image else None)
                        context=gate.filter_context(prepared.context)
                        diagnostics['context']=context_audit(context)
                        diagnostics['retrieved_evidence_ids']=prepared.diagnostics['retrieved_evidence_ids']
                        diagnostics['fusion']=prepared.diagnostics['fusion']
                        diagnostics['context_wall_seconds']=round(time.perf_counter()-phase,3)
                        diagnostics['database_reads_completed_before_generation']=True
                        diagnostics['phase_order'].append('database_reads_closed')
                        if not context.bindings:
                            response=safe_answer('Aucune preuve autorisée et sûre après contrôle applicatif.')
                            diagnostics['branch']='empty_or_quarantined_evidence'
                        else:
                            if image:image.verify_unchanged()
                            budget.check('before_generation')
                            diagnostics['phase_order'].append('generation')
                            session=GeneratorSession(self.registry,self.options,client=BudgetedOllamaClient(budget,purpose='final_generation'))
                            phase=time.perf_counter()
                            try:
                                response,gen=session.generate(context,scope.groups)
                            finally:session.close()
                            diagnostics['generation']={**generation_audit(gen),'wall_seconds_including_cleanup':round(time.perf_counter()-phase,3),'cleanup_error':session.cleanup_error}
                            response,decision=gate.filter_response(response)
                            diagnostics['output_policy']=decision
                            budget.check('generation_completed')
                            diagnostics['branch']='evidence_generation'
            except Exception as exc:
                reason=str(exc) if isinstance(exc,BoundaryError) else 'invalid_arguments_or_local_processing_error'
                diagnostics['error']={'type':type(exc).__name__,'reason':reason}
                diagnostics['branch']='controlled_fallback'
                response=safe_answer('Traitement arrêté par les limites ou les contrôles applicatifs.')
            finally:
                if lock_held:_REQUEST_LOCK.release()
        # Le nettoyage et l'échantillonnage font aussi partie du temps rapporté.
        if budget.remaining<=0:
            response=safe_answer('Budget automatique de traitement dépassé ; aucun traitement supplémentaire autorisé.')
            diagnostics['branch']='processing_budget_fallback'
        diagnostics.update({'security':gate.public(),'budget':budget.public(),'resources':monitor.evidence(),'total_seconds':round(time.perf_counter()-started,3)})
        return {'response':response.model_dump(),'diagnostics':diagnostics}
