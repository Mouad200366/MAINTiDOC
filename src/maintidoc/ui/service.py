"""Adaptateur UI : périmètre serveur, uploads explicites, backend inchangé et sources vérifiées."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import threading
import time
import uuid

import httpx
import psycopg
from langsmith import tracing_context

from maintidoc.config import PROJECT_ROOT,load_settings
from maintidoc.indexing.embeddings import load_registry,bge_identity,visual_identity,description_identity
from maintidoc.indexing.store import VectorStore
from maintidoc.indexing.vectors import content_hash
from maintidoc.rag.repository import EvidenceRepository
from maintidoc.rag.schemas import RAGOptions,RAGAnswer
from maintidoc.rag.grounding import quote_error
from .uploads import DEMO_GROUPS,UISettings,UIError,controlled_path,store_pdf,validate_image_upload,validate_pdf_upload,validate_question

_UI_LOCK=threading.Lock()


@contextmanager
def exclusive_processing():
    if not _UI_LOCK.acquire(blocking=False):raise UIError('processing_busy')
    try:
        with tracing_context(enabled=False):yield
    finally:_UI_LOCK.release()


class UIService:
    """Aucune réponse n'est stockée dans cet objet partagé ; seuls config et verrou le sont."""
    def __init__(self,settings=None,store=None):
        self.settings=settings or UISettings()
        self.store=store or VectorStore()
        self.registry=load_registry()
        self.keys={'text':content_hash(bge_identity(self.registry)),'visual':content_hash(visual_identity(self.registry)),
                   'description':content_hash(description_identity(self.registry))}

    def busy(self):return _UI_LOCK.locked()

    def model_information(self):
        return {name:self.registry[name]['identifier'] for name in ['qwen','bge','clip_image','clip_text']}

    def health(self):
        output={'postgresql':False,'ollama':False,'models':False}
        try:
            args=self.store.settings.connection_kwargs();args['connect_timeout']=2
            with psycopg.connect(**args) as conn:
                row=conn.execute("SELECT (SELECT extversion FROM pg_extension WHERE extname='vector')").fetchone()
                output['postgresql']=bool(row and row[0])
        except Exception:pass
        try:
            with httpx.Client(timeout=1.5,trust_env=False) as client:
                response=client.get('http://127.0.0.1:11434/api/tags');response.raise_for_status()
                models={m['name']:m['digest'] for m in response.json()['models']}
                output['ollama']=True
                output['models']=all(models.get(self.registry[k]['identifier'])==self.registry[k]['digest'] for k in ['qwen','bge'])
        except Exception:pass
        return output

    def catalog(self):
        try:
            with self.store.connection() as conn:
                rows=conn.execute("SELECT e.element_id,e.document_id,e.element_role,e.page_number,e.extraction_status,"
                    "e.extracted_evidence->'component_element_ids' AS component_ids,d.source_filename,d.fingerprint "
                    "FROM maintidoc.elements e JOIN maintidoc.documents d USING(document_id) "
                    "WHERE e.authorized_access_groups && %s::text[] ORDER BY d.source_filename,e.element_id",(list(DEMO_GROUPS),)).fetchall()
                counts={}
                for kind,key in [('text',self.keys['text']),('visual',self.keys['visual'])]:
                    values=conn.execute(f"SELECT e.document_id,count(*) AS n FROM maintidoc.{kind}_vectors v "
                        "JOIN maintidoc.elements e USING(element_id) WHERE e.authorized_access_groups && %s::text[] AND v.model_key=%s GROUP BY e.document_id",(list(DEMO_GROUPS),key)).fetchall()
                    counts[kind]={r['document_id']:r['n'] for r in values}
                descriptions=conn.execute("SELECT s.element_id FROM maintidoc.description_sources s "
                    "JOIN maintidoc.descriptions d USING(cache_key) JOIN maintidoc.elements e ON e.element_id=s.element_id "
                    "WHERE e.authorized_access_groups && %s::text[] AND d.model_key=%s",(list(DEMO_GROUPS),self.keys['description'])).fetchall()
        except Exception:raise UIError('database_unavailable') from None
        by_doc={}
        described={r['element_id'] for r in descriptions}
        for row in rows:by_doc.setdefault(row['document_id'],[]).append(row)
        output=[]
        for doc,items in by_doc.items():
            first=items[0];roles=Counter(r['element_role'] for r in items)
            covered={eid for r in items for eid in r.get('component_ids') or []}
            visual=[r for r in items if r['element_role'] in {'logical_figure','table'} or
                    (r['element_role']=='embedded_image' and r['element_id'] not in covered)]
            expected_text=roles['text_chunk']+roles['table']+len(visual)
            actual_text=counts['text'].get(doc,0);actual_visual=counts['visual'].get(doc,0)
            complete=expected_text>0 and actual_text>=expected_text and actual_visual>=len(visual) and all(r['element_id'] in described for r in visual)
            receipt=self._read_receipt(first['fingerprint'])
            output.append({'document_id':doc,'fingerprint':first['fingerprint'],'title':receipt.get('title') or first['source_filename'],
                'pages':len({r['page_number'] for r in items}),'elements':len(items),'text_vectors':actual_text,'visual_vectors':actual_visual,
                'expected_text_vectors':expected_text,'expected_visual_vectors':len(visual),'partial_elements':sum(r['extraction_status']=='partial' for r in items),
                'status':'indexed' if complete else 'partial'})
        return output

    def _receipt_path(self,digest):
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise UIError('unsafe_storage')
        return controlled_path(self.settings.upload_root,'pdf',digest,'receipt.json')

    def _read_receipt(self,digest):
        try:
            path=self._receipt_path(digest)
            data=json.loads(path.read_text(encoding='utf-8'))
            return data if data.get('fingerprint')==digest else {}
        except (OSError,ValueError):return {}

    def _save_receipt(self,details,**changes):
        path=self._receipt_path(details['fingerprint']);path.parent.mkdir(parents=True,exist_ok=True)
        receipt={**self._read_receipt(details['fingerprint']),**details,**changes}
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

    def _authorized_document(self,document_id):
        row=next((r for r in self.catalog() if r['document_id']==document_id),None)
        if row is None:raise UIError('document_unavailable')
        return row

    def index_pdf(self,data,filename,progress=None):
        details=validate_pdf_upload(data,filename,self.settings)
        progress=progress or (lambda event:None)
        started=time.perf_counter()
        with exclusive_processing():
            catalog=self.catalog()
            existing=next((r for r in catalog if r['fingerprint']==details['fingerprint']),None)
            if existing and existing['status']=='indexed':
                progress({'stage':'duplicate','status':'complete'})
                return {'status':'already_indexed','document_id':existing['document_id'],'document':existing,'seconds':round(time.perf_counter()-started,3),'generated_text_vectors':0,'generated_visual_vectors':0,'generated_descriptions':0}
            # Ne jamais remplacer les droits d'un ancien document lors d'une réimportation.
            with self.store.connection() as conn:
                global_row=conn.execute('SELECT document_id FROM maintidoc.documents WHERE fingerprint=%s',(details['fingerprint'],)).fetchone()
                if global_row:
                    foreign=conn.execute('SELECT count(*) AS n FROM maintidoc.elements WHERE document_id=%s AND NOT authorized_access_groups <@ %s::text[]',(global_row['document_id'],list(DEMO_GROUPS))).fetchone()['n']
                    if existing is None or foreign:raise UIError('document_unavailable')
            health=self.health()
            if not health['ollama']:raise UIError('ollama_unavailable')
            if not health['models']:raise UIError('models_unavailable')
            path=store_pdf(data,details,self.settings)
            self._save_receipt(details,state='processing',stage='validated')
            completed=False
            try:
                from maintidoc.ingestion.models import IngestionOptions,PIPELINE_VERSION,stable_id
                from maintidoc.ingestion.pipeline import ingest_pdf,verify_assets
                from importlib.metadata import version
                options=IngestionOptions(access_groups=DEMO_GROUPS,document_kind='uploaded_document')
                dependencies={'llama-index-core':version('llama-index-core'),'PyMuPDF':version('PyMuPDF')}
                profile=stable_id(PIPELINE_VERSION,options.to_dict(),dependencies)[:16]
                root=controlled_path(PROJECT_ROOT/'data/processed',details['fingerprint'][:16],profile)
                manifest_path=root/'manifest.json'
                reused=False
                if manifest_path.is_file():
                    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
                    reused=manifest.get('sha256')==details['fingerprint'] and verify_assets(root,manifest)['passed']
                if not reused:
                    progress({'stage':'ingestion','status':'started'})
                    root,manifest=ingest_pdf(path,PROJECT_ROOT/'data/processed',options)
                if not (manifest['text_chunk_count'] or manifest['embedded_image_count'] or manifest['logical_figure_count'] or manifest['table_count']):raise UIError('pdf_no_evidence')
                self._save_receipt(details,stage='ingested',manifest=(root/'manifest.json').relative_to(PROJECT_ROOT).as_posix())
                progress({'stage':'ingestion','status':'complete','pages':manifest['page_count'],'text_chunks':manifest['text_chunk_count'],'reused':reused})
                from maintidoc.indexing.pipeline import index_manifest
                def on_progress(event):
                    self._save_receipt(details,stage=event['stage'])
                    progress(event)
                result=index_manifest(root/'manifest.json',registry=self.registry,store=self.store,progress=on_progress)
                document=self._authorized_document(result['document_id'])
                summary={'status':'indexed','document_id':result['document_id'],'document':document,
                    'generated_text_vectors':result['stages']['bge']['generated_vectors'],'generated_visual_vectors':result['stages']['clip_image']['generated_vectors'],
                    'generated_descriptions':result['stages']['qwen']['generated'],'cached_text_vectors':result['stages']['bge']['cached_vectors'],
                    'seconds':round(time.perf_counter()-started,3),'ingestion_reused':reused}
                self._save_receipt(details,state='complete',stage='indexed',summary=summary)
                completed=True
                return summary
            except UIError:raise
            except Exception:raise UIError('index_failed') from None
            finally:
                if not completed:self._save_receipt(details,state='incomplete')

    def ask(self,question,document_id,mode,image_data=None,progress=None):
        question=validate_question(question)
        if mode not in {'Agentique','Classique'}:raise UIError('processing_failed')
        image=validate_image_upload(image_data,self.settings) if image_data is not None else None
        progress=progress or (lambda event:None)
        started=time.perf_counter();image_path=None
        with exclusive_processing():
            document=self._authorized_document(document_id)
            health=self.health()
            if not health['ollama']:raise UIError('ollama_unavailable')
            if not health['models']:raise UIError('models_unavailable')
            try:
                if image:
                    image_path=controlled_path(self.settings.upload_root,'request_images',uuid.uuid4().hex+'.'+image['extension'])
                    image_path.parent.mkdir(parents=True,exist_ok=True);image_path.write_bytes(image_data)
                progress({'stage':'question','mode':mode})
                options=RAGOptions()
                if mode=='Agentique':
                    from maintidoc.agents.pipeline import AgenticRAG
                    result=AgenticRAG(options,registry=self.registry,store=self.store).ask(question,DEMO_GROUPS,document_ids=[document_id],image_path=image_path)
                else:
                    result=self._classic(question,document_id,image_path,options)
                RAGAnswer.model_validate(result['response'])
                diag=result.get('diagnostics',{})
                error_types=[diag.get('error',{}).get('type','')]+[a.get('error_type','') for a in diag.get('generation',{}).get('attempts',[])]
                notice='model_timeout' if any('timeout' in name.casefold() for name in error_types) or diag.get('budget',{}).get('expired') else None
                result['ui']={'document_id':document_id,'mode':mode,'seconds':round(time.perf_counter()-started,3),'history_used_as_model_context':False,'notice':notice}
                return result
            except UIError:raise
            except (httpx.TimeoutException,TimeoutError):raise UIError('model_timeout') from None
            except Exception:raise UIError('processing_failed') from None
            finally:
                if image_path and image_path.exists():image_path.unlink()

    def _classic(self,question,document_id,image_path,options):
        from maintidoc.rag.pipeline import MultimodalRAG
        from maintidoc.rag.generation import GeneratorSession,safe_answer
        from maintidoc.agents.evidence import EvidenceGate
        from maintidoc.agents.pipeline import generation_audit,context_audit
        rag=MultimodalRAG(options,registry=self.registry)
        prepared=rag.prepare_many([question],DEMO_GROUPS,image_paths=[image_path],document_id=document_id)[0]
        if prepared.preflight_answer:
            return {'response':prepared.preflight_answer.model_dump(),'diagnostics':{'retrieved_evidence_ids':[],'branch':'application_preflight','generation':{'model_calls':0}}}
        gate=EvidenceGate();context=gate.filter_context(prepared.context)
        if not context.bindings:
            return {'response':safe_answer('Aucune preuve autorisée et sûre disponible.').model_dump(),'diagnostics':{'retrieved_evidence_ids':[],'security':gate.public(),'generation':{'model_calls':0}}}
        session=GeneratorSession(self.registry,options)
        try:response,diag=session.generate(context,DEMO_GROUPS)
        finally:session.close()
        response,policy=gate.filter_response(response)
        return {'response':response.model_dump(),'diagnostics':{'retrieved_evidence_ids':prepared.diagnostics['retrieved_evidence_ids'],'context':context_audit(context),'generation':generation_audit(diag),'security':gate.public(),'output_policy':policy}}

    def sources(self,result,document_id):
        # Ignorer tous les noms/pages/chemins générés : réhydrater les métadonnées côté serveur.
        document=self._authorized_document(document_id)
        response=RAGAnswer.model_validate(result['response'])
        selected=set(result.get('diagnostics',{}).get('context',{}).get('selected_evidence_ids',[]))
        retrieved=set(result.get('diagnostics',{}).get('retrieved_evidence_ids',[]))
        ids=list(dict.fromkeys(c.evidence_id for c in response.citations))
        if not set(ids)<=selected & retrieved:raise UIError('source_unavailable')
        repository=EvidenceRepository(self.registry,self.store)
        rows=repository.hydrate(ids,DEMO_GROUPS)
        cards=[]
        for eid in ids:
            row=rows.get(eid)
            if row is None or row['document_id']!=document_id or not set(row['authorized_access_groups']) & set(DEMO_GROUPS):raise UIError('source_unavailable')
            image=None
            if row.get('visual_asset_path'):
                try:
                    path=repository.asset(row)
                    data=path.read_bytes()
                    validate_image_upload(data,self.settings)
                    image=data
                except Exception:raise UIError('source_unavailable') from None
            quotations=[c for c in response.citations if c.evidence_id==eid and c.claim_type=='documented_fact' and c.source_quote]
            if any(quote_error(c,row) for c in quotations):raise UIError('source_unavailable')
            cards.append({'verified_quotes':[c.source_quote for c in quotations],'evidence_id':eid,'document_title':document['title'],'page':row['page_number'],'type':row['element_type'],
                'status':row['extraction_status'],'excerpt':(row.get('source_text') or row.get('caption') or '')[:1400],
                'image':image,'claims':[c.claim for c in response.citations if c.evidence_id==eid]})
        return cards
