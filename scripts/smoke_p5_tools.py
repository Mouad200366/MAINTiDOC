"""Sonde réelle minimale : appel natif Qwen, outil synthétique sans effet de bord."""
import os
os.environ['LANGSMITH_TRACING']='false'
os.environ['LANGCHAIN_TRACING_V2']='false'
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,time

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langsmith import tracing_context

from maintidoc.config import PROJECT_ROOT
from maintidoc.agents.policy import SearchArguments
from maintidoc.indexing.embeddings import OllamaClient,load_registry
from maintidoc.indexing.resources import ResourceMonitor
from p5_checkpoint import checkpoint


def main():
    registry=load_registry();client=OllamaClient(timeout=60)
    report={'recorded_at_utc':datetime.now(timezone.utc).isoformat(),'model':registry['qwen'],'external_tracing':False,'native_tool_call_success':False,'tool_executions':[]}
    model=None
    @tool(args_schema=SearchArguments)
    def lookup_fixture(query:str)->dict:
        """Lire la fixture synthétique de liaison, sans document ni accès réseau."""
        report['tool_executions'].append({'tool':'lookup_fixture','query_sha256':sha256(query.encode()).hexdigest()})
        return {'fixture':'synthetic-read-only','value':7}
    try:
        client.verify_identity(registry['qwen']);client.require_exclusive(registry['qwen']['identifier'])
        model=ChatOllama(model=registry['qwen']['identifier'],base_url='http://127.0.0.1:11434',temperature=0,seed=42,num_ctx=4096,num_predict=192,reasoning=False,keep_alive='5m',disable_streaming=True,client_kwargs={'timeout':60,'trust_env':False},callbacks=[])
        graph=create_agent(model,tools=[lookup_fixture],system_prompt='Tu es une sonde de liaison. Appelle lookup_fixture pour lire la fixture demandée. Aucun autre outil ni réponse finale.',interrupt_before=['tools'])
        started=time.perf_counter()
        with ResourceMonitor() as monitor,tracing_context(enabled=False):
            state=graph.invoke({'messages':[{'role':'user','content':'Lis la fixture avec lookup_fixture et query = test de liaison.'}]},config={'callbacks':[],'recursion_limit':4,'max_concurrency':1})
            message=state['messages'][-1]
            calls=message.tool_calls
            report['native_calls']=[{'name':c['name'],'args':c['args']} for c in calls]
            report['usage_metadata']=message.usage_metadata
            report['assistant_content_sha256']=sha256(str(message.content).encode()).hexdigest()
            report['selected_tool_count']=len(calls)
            if len(calls)!=1 or calls[0]['name']!='lookup_fixture':raise ValueError('expected_single_native_tool_call')
            SearchArguments.model_validate(calls[0]['args'])
            result=lookup_fixture.invoke(calls[0]['args'],config={'callbacks':[]})
            report['actual_tool_result']=result
            report['native_tool_call_success']=result=={'fixture':'synthetic-read-only','value':7}
        report['resources']=monitor.evidence();report['wall_seconds']=round(time.perf_counter()-started,3)
    except Exception as exc:
        report['error']={'type':type(exc).__name__,'message':str(exc)[:350]}
    finally:
        try:client.unload(registry['qwen']['identifier'])
        except Exception as exc:report['cleanup_error']=type(exc).__name__
        client.close()
        if model is not None:
            model._client._client.close()
    (PROJECT_ROOT/'results/p5_native_smoke.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('native-smoke','Sonde native réellement exécutée ; succès ou échec conservé sans substitution silencieuse.',files=['scripts/smoke_p5_tools.py','results/p5_native_smoke.json'],tests={'native_success':report['native_tool_call_success']})
    print(json.dumps(report,ensure_ascii=True))


if __name__=='__main__':main()
