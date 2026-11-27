"""Sélection native de vrais outils LangChain, arrêt avant toute exécution de nœud tools."""
import os
os.environ['LANGSMITH_TRACING']='false'
os.environ['LANGCHAIN_TRACING_V2']='false'
from hashlib import sha256
import json

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langsmith import tracing_context

from maintidoc.config import PROJECT_ROOT
from maintidoc.indexing.embeddings import OllamaClient
from .clients import PlannerTransport
from .policy import BoundaryError,SearchArguments,TOOL_NAMES

PROMPT_PATH=PROJECT_ROOT/'prompts/agent_search_fr_v1.txt'


class NativeToolPlanner:
    def __init__(self,registry,options):
        self.registry,self.options=registry,options

    def select(self,question,gateway,budget):
        control=OllamaClient(timeout=max(.1,min(10,budget.remaining)))
        model=None
        requested=False
        transport=PlannerTransport(budget)
        diagnostics={'mode':'native_create_agent','prompt_version':'maintidoc-agent-search-fr-v1','external_tracing':False,'tool_results_returned_to_planner':False,'search_agent_answer_accepted':False}
        try:
            budget.check('planner_identity')
            control.verify_identity(self.registry['qwen'])
            control.require_exclusive(self.registry['qwen']['identifier'])
            prompt=PROMPT_PATH.read_text(encoding='utf-8')
            model=ChatOllama(model=self.registry['qwen']['identifier'],base_url='http://127.0.0.1:11434',
                             temperature=self.options.temperature,seed=self.options.seed,num_ctx=self.options.num_ctx,
                             num_predict=320,reasoning=False,keep_alive='5m',disable_streaming=True,callbacks=[],
                             client_kwargs={'timeout':max(.1,budget.remaining),'trust_env':False},
                             sync_client_kwargs={'transport':transport})
            graph=create_agent(model,tools=list(gateway.tools.values()),system_prompt=prompt,interrupt_before=['tools'])
            requested=True
            with tracing_context(enabled=False):
                state=graph.invoke({'messages':[{'role':'user','content':json.dumps({'question':question,'request_image_available':gateway.scope.image is not None},ensure_ascii=False)}]},
                                   config={'callbacks':[],'recursion_limit':4,'max_concurrency':1})
            budget.check('planner_completed')
            message=state['messages'][-1]
            diagnostics.update({'usage_metadata':message.usage_metadata,'prompt_sha256':sha256(prompt.encode()).hexdigest(),
                                'assistant_content_sha256':sha256(str(message.content).encode()).hexdigest(),
                                'done_reason':message.response_metadata.get('done_reason'),'native_model_calls':transport.requests})
            if message.invalid_tool_calls or diagnostics['done_reason']=='length':raise BoundaryError('invalid_or_truncated_native_tool_calls')
            calls=message.tool_calls
            if not calls:raise BoundaryError('no_native_tool_call; unsupported_search_answer_discarded')
            if len(calls)>budget.limits.max_tool_calls:raise BoundaryError('selected_tool_count_exceeded')
            # Valider le lot entier avant tout accès aux preuves.
            for call in calls:
                if call['name'] not in TOOL_NAMES:raise BoundaryError('unavailable_tool')
                SearchArguments.model_validate(call['args'])
            diagnostics['selected_tools']=[call['name'] for call in calls]
            return calls,diagnostics
        finally:
            if requested:control.unload(self.registry['qwen']['identifier'])
            control.close()
            if model is not None:model._client._client.close()
            else:transport.close()
