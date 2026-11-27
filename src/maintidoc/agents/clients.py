"""Transports locaux bornés ; aucun endpoint choisi par le modèle."""
import json
import httpx

from maintidoc.indexing.embeddings import OllamaClient
from .policy import BoundaryError


class BudgetedOllamaClient(OllamaClient):
    def __init__(self,budget,*,purpose,transport=None):
        self.budget,self.purpose=budget,purpose
        super().__init__(transport=transport,timeout=max(.1,min(30,budget.remaining)))

    def request(self,endpoint,payload=None):
        inference=bool(payload and ((endpoint=='/api/embed' and payload.get('input')) or
                                    (endpoint=='/api/chat' and payload.get('messages'))))
        if inference:
            self.budget.reserve_model(self.purpose)
            self.client.timeout=httpx.Timeout(max(.1,self.budget.remaining))
        else:
            # Contrôles et déchargement restent autorisés après expiration pour libérer le GPU.
            self.client.timeout=httpx.Timeout(10)
        result=super().request(endpoint,payload)
        if inference:self.budget.check(self.purpose)
        return result


class PlannerTransport(httpx.BaseTransport):
    def __init__(self,budget,delegate=None):
        self.budget=budget
        self.delegate=delegate or httpx.HTTPTransport()
        self.requests=0

    def handle_request(self,request):
        if request.url.host!='127.0.0.1' or request.url.port!=11434 or request.url.path!='/api/chat' or request.method!='POST':
            raise BoundaryError('planner_network_boundary')
        self.budget.reserve_model('search_planner')
        self.requests+=1
        timeout=max(.1,self.budget.remaining)
        request.extensions['timeout']={key:timeout for key in ['connect','read','write','pool']}
        return self.delegate.handle_request(request)

    def close(self):
        self.delegate.close()
