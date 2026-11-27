"""Checkpoint P6 incrémental, sans réponse sensible ni chemin machine."""
from datetime import datetime,timezone
import json
from maintidoc.config import PROJECT_ROOT


def checkpoint(identifier,summary,files=(),tests=None,remaining=None,status=None):
    path=PROJECT_ROOT/'results/p6_progress.json'
    state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'milestone':'P6','completed':[],'remaining':[]}
    entry={'id':identifier,'summary':summary,'changed_files':list(files),'tests':tests or {},'completed_at_utc':datetime.now(timezone.utc).isoformat()}
    state['completed']=[v for v in state['completed'] if v['id']!=identifier]+[entry]
    if remaining is not None:state['remaining']=list(remaining)
    state['updated_at_utc']=entry['completed_at_utc']
    state['implementation_status']=status or summary
    state['status']='complete' if not state['remaining'] else 'in_progress'
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)
    return state
