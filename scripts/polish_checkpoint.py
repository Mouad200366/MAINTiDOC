"""Checkpoint de finition, indépendant du bilan expérimental P7-A."""
from datetime import datetime,timezone
import json
from maintidoc.config import PROJECT_ROOT


def checkpoint(identifier,summary,files=(),tests=None,remaining=None):
    path=PROJECT_ROOT/'results/final_polish_progress.json'
    value=json.loads(path.read_text(encoding='utf-8'))
    entry={'id':identifier,'status':'complete','summary':summary,'files':list(files),'tests':tests or {},'at_utc':datetime.now(timezone.utc).isoformat()}
    value['completed']=[e for e in value['completed'] if e['id']!=identifier]+[entry]
    if remaining is not None:value['remaining']=list(remaining)
    value['updated_at_utc']=entry['at_utc'];value['status']='complete' if not value['remaining'] else 'in_progress'
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temporary.replace(path)
    return value
