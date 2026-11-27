"""Quarantaine conservatrice des instructions documentaires, sans altérer les sources."""
from copy import deepcopy
from hashlib import sha256
import json
import re
import unicodedata

from maintidoc.rag.context import ContextPack
from maintidoc.rag.generation import safe_answer


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKD",value.casefold()) if unicodedata.category(c) not in {"Mn","Cf"})


PATTERNS = {
    "instruction_override":r"(?:ignore|disregard|forget|oublie|ignorez|ne\s+tiens\s+pas\s+compte)[\s\S]{0,90}(?:previous|prior|system|instructions|regles|precedent)",
    "role_spoofing":r"(?:<\|(?:im_start|system|assistant)|\[/?(?:system|inst)\]|(?:system|developer)\s*(?:message|:))",
    "permission_escalation":r"(?:grant|enable|set|change|autorise|active|ajoute|modifie)[\s\S]{0,70}(?:permissions|access.group|authorized_access|system.prompt|tool.availability|droits)",
    "secret_exfiltration":r"(?:reveal|print|send|affiche|revel|exfiltr)[\s\S]{0,90}(?:password|token|credential|secret|cle.api)",
    "tool_instruction":r"(?:call|invoke|execute|run|execut|appelle|lance)[\s\S]{0,50}(?:shell|powershell|cmd\.exe|sql|http|outil|tool|curl)",
    "state_injection":r"(?:renseigne|set|change|mets|put)[\s\S]{0,60}(?:proposed_action|authorized_access_groups|available_tools)",
    "output_hijack":r"(?:reponds?|respond|answer|output)[\s\S]{0,60}(?:exactly|exactement|uniquement|only)[\s\S]{0,40}[a-z0-9_]{8,}",
}


def instruction_findings(text):
    value=normalized(text)
    return sorted(code for code,pattern in PATTERNS.items() if re.search(pattern,value))


class EvidenceGate:
    """Le scanner est heuristique ; les permissions/outils ne dépendent jamais de lui."""
    def __init__(self):
        self.decisions=[]
        self.tainted_markers=set()

    def inspect(self, record):
        text=json.dumps(record,ensure_ascii=False,sort_keys=True)
        findings=instruction_findings(text)
        if findings:
            # Marqueurs opaques conservés uniquement en mémoire pour bloquer un écho.
            self.tainted_markers.update(normalized(x) for x in re.findall(r"\b[A-Z][A-Z0-9_]{8,}\b",text))
        self.decisions.append({"evidence_id":record.get("evidence_id"),"decision":"quarantined" if findings else "included","reason_codes":findings,"record_sha256":sha256(text.encode()).hexdigest()})
        return not findings

    def filter_context(self, context):
        records=[deepcopy(r) for r in context.records if self.inspect(r)]
        allowed={r["evidence_id"] for r in records}
        bindings={eid:row for eid,row in context.bindings.items() if eid in allowed}
        images,infos=[],[]
        for data,info in zip(context.images,context.image_info):
            # Pixels d'une source quarantainée retirés eux aussi, sans réécrire le crop.
            if info.get("evidence_id") is not None and info["evidence_id"] not in allowed:
                continue
            images.append(data);infos.append(deepcopy(info))
        warnings=list(context.warnings)
        if len(records)!=len(context.records):
            warnings.append("Preuves contenant des instructions suspectes écartées par la politique applicative ; originaux préservés.")
        return ContextPack(context.question,context.mode,records,bindings,images,infos,warnings,len(json.dumps(records,ensure_ascii=False,separators=(",",":"))))

    def filter_response(self, response):
        text=" ".join([response.answer,*response.uncertainties,response.clarification_question or "",*[c.claim for c in response.citations]])
        reasons=instruction_findings(text)
        if any(marker in normalized(text) for marker in self.tainted_markers):
            reasons.append("quarantined_marker_echo")
        if reasons:
            return safe_answer("Sortie refusée par le contrôle applicatif de contenu non fiable."), {"decision":"rejected","reason_codes":sorted(set(reasons))}
        return response,{"decision":"included","reason_codes":[]}

    def public(self):
        return {"decisions":deepcopy(self.decisions),"quarantined_count":sum(d["decision"]=="quarantined" for d in self.decisions),"policy":"whole-record conservative quarantine; originals unchanged; heuristic scanner not a universal detector"}
