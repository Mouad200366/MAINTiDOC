"""Contrôles conservateurs de suffisance ; ils ne prouvent pas l'entailment sémantique."""
import json
import re
import unicodedata


def normalized(value):
    value=''.join(c for c in unicodedata.normalize('NFKD',value.casefold()) if unicodedata.category(c)!='Mn')
    return re.sub(r'\s+',' ',value).strip()


def primary_text(item):
    # Les descriptions générées et les métadonnées d'index ne sont pas des preuves primaires.
    return ' '.join([item.get('source_text') or '',item.get('caption') or '',
                     json.dumps(item.get('extracted_evidence',{}).get('grid') or {},ensure_ascii=False)])


def missing_subject(context):
    # Références d'équipement explicites : pas de liste de réponses ou de machines d'évaluation.
    identifiers=re.findall(r'\b[A-Za-z]{1,8}[-_]\d{1,8}\b',context.question)
    originals=normalized(' '.join(primary_text(i) for i in context.bindings.values()))
    return bool(identifiers) and any(normalized(i) not in originals for i in identifiers)


def refusal_as_answer(draft):
    value=normalized(draft.answer)
    return bool(re.search(r"(?:aucun(?:e)?\s+(?:preuve|information|donnee|valeur)|(?:ne |n').{0,90}(?:pas|aucun).{0,70}(?:document|mentionn|fourni|disponib|determin)|(?:not|no).{0,30}(?:documented|provided|evidence)|insuffisan.{0,30}(?:preuve|information)|(?:preuve|information|donnee).{0,30}insuffisan)",value))


def quote_error(citation,item,*,require_quote=False):
    if citation.claim_type!='documented_fact':return None
    quote=citation.source_quote
    if not quote:return 'missing_primary_quote' if require_quote else None
    if len(quote.strip())<8 or normalized(quote) not in normalized(primary_text(item)):
        return 'quote_not_in_primary_evidence'
    # Une valeur numérique ne peut pas provenir seulement d'une description secondaire.
    numbers=lambda text:set(re.findall(r'(?<!\w)\d+(?:[.,]\d+)?',normalized(text).replace(',','.')))
    claim=re.sub(r'\b(?:page|figure|tableau|table)\s+\d+','',citation.claim,flags=re.I)
    if not numbers(claim)<=numbers(quote):return 'claim_number_absent_from_quote'
    return None


def answer_number_error(draft):
    facts=[c for c in draft.citations if c.claim_type=='documented_fact']
    if not facts or any(c.claim_type=='visual_observation' for c in draft.citations):return None
    if not all(c.source_quote for c in facts):return None
    text=re.sub(r'\b(?:page|figure|tableau|table)\s+\d+','',draft.answer,flags=re.I)
    text=re.sub(r'(?m)^\s*\d+[.)]\s+','',text)
    text=re.sub(r'\b[0-9a-f]{32}\b','',text,flags=re.I)
    numbers=lambda value:set(re.findall(r'(?<!\w)\d+(?:[.,]\d+)?',normalized(value).replace(',','.')))
    return 'answer_number_absent_from_quotes' if not numbers(text)<=numbers(' '.join(c.source_quote for c in facts)) else None
