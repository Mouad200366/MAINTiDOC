"""Prepare les rapports publics sans republier les preuves documentaires tierces.

Les originaux doivent etre archives au prealable dans results/private/ avec
un archive_manifest.json. Aucun modele, service ou telechargement n'est utilise.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess

import pymupdf
from maintidoc.config import PROJECT_ROOT as ROOT

ARCHIVE=ROOT/'results/private/p7b_pre_sanitization'
MARKER='Extrait documentaire conservé localement ; non redistribué.'


def digest(value):
    return sha256(value).hexdigest()


def tokens(value):
    return re.findall(r'\w+',value.casefold())


def leaves(value,path=''):
    if isinstance(value,dict):
        for key,item in value.items():yield from leaves(item,path+'/'+key)
    elif isinstance(value,list):
        for i,item in enumerate(value):yield from leaves(item,path+'/'+str(i))
    else:yield path,value


def verify_archive():
    manifest=json.loads((ARCHIVE/'archive_manifest.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        assert digest((ARCHIVE/row['path']).read_bytes())==row['sha256'],'Private original altered'
    assert subprocess.run(['git','check-ignore','--quiet',str(ARCHIVE/'archive_manifest.json')],cwd=ROOT).returncode==0
    return manifest


def main():
    manifest=verify_archive()
    with pymupdf.open(ROOT/'data/raw/attention is all you need.pdf') as pdf:
        pages=[tokens(page.get_text()) for page in pdf]
    sequences={tuple(page[i:i+8]) for page in pages for i in range(len(page)-7)}
    def matches(text):
        words=tokens(text)
        return any(tuple(words[i:i+8]) in sequences for i in range(len(words)-7))
    reviewed=[];changed=[]
    for original in manifest['files']:
        name=original['path']
        if not (name.startswith('results/') and name.endswith('.json')) or name.startswith('results/p7b_'):continue
        source=json.loads((ARCHIVE/name).read_text(encoding='utf-8-sig'))
        removed=[]
        def redact(value,path,reason):
            removed.append({'pointer':path,'reason':reason,'original_value_sha256':digest(json.dumps(value,ensure_ascii=False,sort_keys=True).encode())})
            return MARKER
        def walk(value,path='',synthetic=False):
            if isinstance(value,dict):
                synthetic=synthetic or value.get('synthetic_fixture') is True or 'prompt_injection' in path
                result={}
                for key,item in value.items():
                    pointer=path+'/'+key
                    primary=name in {'results/p3_verification.json','results/p4_verification.json'} and not synthetic
                    if primary and key in {'caption_original','caption','excerpt','extracted_text'} and isinstance(item,str) and item:
                        result[key]=redact(item,pointer,'Third-party primary documentary text')
                    elif primary and '/available_structured_rows' in path and key in {'rows','spanning_cells','headers','column_headers'} and item:
                        result[key]=redact(item,pointer,'Third-party table content; surrounding extraction metrics preserved')
                    else:result[key]=walk(item,pointer,synthetic)
                return result
            if isinstance(value,list):return [walk(item,path+'/'+str(i),synthetic) for i,item in enumerate(value)]
            if isinstance(value,str) and not synthetic and matches(value):
                return redact(value,path,'Verbatim sequence from third-party PDF, including reproduced generated claims')
            return value
        public=walk(source)
        excluded=[r['pointer'] for r in removed]
        new_leaves=dict(leaves(public))
        preserved=0
        for path,value in leaves(source):
            if any(path==p or path.startswith(p+'/') for p in excluded):continue
            assert path in new_leaves and new_leaves[path]==value,'Historical non-documentary value changed'
            preserved+=1
        reviewed.append(name)
        if removed:
            public['_public_report_sanitization']={'method':'Documentary fields omitted for source publication; full byte-identical original retained privately.','marker':MARKER,'removed_field_count':len(removed),'original_report_sha256':original['sha256'],'historical_non_documentary_values_unchanged':True,'note':'Public report is not a replacement for primary evidence during offline citation revalidation.'}
            (ROOT/name).write_text(json.dumps(public,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            changed.append({'file':name,'removed_fields':len(removed),'original_sha256':original['sha256'],'public_sha256':digest((ROOT/name).read_bytes()),'unchanged_scalar_leaves_outside_removed_documentary_fields':preserved,'removed_field_details':removed})
    summary={'private_archive':'results/private/p7b_pre_sanitization','archive_manifest_sha256':digest((ARCHIVE/'archive_manifest.json').read_bytes()),'archive_files_verified':len(manifest['files']),'reviewed_reports':reviewed,'sanitized_files':changed,'removed_documentary_fields':sum(row['removed_fields'] for row in changed),'numerical_experimental_metrics_and_historical_outcomes_preserved':True,'new_inference':0}
    (ROOT/'results/p7b_sanitization.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'sanitized_files':{r['file']:r['removed_fields'] for r in changed},'removed_fields':summary['removed_documentary_fields'],'originals_verified':len(manifest['files']),'historical_values_preserved':True}))


if __name__=='__main__':main()
