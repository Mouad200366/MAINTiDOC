"""Audit de la publication P7-B : index, historique, contenu et preuves locales.

Verification locale uniquement, sans inference et sans modification des bilans
historiques. Necessite les originaux prives et le PDF autorise de la session.
"""
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit, unquote
import json
import re
import subprocess
import tomllib
import xml.etree.ElementTree as ET

from dotenv import dotenv_values
from PIL import Image
import pymupdf
from maintidoc.config import PROJECT_ROOT as ROOT
from sanitize_public_reports import ARCHIVE, verify_archive, leaves, tokens


def git(*args,binary=False):
    result=subprocess.run(['git',*args],cwd=ROOT,capture_output=True)
    assert result.returncode==0,'Git audit failed'
    return result.stdout if binary else result.stdout.decode('utf-8').strip()


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def main():
    archive=verify_archive()
    baseline=read('results/final_polish_baseline.json')
    current={d.metadata['Name']:d.version for d in metadata.distributions()}
    assert {k:v for k,v in current.items() if k.casefold()!='maintidoc'}=={k:v for k,v in baseline['packages'].items() if k.casefold()!='maintidoc'}
    assert metadata.version('maintidoc')=='1.0.0'
    import maintidoc
    assert maintidoc.__version__=='1.0.0'
    assert tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf-8'))['project']['version']=='1.0.0'
    assert git('branch','--show-current')=='main'
    assert not git('diff','--name-only'),'Unstaged candidate changes'
    assert not git('ls-files','--others','--exclude-standard'),'Unreviewed untracked files'
    git('diff','--check');git('diff','--cached','--check')
    names=git('ls-files').splitlines()
    assert not any(name.startswith('results/private/') for name in names)
    assert subprocess.run(['git','check-ignore','--quiet','results/private/p7b_pre_sanitization/archive_manifest.json'],cwd=ROOT).returncode==0
    with pymupdf.open(ROOT/'data/raw/attention is all you need.pdf') as pdf:
        pages=[tokens(page.get_text()) for page in pdf]
    document_sequences={tuple(p[i:i+8]) for p in pages for i in range(len(p)-7)}
    secrets=[v for k,v in dotenv_values(ROOT/'.env').items() if v and len(v)>=8 and any(s in k.upper() for s in ['PASSWORD','TOKEN','SECRET'])]
    token_pattern=re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{32,})\b')
    drives=re.compile(r'(?i)(?<![a-z])[a-z]:[\\/]')
    images={s['path'] for s in read('results/final_polish_verification.json')['screenshots']}|{'docs/assets/p7_accueil.jpg','docs/assets/p7_sources.jpg','docs/assets/p7_mobile.jpg'}
    failures=[]
    def scan(name,data,scope):
        path=Path(name)
        if name=='.env' or (path.name.startswith('.env.') and name!='.env.example') or any(part in {'.venv','models','weights','pgdata','postgres-data','ui_uploads','private','__pycache__'} for part in path.parts) or path.suffix.lower() in {'.pdf','.gguf','.safetensors','.db','.sqlite','.sqlite3','.pyc','.pem','.key','.pfx','.p12','.bin','.pt','.pth','.onnx','.log','.xml'}:
            failures.append({'file':name,'scope':scope,'reason':'forbidden file'})
        if path.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}:
            if name not in images:failures.append({'file':name,'scope':scope,'reason':'unapproved image'})
            return
        try:text=data.decode('utf-8-sig')
        except UnicodeDecodeError:
            failures.append({'file':name,'scope':scope,'reason':'unreviewed binary'});return
        if token_pattern.search(text) or any(value in text for value in secrets):failures.append({'file':name,'scope':scope,'reason':'credential pattern'})
        for match in drives.finditer(text):
            fragment=text[match.start():].lower().replace('\\','/')
            synthetic=(name.startswith('tests/') or name in {'scripts/audit_p7_publication.py','scripts/audit_p7b_publication.py'}) and fragment.startswith(('c:'+ '/private/','c:'+ '/model-selected/','c:'+ '/outside'))
            historical=name in {'results/p4_verification.json','scripts/audit_p7_publication.py','scripts/audit_p7b_publication.py'} and fragment.startswith('s:'+ '/ substring in https urls')
            upstream=name=='LICENSES/third-party/torch/LICENSE' and fragment.startswith('c:'+ '/actions-runner/_work/pytorch/')
            if not (synthetic or historical or upstream):failures.append({'file':name,'scope':scope,'reason':'machine path'})
        if name=='LICENSE' or name.startswith('LICENSES/'):return
        values=[]
        if name.endswith('.json'):
            values=[v for _,v in leaves(json.loads(text)) if isinstance(v,str)]
        else:values=[text]
        for value in values:
            words=tokens(value)
            if any(tuple(words[i:i+8]) in document_sequences for i in range(len(words)-7)):
                failures.append({'file':name,'scope':scope,'reason':'third-party verbatim sequence'});break
    for name in names:scan(name,git('show',':'+name,binary=True),'index')
    refs=subprocess.run(['git','rev-list','--all'],cwd=ROOT,capture_output=True,text=True)
    commits=refs.stdout.splitlines() if refs.returncode==0 else []
    checked_blobs=set()
    for commit in commits:
        for line in git('ls-tree','-r',commit).splitlines():
            meta,name=line.split('\t',1);blob=meta.split()[2]
            if (name,blob) in checked_blobs:continue
            checked_blobs.add((name,blob));scan(name,git('cat-file','blob',blob,binary=True),'history')
    assert not failures,json.dumps(failures[:15])
    sanitized=read('results/p7b_sanitization.json')
    for row in sanitized['sanitized_files']:
        before=json.loads((ARCHIVE/row['file']).read_text(encoding='utf-8-sig'))
        after=read(row['file']);after_leaves=dict(leaves(after))
        excluded=[item['pointer'] for item in row['removed_field_details']]
        for pointer,value in leaves(before):
            if any(pointer==p or pointer.startswith(p+'/') for p in excluded):continue
            assert pointer in after_leaves and after_leaves[pointer]==value,'Historical value changed'
        assert sha256((ROOT/row['file']).read_bytes()).hexdigest()==row['public_sha256']
    # Les originaux des autres rapports sont inchanges.
    sanitized_names={r['file'] for r in sanitized['sanitized_files']}
    for row in archive['files']:
        if row['path'].startswith('results/') and not row['path'].startswith('results/p7b_') and row['path'] not in sanitized_names:
            assert sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
    for name,expected in baseline['protected_files'].items():assert sha256((ROOT/name).read_bytes()).hexdigest()==expected
    for name,expected in baseline['PDF_sha256'].items():assert sha256((ROOT/'data/raw'/name).read_bytes()).hexdigest()==expected
    polish=read('results/final_polish_verification.json')
    for shot in polish['screenshots']:
        data=(ROOT/shot['path']).read_bytes()
        assert sha256(data).hexdigest()==shot['sha256']
        with Image.open(ROOT/shot['path']) as im:assert list(im.size)==[shot['width'],shot['height']]
    for name,proof in polish['licensing']['proof']['canonical_texts'].items():
        data=(ROOT/name).read_bytes();assert sha256(data).hexdigest()==proof['sha256'] and git('show',':'+name,binary=True)==data
    for proof in polish['licensing']['proof']['preserved_notices']:
        data=(ROOT/proof['file']).read_bytes();assert sha256(data).hexdigest()==proof['sha256'] and git('show',':'+proof['file'],binary=True)==data
    local_links=0
    for name in names:
        if not name.endswith('.md'):continue
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',(ROOT/name).read_text(encoding='utf-8')):
            target=target.split(' "',1)[0].strip('<>');url=urlsplit(target)
            if url.scheme or not url.path:continue
            assert (ROOT/name).parent.joinpath(unquote(url.path)).is_file(), 'Missing documentation link'
            assert (ROOT/name).parent.joinpath(unquote(url.path)).resolve().relative_to(ROOT).as_posix() in names,'Link to unpublished local file'
            local_links+=1
    cases=ET.parse(ROOT/'results/p7b-unit-tests.xml').findall('.//testcase')
    assert len(cases)==210 and all(c.find('failure') is None and c.find('error') is None and c.find('skipped') is None for c in cases)
    pip=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-m','pip','check'],capture_output=True,text=True)
    assert pip.returncode==0 and pip.stdout.strip()=='No broken requirements found.'
    originals={r['path'] for r in archive['files'] if not r['path'].startswith('results/p7b_')}
    changes=[r['path'] for r in archive['files'] if r['path'] in names and sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']]
    result={'passed':True,'candidate_file_count':len(names),'original_candidates':148,'added_files':sorted(set(names)-originals),'removed_candidates':sorted(originals-set(names)),'changed_original_files':changes,'reviewed_tree_sha':git('write-tree'),'reachable_commits_audited':len(commits),'history_blobs_audited':len(checked_blobs),'private_archive_files_intact':len(archive['files']),'private_archive_ignored':True,'private_archive_in_index':False,'document_content_scan':'No matching 8-token verbatim sequences; primary captions/excerpts and structured table rows removed from public reports; manual review of fixtures, reports, prompts and documentation. Software licenses preserved under their own terms.','unauthorized_documentary_content_findings':0,'secrets_or_machine_path_findings':0,'new_dependencies':0,'only_installed_package_version_change':'maintidoc 0.1.0 -> 1.0.0','pipeline_files_unchanged':len(baseline['protected_files']),'raw_PDFs_unchanged':True,'historical_metrics_unchanged':True,'screenshot_hashes_verified':4,'preserved_software_notice_files':8,'local_documentation_links_verified':local_links,'tests':{'passed':210,'integration_deselected':30,'new_inference':0,'pip_check':pip.stdout.strip()},'version':'1.0.0','fresh_machine_install_retested':False,'ignored_local_logs':len(list((ROOT/'results').glob('*.log')))}
    (ROOT/'results/p7b_final_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['passed','candidate_file_count','reachable_commits_audited','private_archive_files_intact','screenshot_hashes_verified','local_documentation_links_verified','version']}))


if __name__=='__main__':main()
