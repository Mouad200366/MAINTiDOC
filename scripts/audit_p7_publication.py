"""Audit de publication V1 : aucune publication, installation ou modification de modele."""
from hashlib import sha256,file_digest
from importlib import metadata
from pathlib import Path
import json,re,subprocess
import httpx
from dotenv import dotenv_values
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.indexing.embeddings import load_registry
from p7_checkpoint import checkpoint


def git(*args):
    p=subprocess.run(['git',*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
    assert p.returncode==0,'Git audit failed'
    return p.stdout.strip()


def main():
    baseline=json.loads((ROOT/'results/p7_baseline.json').read_text(encoding='utf-8'))
    current={d.metadata['Name']:d.version for d in metadata.distributions()}
    assert current==baseline['packages'],'Dependencies changed during P7'
    installed={canonicalize_name(k):v for k,v in current.items()}
    requirements=[]
    for line in (ROOT/'requirements.txt').read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):continue
        r=Requirement(line);version=installed[canonicalize_name(r.name)]
        assert (r.url and version.replace('+','%2B') in r.url) or (r.specifier and r.specifier.contains(version,prereleases=True)),'Requirement mismatch'
        requirements.append({'name':r.name,'installed_version':version,'exact_pin':bool(r.url or all(s.operator=='==' for s in r.specifier)),'direct_wheel_url':bool(r.url)})
    assert all(r['exact_pin'] for r in requirements)
    registry=load_registry();assert git('diff','--name-only','--','config/models.json','requirements.txt')==''
    with httpx.Client(timeout=5,trust_env=False) as client:
        models={m['name']:m['digest'] for m in client.get('http://127.0.0.1:11434/api/tags').json()['models']}
    assert all(models.get(registry[k]['identifier'])==registry[k]['digest'] for k in ['qwen','bge'])
    checked=[]
    for key in ['clip_image','clip_text']:
        directory=ROOT/registry[key]['local_path']
        for record in registry[key]['files']:
            path=directory/record['path']
            assert path.is_relative_to(directory) and path.is_file()
            assert path.stat().st_size==record['bytes']
            with path.open('rb') as stream:assert file_digest(stream,'sha256').hexdigest()==record['sha256']
        checked.append({'model':key,'files_verified':len(registry[key]['files']),'revision':registry[key]['revision']})
    staged_files=set(git('ls-files').splitlines())
    candidates=set(staged_files)
    candidates.update(git('ls-files','--others','--exclude-standard').splitlines())
    sensitive_paths=[];credential_findings=[];forbidden_files=[]
    # Conserver les notices amont intactes : leur chemin de construction public
    # ne correspond pas a une donnee personnelle de cette machine.
    torch_notice=ROOT/'LICENSES/third-party/torch/LICENSE'
    dist=metadata.distribution('torch')
    choices=[dist.locate_file(f) for f in dist.files or [] if str(f).endswith(('.dist-info/LICENSE','.dist-info/licenses/LICENSE'))]
    assert len(choices)==1,'Torch upstream license must be identifiable'
    upstream_notice=Path(choices[0])
    assert torch_notice.read_bytes()==upstream_notice.read_bytes(),'Third-party notice changed'

    actual_secrets=[v for k,v in dotenv_values(ROOT/'.env').items() if v and len(v)>=8 and any(w in k.upper() for w in ['PASSWORD','TOKEN','SECRET'])]
    drive=re.compile(r'(?i)(?<![a-z])[a-z]:[\\/]')
    token=re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{32,})\b')
    for name in sorted(candidates):
        p=Path(name)
        if name=='.env' or (p.name.startswith('.env.') and name!='.env.example') or any(part in {'.venv','models','weights','pgdata','postgres-data','ui_uploads','__pycache__'} for part in p.parts) or p.suffix.lower() in {'.pdf','.gguf','.safetensors','.db','.sqlite','.sqlite3','.pyc','.pem','.key','.pfx','.p12'}:
            forbidden_files.append(name)
        if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'} and name not in {'docs/assets/p7_accueil.jpg','docs/assets/p7_sources.jpg','docs/assets/p7_mobile.jpg','docs/assets/polish_desktop.jpg','docs/assets/polish_question_answer.jpg','docs/assets/polish_source_table.jpg','docs/assets/polish_mobile.jpg'}:forbidden_files.append(name)
        path=ROOT/name
        if not path.is_file() or p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}:continue
        try:text=path.read_text(encoding='utf-8-sig')
        except UnicodeError:continue
        for match in drive.finditer(text):
            fragment=text[match.start():].lower().replace('\\','/')
            synthetic=((name.startswith('tests/') or name=='scripts/audit_p7_publication.py') and fragment.startswith(('c:/private/','c:/model-selected/','c:/outside')))
            historical_note=(name in {'results/p4_verification.json','scripts/audit_p7_publication.py'} and fragment.startswith('s:/ substring in https urls'))
            upstream_builder=(name=='LICENSES/third-party/torch/LICENSE' and fragment.startswith('c:'+'/actions-runner/_work/pytorch/'))
            if not (synthetic or historical_note or upstream_builder):sensitive_paths.append(name)
        if any(value in text for value in actual_secrets) or token.search(text):credential_findings.append(name)
    if forbidden_files or sensitive_paths or credential_findings:
        print(json.dumps({'forbidden_files':forbidden_files,'path_findings_files':sorted(set(sensitive_paths)),'credential_findings_files':credential_findings}),flush=True)
        raise SystemExit('Publication candidates require inspection; no secret values printed.')
    whitespace=subprocess.run(['git','diff','--check'],cwd=ROOT,capture_output=True).returncode
    staged_whitespace=subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,capture_output=True).returncode
    assert whitespace==staged_whitespace==0
    licensing={n:{'version':metadata.version(n),'license':metadata.metadata(n).get('License-Expression') or metadata.metadata(n).get('License')} for n in ['PyMuPDF','llama-index-core','langchain','streamlit','psycopg','torch','sentence-transformers','pydantic']}
    result={'candidate_file_count':len(candidates),'staged_file_count':len(staged_files),'all_candidate_files_staged':candidates==staged_files,'actual_credentials_found':False,'sensitive_machine_paths_found':False,'forbidden_data_files_found':False,
            'all_installed_packages_unchanged':True,'requirements_checked':requirements,'fresh_machine_install_tested':False,
            'HF_registry_file_hashes':checked,'Ollama_locked_digests_verified':True,'model_registry_unchanged':True,
            'current_project_version':metadata.version('maintidoc'),'target_release':'v1.0.0','branch':git('branch','--show-current'),
            'remote_configured':bool(git('remote')),'tags':git('tag','--list').splitlines(),'push_performed':False,'release_published':False,
            'whitespace_checks_exit_codes':[whitespace,staged_whitespace],'distribution_licenses':licensing,
            'approved_licensing':{'original_code':'AGPL-3.0-only','original_AUR42_content':'CC0-1.0'},'approved_repository_target':{'name':'Mouad200366/MAINTiDOC','visibility':'public','branch':'main','release':'v1.0.0'},'publication_review_pending':['Final P7-B authorization to create repository, tag or push.'],'licensing_uncertainties':['CLIP image mirror weight redistribution terms not certified; weights excluded.','Future bundled CUDA/runtime binaries and transitive dependencies need their own distribution review.'],
            'upstream_notice_builder_paths':'Unmodified Torch license checked byte-for-byte against installed distribution; public upstream builder paths are not local user paths.',
            'snapshot_note':'Intended source/documentation/report files; detailed local logs, PDFs, models and SQL data excluded.'}
    assert not result['remote_configured'] and not result['tags']
    polish=(ROOT/'results/final_polish_progress.json').exists()
    artifact='results/final_polish_publication_audit.json' if polish else 'results/p7_publication_audit.json'
    (ROOT/artifact).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if polish:
        from polish_checkpoint import checkpoint as mark
        mark('publication-audit','Audit des fichiers candidats et licences approuvees : aucun secret, chemin personnel ou donnee interdite ; autorisation P7-B encore requise.',files=[artifact],tests={'candidate_files':len(candidates),'secrets_found':False,'forbidden_files':False,'dependency_changes':0})
    else:
        checkpoint('publication-audit','Audit de publication source termine.',files=[artifact],tests={'candidate_files':len(candidates),'secrets_found':False})
    print(json.dumps({'publication_candidates':len(candidates),'secrets_found':False,'sensitive_paths_found':False,'HF_models_verified':2,'approved_code_license':'AGPL-3.0-only','approved_manual_license':'CC0-1.0','publication_authorization_pending':True}))



if __name__=='__main__':main()
