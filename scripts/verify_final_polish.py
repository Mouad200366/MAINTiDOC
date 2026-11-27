"""Consolide la finition locale sans inference et preserve les mesures historiques P7-A.

Necessite les preuves locales ignorees de la session de finition ; ne prepare
aucun modele et ne publie aucun fichier vers un service distant.
"""
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlsplit
import ast
import json
import platform
import re
import subprocess
import tomllib
import xml.etree.ElementTree as ET

import httpx
from PIL import Image
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.indexing.store import VectorStore
from polish_checkpoint import checkpoint
from verify_p4 import database_snapshot


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def save(name, value):
    path=ROOT/name
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def command(*args):
    result=subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    assert result.returncode==0, 'Verification command failed'
    return result.stdout.strip()


def xml_summary(name):
    cases=ET.parse(ROOT/name).findall('.//testcase')
    result={'artifact':name, 'tests':len(cases),
            'failed':sum(c.find('failure') is not None for c in cases),
            'errors':sum(c.find('error') is not None for c in cases),
            'skipped':sum(c.find('skipped') is not None for c in cases)}
    assert cases and not any(result[k] for k in ('failed','errors','skipped'))
    return result


def main():
    baseline=read('results/final_polish_baseline.json')
    historical=read('results/p7_before_final_polish.json')
    original=read('results/p7_verification.json')
    assert platform.python_version()=='3.11.9'
    assert {d.metadata['Name']:d.version for d in metadata.distributions()}==baseline['packages']
    db=database_snapshot(VectorStore())
    assert db==baseline['database'], 'Indexed data changed'
    assert all(digest(ROOT/name)==value for name,value in baseline['protected_files'].items())
    assert all(digest(ROOT/'data/raw'/name)==value for name,value in baseline['PDF_sha256'].items())
    for shot in historical['screenshots']:
        assert digest(ROOT/shot['path'])==shot['sha256'], 'Historical screenshot changed'
    screenshots=[]
    roles={'desktop':'Sidebar open, PDF upload, AUR-42 document selection and RAG mode',
           'question_answer':'Complete real answer with citation, AUR-42 page 1',
           'source_table':'Full original AUR-42 table and partial-extraction warning',
           'mobile':'Corrected mobile interface with title below Streamlit header'}
    for name,role in roles.items():
        path=f'docs/assets/polish_{name}.jpg'
        with Image.open(ROOT/path) as image:
            image.load()
            width,height=image.size
            assert image.format=='JPEG'
        assert (width,height)==((390,844) if name=='mobile' else (1440,900))
        screenshots.append({'path':path,'width':width,'height':height,'sha256':digest(ROOT/path),
                            'actual_capture':True,'content':'Fictional AUR-42 only','role':role})
    licenses=read('results/final_polish_licenses.json')
    for path,proof in licenses['canonical_texts'].items():
        assert digest(ROOT/path)==proof['sha256']
    for proof in licenses['preserved_notices']:
        assert digest(ROOT/proof['file'])==proof['sha256']
    project=tomllib.loads((ROOT/'pyproject.toml').read_text(encoding='utf-8'))
    assert project['project']['license']=='AGPL-3.0-only'
    legal_files=list(licenses['canonical_texts'])+[p['file'] for p in licenses['preserved_notices']]
    for name in legal_files:
        staged=subprocess.run(['git','show',':'+name],cwd=ROOT,capture_output=True)
        assert staged.returncode==0 and staged.stdout==(ROOT/name).read_bytes(), 'Staged legal text differs from original'

    from setuptools.config.pyprojecttoml import read_configuration
    read_configuration(str(ROOT/'pyproject.toml'),expand=False)
    demo=read('results/final_polish_demo_validation.json')
    assert demo['synthetic_build_passed'] and demo['existing_PDF_unchanged'] and demo['model_calls']==0
    ui=xml_summary('results/final-polish-ui.xml')
    unit=xml_summary('results/final-polish-unit.xml')
    assert ui['tests']==11 and unit['tests']==42
    pip_check=command(str(ROOT/'.venv/Scripts/python.exe'),'-m','pip','check')
    assert pip_check=='No broken requirements found.'
    assert command('git','branch','--show-current')=='main'
    assert not command('git','remote') and not command('git','tag','--list')
    command('git','diff','--check');command('git','diff','--cached','--check')
    for path in [ROOT/'src/maintidoc/ui/app.py',*list((ROOT/'scripts').glob('*.py'))]:
        ast.parse(path.read_text(encoding='utf-8-sig'),filename=path.name)
    docs=[ROOT/'README.md',ROOT/'NOTICE.md',ROOT/'THIRD_PARTY_NOTICES.md',ROOT/'LICENSES/AUR-42.md',*list((ROOT/'docs').glob('*.md'))]
    links=0
    for doc in docs:
        text=doc.read_text(encoding='utf-8')
        assert '\ufffd' not in text, 'Invalid documentation encoding'
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',text):
            target=target.split(' "',1)[0].strip('<>')
            parsed=urlsplit(target)
            if parsed.scheme or not parsed.path:continue
            assert (doc.parent/unquote(parsed.path)).is_file(), f'Missing local link in {doc.name}'
            links+=1
    with httpx.Client(timeout=5,trust_env=False) as client:
        health=client.get('http://127.0.0.1:8501/_stcore/health')
        assert health.status_code==200 and health.text=='ok'
    audit=read('results/final_polish_publication_audit.json')
    assert not any(audit[k] for k in ('actual_credentials_found','sensitive_machine_paths_found','forbidden_data_files_found','remote_configured'))
    assert audit['all_installed_packages_unchanged']
    preserved=['evaluation','comparison','performance','tests','data_integrity','actual_encoder_regression_retest','security','environment']
    assert all(original[k]==historical[k] for k in preserved), 'Historical experimental result changed'
    now=datetime.now(timezone.utc).isoformat()
    result={
        'milestone':'final_prepublication_polish','recorded_at_utc':now,'status':'complete',
        'python_version':platform.python_version(),'new_dependencies':0,'packages_unchanged':True,
        'ui_change':'CSS top padding only: 5rem on desktop and mobile; visual identity preserved.',
        'browser_geometry':{'desktop':{'viewport':[1440,900],'document_width':1440,'heading_top':80,'header_bottom':60},
                            'mobile':{'viewport':[390,844],'document_width':390,'heading_top':80,'header_bottom':60,'clearance_pixels':20,'horizontal_overflow':False}},
        'screenshots':screenshots,'historical_screenshot_hashes_preserved':True,
        'tests':{'AppTest':ui,'UI_and_config_unit':unit,'total_passed':53,'pip_check':pip_check,'full_suite_rerun':False,'historical_P7_full_suite_passed':240},
        'demo_build':demo,'local_documentation_links_verified':links,
        'database':{'unchanged':True,**db},'protected_pipeline_files_unchanged':len(baseline['protected_files']),
        'existing_raw_PDFs_unchanged':True,'historical_results_preserved':preserved,
        'P7_evaluation_provenance':{'retained_responses':17,'rerun_cases_after_final_P7_guards':3,'offline_revalidated_outputs':20,'general_regeneration_after_final_changes':False,'evaluation_rerun_during_polish':False},
        'live_capture_exchange':{'new_question_submissions':1,'displayed_seconds':35.67,'document':'AUR-42','page':1,'answer_values':['2.5 bar','3.0 bar'],'is_benchmark':False,'note':'One submitted question; agentic processing may invoke several models. No additional evaluation batch.'},
        'licensing':{'code':'AGPL-3.0-only','original_AUR42_content':'CC0-1.0','proof':licenses,'metadata_validated':True,'third_party_notice_files':len(licenses['preserved_notices']),'uncertainties':audit['licensing_uncertainties']},
        'publication_audit':audit,'fresh_machine_install_tested':False,'application_health':'ok',
        'publication':{'repository':'Mouad200366/MAINTiDOC','visibility':'public','branch':'main','target_release':'v1.0.0','remote_created':False,'tag_created':False,'push_performed':False,'P7_B_authorization_pending':True},
        'remaining_limitations':['Historical AI and security limitations remain; see P7 report.','Complete installation on a fresh machine not rerun.','Third-party model weights and future runtime binary redistribution require separate review; excluded from this source delivery.'],
        'resource_measurement':'No new controlled RAM/VRAM sample; historical P7 measurements preserved.'}
    save('results/final_polish_verification.json',result)
    original['historical_p7_screenshots']=historical['screenshots']
    original['screenshots']=screenshots
    original['historical_P7_publication_audit']=historical['publication_audit']
    original['publication_audit']=audit
    original['publication_review_pending']=audit['publication_review_pending']
    original['remaining_limitations']=[v for v in historical['remaining_limitations'] if not v.startswith('Final project license')]+audit['licensing_uncertainties']
    original['final_polish']={'recorded_at_utc':now,'verification_file':'results/final_polish_verification.json','progress_file':'results/final_polish_progress.json','tests':result['tests'],'licensing':{'code':'AGPL-3.0-only','original_AUR42_content':'CC0-1.0'},'P7_evaluation_provenance':result['P7_evaluation_provenance'],'live_capture_exchange':result['live_capture_exchange'],'historical_results_preserved':True,'published':False}
    assert all(original[k]==historical[k] for k in preserved)
    save('results/p7_verification.json',original)
    checkpoint('verification-report','53 tests cibles reussis, pip check valide, empreintes et dimensions reelles consolidees ; donnees et resultats historiques conserves.',
               files=['results/final_polish_verification.json','results/p7_verification.json'],
               tests={'passed':53,'pip_check':True,'screenshots':4,'database_unchanged':True},
               remaining=['Final staged-file audit and checkpoint completion'])
    print(json.dumps({'targeted_tests_passed':53,'pip_check':True,'screenshots':4,'local_links_verified':links,'database_unchanged':True,'historical_results_preserved':True}))


if __name__=='__main__':
    main()
