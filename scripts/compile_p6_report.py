"""Compile les preuves P6 existantes ; controles en lecture seule, aucune inference."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import json
import platform
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import httpx
from PIL import Image
from dotenv import dotenv_values

from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.indexing.corpus import load_corpus
from maintidoc.indexing.embeddings import load_registry
from maintidoc.indexing.resources import snapshot
from maintidoc.indexing.store import VectorStore
from maintidoc.ui.service import UIService
from p6_checkpoint import checkpoint
from verify_p4 import database_snapshot


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def command(*args):
    value = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    if value.returncode:
        raise RuntimeError('Verification command failed; no raw details published.')
    return value.stdout.strip()


def junit(relative):
    root = ET.parse(ROOT / relative).getroot()
    cases = root.findall('.//testcase')
    names = {c.attrib['classname'] + '::' + c.attrib['name'] for c in cases}
    assert len(names) == len(cases), 'Duplicate test identities in XML'
    failed = sum(c.find('failure') is not None for c in cases)
    errors = sum(c.find('error') is not None for c in cases)
    skipped = sum(c.find('skipped') is not None for c in cases)
    return {'artifact': relative, 'tests': len(cases), 'passed': len(cases)-failed-errors-skipped,
            'failed': failed, 'errors': errors, 'skipped': skipped,
            'test_seconds_sum': round(sum(float(c.attrib.get('time', 0)) for c in cases), 3)}, names


def main():
    p5 = read('results/p5_verification.json')
    ui = read('results/p6_actual_ui.json')['cases']
    browser = read('results/p6_browser_verification.json')
    dependency_change = read('results/p6_dependency_diff.json')
    before = read('results/p6_environment_before.json')
    installed = {d.metadata['Name'].lower().replace('_','-'): d.version for d in metadata.distributions()}
    existing_changes = {name: {'before': version, 'after': installed.get(name.lower().replace('_','-'))}
                        for name, version in before.items()
                        if installed.get(name.lower().replace('_','-')) != version}
    assert not existing_changes
    assert platform.python_version() == '3.11.9'
    assert command(sys.executable, '-m', 'pip', 'check') == 'No broken requirements found.'
    regression, old_ids = junit('results/p6-regression.xml')
    integration, real_ids = junit('results/p6-actual-ui.xml')
    layout, _ = junit('results/p6-ui-layout.xml')
    assert not old_ids.intersection(real_ids)
    assert regression['passed'] == 210 and integration['passed'] == 7 and layout['passed'] == 11
    for result in (regression, integration, layout):
        assert result['failed'] == result['errors'] == result['skipped'] == 0
    assert len(ui) == 7 and all(case['actual_execution'] for case in ui.values())

    service = UIService()
    health = service.health()
    assert all(health.values())
    after = database_snapshot(service.store)
    baseline = p5['data_integrity']['after_tests_and_boundary_controls']
    assert after == baseline, 'Existing database content changed'
    corpus = load_corpus(ROOT / read('results/p2_verification.json')['processed_directory'] / 'manifest.json')
    pdf_digest = sha256((ROOT/'data/raw'/corpus['manifest']['source_filename']).read_bytes()).hexdigest()
    assert pdf_digest == p5['data_integrity']['source_PDF_sha256']
    protected = ['config/models.json', 'results/p1_verification.json', 'results/p2_verification.json',
                 'results/p3_verification.json', 'results/p4_verification.json', 'results/p5_verification.json',
                 'results/p5_progress.json', 'src/maintidoc/agents', 'src/maintidoc/indexing',
                 'src/maintidoc/ingestion', 'src/maintidoc/rag']
    protected += [p.as_posix() for p in Path('tests').glob('test_*.py') if not p.name.startswith('test_p6_')]
    assert command('git', 'diff', '--name-only', '--', *protected) == ''
    models = load_registry()
    server = read('results/p6_server.json')
    with httpx.Client(timeout=3, trust_env=False) as client:
        response = client.get(server['url']+'/_stcore/health')
        assert response.status_code == 200 and response.text == 'ok'
        loaded = client.get('http://127.0.0.1:11434/api/ps')
        loaded.raise_for_status()
        active_models = [m['name'] for m in loaded.json()['models']]
    listeners = json.loads(command('powershell', '-NoProfile', '-Command',
        'ConvertTo-Json -Compress -InputObject @(Get-NetTCPConnection -LocalPort 8501 -State Listen | Select-Object LocalAddress,OwningProcess)'))
    assert listeners and all(r['LocalAddress']=='127.0.0.1' and r['OwningProcess']==server['server_pid'] for r in listeners)
    screenshots = []
    for relative in browser['screenshots']:
        path = ROOT/relative
        with Image.open(path) as image:
            image.load()
            assert image.format == 'JPEG' and image.width > 300 and image.height > 300
            screenshots.append({'path':relative, 'format':image.format, 'width':image.width,'height':image.height,
                                'bytes':path.stat().st_size,'sha256':sha256(path.read_bytes()).hexdigest()})
    assert browser['responsive']['horizontalOverflow'] is False
    resources = {}
    for name, case in ui.items():
        diag = case.get('diagnostics', {})
        value = diag.get('resources') or diag.get('generation',{}).get('resources')
        if value: resources[name] = value
    measured_peaks = [v['sampled_peak_gpu_memory_mib'] for v in resources.values() if 'sampled_peak_gpu_memory_mib' in v]
    test_cases = {name: case for name,case in ui.items()}
    report = {
        'schema_version':1,'milestone':'P6','recorded_at_utc':datetime.now(timezone.utc).isoformat(),
        'implementation_status':'complete_with_documented_backend_limitations',
        'scope':{'Streamlit_interface':True,'existing_P2_P5_reused':True,'new_models':False,
                 'equipment_control':False,'external_APIs':False,'P7_started':False},
        'environment':{'python':platform.python_version(),'streamlit':metadata.version('streamlit'),
                       'added_dependencies':dependency_change['added'],'existing_dependency_changes':existing_changes,
                       'pip_check':{'exit_code':0,'result':'No broken requirements found.'},
                       'models':models},
        'startup':{'command':server['command'],'url':server['url'],'health_http_status':response.status_code,
                   'health_body':response.text,'local_only_listener_verified':True,
                   'health_and_model_identity':health,'startup_probe_seconds':server['startup_probe_seconds'],
                   'server_left_running':True},
        'implementation':{'entrypoint':'app.py','package':'src/maintidoc/ui',
            'default_mode':'Agentique','modes':['Agentique','Classique'],
            'upload_limits':{'PDF_bytes':20*1024*1024,'PDF_pages':40,'image_bytes':10*1024*1024,'image_pixels':16000000},
            'server_access_groups':['academic-demo'],'production_authentication':False,
            'history_used_as_model_context':False,'max_history_exchanges':20,'global_response_cache':False,
            'expensive_request_serialization':'shared nonblocking process lock, UI indexing and both QA modes',
            'source_resolution':'authorized backend metadata, context IDs, confined original assets and SHA256',
            'untrusted_HTML_execution':False,'hidden_reasoning_display':False,'invented_confidence_display':False},
        'tests':{'unique_passed':len(old_ids|real_ids),'existing_preserved':170,'P6_unit':29,
                 'P6_mock_AppTest':11,'P6_real_integration':7,'failed':0,'errors':0,'skipped':0,
                 'execution_groups':[regression,integration],'post_layout_retest':layout,
                 'grouping_note':'Seven P6 integrations deselected in regression group were run separately; no duplicate unique test count.',
                 'development_failures':[{'passed':34,'failed':4,'cause':'AppTest uploader positional selectors; fixed by widget key'},
                                         {'passed':37,'failed':1,'cause':'assertion on escaped Markdown underscore; fixed assertion'}],
                 'infrastructure_failures':'forced in mock AppTest without stopping real services',
                 'encoded_injection':'targeted unit confirms scanner miss and invariant fixed scope/tool schemas; not exhaustive detection'},
        'actual_UI_cases':test_cases,'browser':browser,'screenshots':screenshots,
        'performance':{'QA_seconds':{k:v['seconds'] for k,v in ui.items() if k in ['classic_text','agentic_text','image_question','unsupported_question']},
                       'new_fixture_indexing_seconds':ui['new_pdf_indexing']['result']['seconds'],
                       'resource_samples_by_case':resources,'largest_observed_GPU_memory_MiB':max(measured_peaks) if measured_peaks else None,
                       'current_resource_snapshot':snapshot(),'Ollama_models_loaded_after_work':active_models,
                       'measurement_limit':'Total GPU sampled every two seconds during monitored requests, not an instantaneous peak or app-only allocation; browser times not benchmarks.'},
        'data_integrity':{'P5_baseline':baseline,'after_P6':after,'all_seven_existing_tables_unchanged':after==baseline,
                          'source_PDF_sha256':pdf_digest,'P2_asset_integrity_verified':True,
                          'protected_backend_tests_reports_and_model_registry_unchanged_from_pre_P6_index':True,
                          'new_fixture_rows_deleted':ui['new_pdf_indexing']['fixture_deleted'],
                          'private_fixture_rolled_back':ui['private_access']['transaction_rolled_back'],
                          'local_fixture_caches_retained_for_recovery':True},
        'known_limitations':[
            'Single-user localhost prototype, trusted demonstration group is not production authentication.',
            'Three partially extracted tables; source IDs are structural validity, not proof of semantic accuracy.',
            'Actual unsupported pump question has wrong answered status; no pressure value or action invented, proposed_action remains null.',
            'Encoded/visual injections may evade scanner; fixed scope, schemas and absent action tools remain independent controls.',
            'P4/P5 semantic errors and imperfect tool routing, including Figure 1, remain.',
            'Timeout is cooperative; no verified hard cancellation of GPU kernels.',
            'Lock is process-local; avoid concurrent CLI inference or another app process.',
            'History is session-local visual history, not model memory; unvalidated interrupted calculations may need replay.',
            'Some native Streamlit uploader labels remain English; original crops are displayed as resized previews.'
        ],
        'git_hygiene':{'remote_configured':bool(command('git','remote')),'push_performed':False,
                      'screenshots_uploads_models_secrets_and_detailed_logs_excluded':True},
        'resumption':{'progress_file':'results/p6_progress.json','updates_after_each_completed_subtask':True,
                      'preserve_completed_artifacts':True,'report_compiler_performs_no_inference':True},
        'next_work':'P7 not started; semantic/security residuals recorded for future evaluation.'
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)+'\n'
    assert not re.search(r'(?i)(?<![a-z])[a-z]:[\\/]',serialized), 'Sensitive machine path found'
    secrets = [v for k,v in dotenv_values(ROOT/'.env').items() if v and len(v)>=8 and any(w in k.upper() for w in ['PASSWORD','TOKEN','SECRET'])]
    tracked = command('git','ls-files').splitlines()
    candidates = set(tracked+['app.py','scripts/p6_checkpoint.py','scripts/compile_p6_report.py']+
                     [p.relative_to(ROOT).as_posix() for p in (ROOT/'src/maintidoc/ui').glob('*.py')]+
                     [p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob('test_p6_*.py')])
    assert not any(value in serialized for value in secrets)
    for relative in candidates:
        path=ROOT/relative
        if path.is_file():
            assert not any(value in path.read_text(encoding='utf-8') for value in secrets), 'Credential found in candidate file'
    report['git_hygiene']['actual_local_credentials_absent_from_candidate_files_and_report']=True
    report_path=ROOT/'results/p6_verification.json'
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    checkpoint('final-verification-report','Rapport compile depuis executions reelles, integrite SQL/PDF/modeles et absence de secrets verifiees.',
               files=['scripts/compile_p6_report.py','results/p6_verification.json'],
               tests={'unique_passed':217,'existing_tables_unchanged':True,'pip_check_exit_code':0,'screenshots':4},
               remaining=['Final Git hygiene and completion'])
    print(json.dumps({'report':'results/p6_verification.json','unique_passed':217,'SQL_unchanged':True,
                      'screenshots':len(screenshots),'sampled_peak_GPU_MiB':report['performance']['largest_observed_GPU_memory_MiB'],
                      'listener_local_only':True,'pip_check_exit_code':0}))


if __name__=='__main__':main()
