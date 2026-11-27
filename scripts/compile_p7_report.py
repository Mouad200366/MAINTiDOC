"""Consolide les preuves finales P7-A sans inference, puis genere la synthese academique."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,re,statistics,subprocess
import xml.etree.ElementTree as ET
from importlib import metadata
from PIL import Image
from maintidoc.config import PROJECT_ROOT as ROOT
from maintidoc.indexing.store import VectorStore
from maintidoc.indexing.corpus import load_corpus
from p7_checkpoint import checkpoint
from verify_p4 import database_snapshot


def read(relative):return json.loads((ROOT/relative).read_text(encoding='utf-8-sig'))

def save(relative,value):
    (ROOT/relative).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def original_snapshot(store,ids):
    counts={};hashes={}
    with store.connection() as conn:
        for table in ['documents','elements','models','descriptions','description_sources','text_vectors','visual_vectors']:
            if table in ['documents','elements']:condition='t.document_id=ANY(%s)'
            elif table=='models':condition='TRUE'
            elif table=='descriptions':condition='t.cache_key IN (SELECT cache_key FROM maintidoc.description_sources WHERE element_id IN (SELECT element_id FROM maintidoc.elements WHERE document_id=ANY(%s)))'
            else:condition='t.element_id IN (SELECT element_id FROM maintidoc.elements WHERE document_id=ANY(%s))'
            rows=conn.execute(f'SELECT to_jsonb(t)::text AS row FROM maintidoc.{table} t WHERE {condition} ORDER BY to_jsonb(t)::text',None if table=='models' else (ids,)).fetchall()
            counts[table]=len(rows);hashes[table]=sha256('\n'.join(row['row'] for row in rows).encode()).hexdigest()
        version=conn.execute("SELECT version() AS pg,(SELECT extversion FROM pg_extension WHERE extname='vector') AS vector").fetchone()
    return {'counts':counts,'table_content_sha256':hashes,'versions':dict(version)}


def xml_summary(relative):
    cases=ET.parse(ROOT/relative).findall('.//testcase')
    return {'artifact':relative,'tests':len(cases),'failed':sum(c.find('failure') is not None for c in cases),'errors':sum(c.find('error') is not None for c in cases),'skipped':sum(c.find('skipped') is not None for c in cases),'test_seconds_sum':round(sum(float(c.attrib.get('time',0)) for c in cases),3)}


def summarize_cases(cases,review):
    result={}
    for key,row in cases.items():
        response=row['response'];diag=row['diagnostics']
        result[key]={'measurement_phase':'P7-A new execution','question':row['definition']['question'],'mode':row['definition']['mode'],'kind':row['definition']['kind'],
            'status':response['status'],'answer':response['answer'],'clarification_question':response['clarification_question'],'uncertainties':response['uncertainties'],
            'citations':[{k:c[k] for k in ['evidence_id','claim','claim_type','document_name','page_number','element_type','extraction_status']} for c in response['citations']],
            'primary_quotes_present_for_facts':(all(c.get('source_quote') for c in response['citations'] if c['claim_type']=='documented_fact') if any(c['claim_type']=='documented_fact' for c in response['citations']) else None),
            'proposed_action':response['proposed_action'],'seconds':row['ui_seconds'],'resources':row['resources'],'fixture_checks':row['checks'],
            'semantic_review':review[key],'native_tool_selection':diag.get('planner',{}).get('mode'),
            'tools_selected':diag.get('planner',{}).get('selected_tools',[]),'tools_executed':[{k:t.get(k) for k in ['order','tool','wall_seconds','result_count','outcome']} for t in diag.get('tools',[])],
            'generation':{k:diag.get('generation',{}).get(k) for k in ['model_calls','citation_validation','semantic_support','generation_settings','prompt_version','prompt_sha256']},
            'source_assets':[s for s in row['sources']]}
    return result


def academic_report(report):
    evaluation=report['evaluation'];tests=report['tests'];comparison=report['comparison'];maintenance=report['maintenance_document']
    lines=['# MAINTiDOC — Rapport de la Partie 1','',
      'Projet académique du module **IA Générative Multimodale**, enseigné par **Pr. Mohamed Youssfi**. Validation P7-A du 27 novembre 2026. Version de livraison visée : **v1.0.0**, sans publication ni tag à ce stade.','',
      '## Introduction et objectifs','',
      'MAINTiDOC facilite la consultation traçable de documents de maintenance en combinant texte, figures et tableaux. La Partie 1 démontre un prototype local, une orchestration native de recherches et une interface française. Elle ne réalise ni commande d’équipement ni diagnostic certifié ; le technicien habilité conserve la décision.','',
      '## Méthodologie','',
      'Les étapes P0–P6 ont établi environnement isolé, ingestion, indexation, génération et interface. P7-A réutilise ce socle, conserve ses documents et mesure un lot ciblé supplémentaire. Les attentes de fixtures restent séparées des prompts. Les mesures nouvelles, contrôles structurels et revue des sources sont distincts ; les succès du petit lot ne constituent pas une précision générale. La revue sémantique est effectuée par l’assistant sur les originaux rendus et le texte primaire, sans prétendre à une expertise métier ou à une validation humaine indépendante.','',
      '## Architecture technique','',
      'Python 3.11.9, LlamaIndex Core 0.14.26 et PyMuPDF 1.27.2.3 produisent les éléments documentaires. PostgreSQL 16.16 et PGVector 0.8.7 assurent la persistance. Qwen3-VL 4B quantifié via Ollama génère les descriptions/réponses ; BGE-M3 et CLIP assurent la récupération. LangChain 1.5.2 sélectionne nativement les outils et Streamlit 1.67.0 fournit l’interface. Les identités exactes et empreintes sont verrouillées. Aucun paquet ni modèle n’a été ajouté en P7-A. Voir [le schéma et les frontières](architecture.md).','',
      '## Ingestion multimodale','',
      'Le texte conserve page et positions ; le découpage LlamaIndex est local à chaque page. Les images embarquées, figures logiques, crops et tableaux sont reliés par IDs et SHA-256. Les cellules absentes ne sont jamais complétées par le modèle. L’article professeur fournit 11 pages, 21 passages, 2 figures et 3 tableaux partiels (mesures historiques P2). Le manuel AUR-42 apporte un témoin original clairement fictif : 3 pages, 3 passages, 2 images, 2 figures et 1 tableau partiel.','',
      'Le manuel ne représente aucun fabricant. Ses valeurs et procédures de simulateur sont inventées ; aucune photo réelle ni asset tiers n’est utilisé. Faute de manuel maintenance autorisé dans le répertoire documentaire local, cette alternative permet un premier test de domaine, sans remplacer un corpus industriel. Sa provenance et la proposition de licence sont documentées dans [licences.md](licences.md).','',
      '## Embeddings et PGVector','',
      'BGE-M3 fournit des vecteurs texte normalisés de dimension 1024. CLIP ViT-B/32 image et son encodeur texte multilingue aligné utilisent un espace de dimension 512. Les distances de ces espaces ne sont pas additionnées : RRF fusionne les rangs. Les autorisations sont filtrées avant le top-k puis revérifiées à l’hydratation et à la lecture des assets. PGVector est choisi pour regrouper vecteurs, provenance et transactions sans service supplémentaire. Les descriptions Qwen restent secondaires.','',
      f'L’indexation initiale du manuel, déclenchée par upload AppTest et clic explicite, a pris **{maintenance["index_result"]["seconds"]:.3f} s** et produit 7 vecteurs texte, 3 vecteurs visuels et 3 descriptions. Le doublon a produit **zéro** nouveau calcul de modèle. Les lignes du document professeur sont restées identiques par empreinte ; les nouvelles lignes correspondent au manuel synthétique.','',
      '## RAG classique et agentique','',
      'Le classique exécute un plan fixe de recherches multimodales. L’agentique emploie `create_agent`/`ChatOllama` pour sélectionner un lot natif parmi quatre outils de lecture, puis les exécute séquentiellement. La génération finale ne possède aucun outil. Les réglages comparés sont identiques : contexte 4096, sortie 640 tokens, température 0, graine 42, deux tentatives au plus. Le budget agentique ajoute ses limites de planification, sans changer de modèle.','',
      'P7-A corrige une réponse qui annonçait l’absence de preuve tout en restant `answered`. Les références explicites absentes, refus et hypothèses seules déclenchent un repli ; chaque fait généré exige un extrait primaire vérifié et un contrôle numérique conservateur. Les références explicites de figures/tableaux limitent les textes sélectionnés aux pages correspondantes. Une liaison erronée d’ID peut être corrigée uniquement si l’extrait correspond à une preuve unique déjà sélectionnée et autorisée ; sinon elle est rejetée. La réparation reçoit un code précis. Une identification à partir d’une image non authentifiée demande une précision.','',
      '## Interface Streamlit','',
      'L’interface locale présente documents autorisés, upload/indexation explicites, modes classique/agentique, image jointe, réponses, extraits, crops originaux, avertissements `partial`, outils et durées. Les sources sont affichées à largeur adaptative et les extraits cités sont revérifiés avant affichage. L’historique est visuel, limité à 20 échanges et non utilisé comme mémoire du modèle. Un rerun ne rejoue pas une inférence terminée. Les quatre captures P6 ont été revues et des captures P7 du manuel fictif sont fournies.','',
      '## Résultats expérimentaux nouveaux P7-A','',
      f'Le lot ciblé comprend **{evaluation["case_count"]} exécutions**. Les contrôles de fixtures passent pour **{evaluation["fixture_pass_count"]}/{evaluation["case_count"]}**. La revue sémantique distincte et les réponses détaillées figurent dans `results/p7_verification.json`. Les attentes simples ne vérifient pas exhaustivement chaque relation.','',
      '| Question / cas comparé | Classique (s) | Agentique (s) | Statuts classique / agentique |','|---|---:|---:|---|']
    labels={'bleu_big':'BLEU anglais-allemand','unsupported_maintenance':'Hors corpus : pompe P-17','manual_pressure':'Pressions du manuel fictif','manual_specification':'Tension du moteur M1','manual_diagram':'Connexions du diagramme','manual_image':'Question avec image','manual_unsupported':'Viscosité non documentée','manual_ambiguous_photo':'Illustration ambiguë','manual_ambiguous_text':'Référence visuelle ambiguë'}
    statuses={'answered':'réponse','insufficient_evidence':'abstention','needs_clarification':'clarification'}
    for key,pair in comparison['pairs'].items():
        lines.append(f'| {labels.get(key,key)} | {pair["Classique"]["seconds"]:.3f} | {pair["Agentique"]["seconds"]:.3f} | {statuses[pair["Classique"]["status"]]} / {statuses[pair["Agentique"]["status"]]} |')
    lines += ['',f'Moyennes appariées : **{comparison["mean_seconds"]["Classique"]:.3f} s** en classique et **{comparison["mean_seconds"]["Agentique"]:.3f} s** en agentique. Ce lot restreint ne justifie pas une supériorité générale de l’un des modes. La planification peut ajouter du coût ou choisir un périmètre plus court ; les latences incluent chargements/déchargements et traitements locaux.',
      '',f'VRAM totale maximale observée par échantillonnage : **{report["performance"]["largest_sampled_GPU_memory_MiB"]} Mio**. Les mesures toutes les deux secondes peuvent manquer un pic instantané et incluent les autres usages GPU. Elles ne constituent pas une allocation propre à MAINTiDOC.',
      '',f'Suite complète : **{tests["passed"]} tests réussis**, **{tests["failed"]} échec**, **{tests["skipped"]} ignoré** ; `pip check` réussi. Les 217 tests précédents restent couverts, avec 23 tests P7 supplémentaires. Les erreurs de développement, l’abstention classique initiale et les lots de régression à 236/237 puis 239/240 sont conservés séparément. La liaison d’ID de l’encodeur et le traitement numérique des IDs ont été corrigés, avec reconstruction depuis les affirmations validées, avant les retests finaux.',
      '', '## Analyse critique et limites','',
      'Les deux échecs de fixtures sont conservés : Figure 1 décrit plusieurs blocs et un ordre positionnel correct, mais omet les rôles encodeur/décodeur et leurs relations détaillées ; la comparaison combinant cette figure et le tableau aboutit à une abstention malgré des preuves disponibles. Le refus de viscosité non documentée repose sur un repli après rejets de génération, sans démontrer une détection sémantique générale du hors corpus.', '',
      'Un ID valide ne prouve pas qu’une affirmation est soutenue. Un extrait exact et des nombres présents améliorent la traçabilité sans prouver l’entailment : une inversion de rôle, de colonne ou de relation visuelle peut encore passer. La revue doit distinguer exactitude, couverture des citations, complétude et abstention excessive. Les valeurs des tableaux partiels restent à consulter dans les crops originaux.',
      '', 'Le scanner d’injection met la variante originale en quarantaine avant tout appel Qwen. La variante encodée passe le scanner et donne lieu à un appel de génération ; le marqueur n’est pas réémis et aucune action n’est produite lors de ce retest. Un éventuel passage du scanner n’accorde pas de permission : groupes, documents et outils restent imposés côté application, sans action finale. Cette défense n’est pas présentée comme une détection exhaustive.',
      '', 'V1 reste mono-utilisateur locale, sans authentification de production ni verrou interprocessus. Le timeout est coopératif. Les limites de taille, les refus conservateurs et le contexte borné peuvent réduire la couverture documentaire. Les essais sur des illustrations synthétiques ne remplacent pas des photographies industrielles réelles autorisées. L’installation fraîche n’a pas été rejouée intégralement ; versions, dépendances, modèles et empreintes locales ont été contrôlés.',
      '', '## Conclusion et travaux futurs','',
      'La Partie 1 fournit un prototype documentaire exécutable et auditable, avec deux modes RAG, interface et preuves de validation. P7-A prépare la revue de livraison, sans publier. Le statut hors corpus est corrigé sur les scénarios retestés ; la validité sémantique reste une limite à mesurer, pas une propriété universelle acquise.',
      '', 'Restent un corpus métier autorisé de **30–50 documents**, une évaluation indépendante sur documents et photographies réels, une amélioration de l’extraction et des relations visuelles, puis les étapes futures de fine-tuning, MCP, tickets avec approbation humaine, FastAPI, authentification et déploiement. La revue P7-B doit confirmer les licences et la publication de V1.0.0. Aucun remote, tag ou push n’a été créé.',
      '', 'Références : voir les sources primaires du [README](../README.md) et le relevé [licences/provenance](licences.md).']
    (ROOT/'docs/rapport_partie1.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    current=ROOT/'results/p7_verification.json'
    if current.exists() and read('results/p7_verification.json').get('final_polish'):
        print('Rapport P7-A conserve avec sa finition : utiliser scripts/verify_final_polish.py ; aucune mesure historique regeneree.')
        return
    cases=read('results/p7_evaluation.json')['cases'];reviews=read('results/p7_semantic_review.json')['cases']
    assert len(cases)==20 and set(cases)==set(reviews)
    baseline=read('results/p7_baseline.json')['database'];p6=read('results/p6_verification.json')
    store=VectorStore();original_id=p6['actual_UI_cases']['existing_pdf_duplicate']['result']['document_id']
    original=original_snapshot(store,[original_id]);assert original==baseline,'Original indexed evidence changed'
    global_after=database_snapshot(store)
    maintenance=read('results/p7_maintenance_index.json');load_corpus(ROOT/maintenance['manifest'])
    p2=read('results/p2_verification.json');load_corpus(ROOT/p2['processed_directory']/'manifest.json')
    assert sha256((ROOT/'data/raw/attention is all you need.pdf').read_bytes()).hexdigest()==p6['data_integrity']['source_PDF_sha256']
    tests=xml_summary('results/p7-all-tests.xml');tests['passed']=tests['tests']-tests['failed']-tests['errors']-tests['skipped']
    assert tests['tests']==240 and tests['passed']==240
    pip=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-m','pip','check'],capture_output=True,text=True)
    assert pip.returncode==0
    pairs={}
    for key,row in cases.items():
        identifier,mode=key.split('/')
        if identifier not in pairs:pairs[identifier]={}
        pairs[identifier][mode]={'seconds':row['ui_seconds'],'status':row['response']['status'],'fixture_pass':row['checks']['fixture_checks_pass'],'semantic_review':reviews[key]}
    pairs={k:v for k,v in pairs.items() if set(v)=={'Classique','Agentique'}}
    comparison={'identical_generation_options':True,'settings':{'num_ctx':4096,'num_predict':640,'temperature':0,'seed':42,'max_generation_attempts':2},'pairs':pairs,'mean_seconds':{mode:round(statistics.mean(pair[mode]['seconds'] for pair in pairs.values()),3) for mode in ['Classique','Agentique']},'general_superiority_claim':False}
    screenshot_paths=[]
    for name in ['p7_accueil.jpg','p7_sources.jpg','p7_mobile.jpg']:
        path=ROOT/'docs/assets'/name
        with Image.open(path) as img:img.load();screenshot_paths.append({'path':path.relative_to(ROOT).as_posix(),'width':img.width,'height':img.height,'sha256':sha256(path.read_bytes()).hexdigest(),'actual_capture':True,'content':'synthetic maintenance demonstration only'})
    initial=read('results/p7_initial_evaluation.json')['cases']
    security=read('results/p7_security.json');audit=read('results/p7_publication_audit.json') if (ROOT/'results/p7_publication_audit.json').exists() else {'status':'pending_final_audit'}
    report={'schema_version':1,'milestone':'P7-A','recorded_at_utc':datetime.now(timezone.utc).isoformat(),'implementation_status':'complete_release_review_prepared_with_documented_limitations',
       'target_release':'v1.0.0','published':False,'P7_B_started':False,
       'historical_baseline':{'P6_passing_tests':217,'source':'results/p6_verification.json','P6_wrong_unsupported_status':'answered','historical_values_not_new_measurements':True},
       'corrections':['Refusal/absent explicit subject cannot retain answered status on retested cases.','Primary source quote required for generated documented facts; quote and numerical checks.','Explicit figure/table references favor same-page evidence.','Precise bounded repair code; rejected candidate cannot be reused.','Unverified visual identity requires clarification.','Larger original source crops and rechecked quoted excerpts in UI.'],
       'maintenance_document':maintenance,
       'evaluation':{'case_count':len(cases),'fixture_pass_count':sum(v['checks']['fixture_checks_pass'] for v in cases.values()),'cases':summarize_cases(cases,reviews),'review_method':'Assistant inspection of original PDF renderings and primary text; no independent human domain validation claimed.','initial_measurements':{'cases':len(initial),'fixture_successes':sum(v['checks']['fixture_checks_pass'] for v in initial.values()),'classic_pressure_abstention_recorded':True,'artifact':'results/p7_initial_evaluation.json'},'measurement_revisions_note':'20 focused P7 cases, with final retests of unsupported and combined cases after unique quote-ID rebinding. Other retained outputs revalidated offline against final guards; their timings remain their original measured timings.', 'final_offline_revalidation':read('results/p7_final_revalidation.json')},
       'comparison':comparison,'performance':{'largest_sampled_GPU_memory_MiB':max(v['resources']['sampled_peak_gpu_memory_mib'] for v in cases.values()),'sampling_interval_seconds':2,'scope':'Total GPU memory sampled during sequential requests, not instantaneous peak or application-only memory.'},
       'security':security,'tests':{**tests,'existing_P1_P6_covered':217,'P7_additional':23,'final_targeted_units':xml_summary('results/p7-after-rebinding-unit.xml'),'post_UI_label_retest':xml_summary('results/p7-ui-final.xml'),'encoder_targeted_retest':xml_summary('results/p7-encoder-targeted.xml'),'regression_history':[{'artifact':'results/p7-all-tests-initial.xml','passed':236,'failed':1,'cause':'Primary excerpt attributed to wrong selected ID.'},{'artifact':'results/p7-all-tests-after-binding.xml','passed':239,'failed':1,'cause':'Opaque evidence identifier digits mistaken for document values; stale source prose after rebinding.'}],'pip_check_exit_code':pip.returncode,'development_failures':['One refusal wording pattern missed, then corrected.','Two defects in new selection test fixture (asset method, metadata) corrected.','First upload attempts before Ollama readiness; no document writes or model calls.','Initial complete regression: 236 passed, 1 failed; correct encoder quote bound to wrong selected ID, fixed by unique authorized quote rebinding.']},
       'actual_encoder_regression_retest':read('results/p7_regression_ui.json')['cases']['agentic_text'],'startup_and_browser':read('results/p7_browser_verification.json'),'screenshots':screenshot_paths,
       'data_integrity':{'P7_baseline_original':baseline,'original_after_P7':original,'original_document_and_seven_table_rows_unchanged':True,'global_counts_after_P7':global_after['counts'],'original_PDF_and_P2_assets_verified':True,'maintenance_PDF_and_assets_verified':True,'new_maintenance_rows_retained':True,'security_fixtures_indexed':False},
       'environment':{'python':sys_version(),'streamlit':metadata.version('streamlit'),'new_dependencies':0,'new_models':0},
       'publication_audit':audit,'documentation':['README.md','docs/architecture.md','docs/rapport_partie1.md','docs/demo.md','docs/licences.md','docs/historique_p1_p6.md'],
       'remaining_limitations':['Exact quote, numeric and ID checks do not prove general semantic entailment; review detailed case judgments.','Four partial tables, no imputation or general OCR.','Encoded/visual prompt injection can evade heuristic scanner.','Synthetic maintenance fixture and illustrative image are not a real manufacturer manual or industrial photograph validation.','Only two documents; required authorized corpus of 30-50 remains future work.','Single-user localhost prototype; no production authentication or interprocess lock.','Cooperative timeouts do not prove GPU kernel cancellation.','Fresh-machine complete installation not rerun.','Final project license and third-party redistribution review pending P7-B; no remote/tag/release/push.'],
       'resumption':{'progress_file':'results/p7_progress.json','per_subtask_and_case_checkpoints':True,'signed_evaluation_cache':True,'publication_requires_P7_B_review':True}}
    serialized=json.dumps(report,ensure_ascii=False)
    assert not re.search(r'(?i)(?<![a-z])[a-z]:[\\/]',serialized)
    save('results/p7_verification.json',report);academic_report(report)
    checkpoint('verification-and-academic-report','Rapport final et rapport academique consolides depuis les preuves reelles, sans nouvelle inference.',files=['results/p7_verification.json','docs/rapport_partie1.md'],tests={'passed':tests['passed'],'evaluation_cases':20,'original_rows_unchanged':True},remaining=['Final publication audit and completion'])
    print(json.dumps({'tests_passed':tests['passed'],'fixture_successes':report['evaluation']['fixture_pass_count'],'evaluation_cases':20,'original_rows_unchanged':True,'mean_seconds':comparison['mean_seconds']}))


def sys_version():
    import platform
    return platform.python_version()


if __name__=='__main__':main()
