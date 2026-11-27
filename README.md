# MAINTiDOC

**Assistant documentaire multimodal et agentique pour la maintenance.** Projet académique du module **IA Générative Multimodale**, enseigné par **Pr. Mohamed Youssfi**.

La Partie 1 fournit un RAG local texte/image, une orchestration LangChain native et une interface Streamlit française. Elle aide à retrouver et vérifier des informations ; **elle ne commande aucun équipement et ne remplace pas un technicien habilité**. Cette première livraison **v1.0.0 de la Partie 1** constitue un prototype académique local ; elle ne marque pas la fin du projet global ni une validation industrielle de production.

## Fonctionnalités et architecture

- PDF : extraction par page, passages LlamaIndex, figures et tableaux PyMuPDF, provenance et empreintes SHA-256.
- Index persistants PGVector : texte BGE-M3 (1024 dimensions), espace CLIP multilingue aligné (512 dimensions), caches de descriptions et embeddings.
- RAG classique : recherche multimodale, fusion RRF, contexte borné et génération Qwen sourcée.
- RAG agentique : sélection native LangChain de quatre outils de recherche, exécution séquentielle, budgets et génération finale sans outils.
- Interface : upload/indexation explicites, doublons sans recalcul, chat texte/image, sources originales, avertissements d’extraction et durées réelles.
- Contrôles : périmètre serveur, validation des citations, extraits primaires exacts, contrôle numérique conservateur et abstention/clarification.

```mermaid
flowchart LR
  PDF[PDF local autorisé] --> P2[Extraction texte / figures / tableaux]
  P2 --> P3[BGE-M3 et CLIP / descriptions Qwen]
  P3 --> DB[(PostgreSQL + PGVector)]
  UI[Streamlit : question et image] --> MODE{Mode}
  MODE --> C[Classique : récupération multimodale]
  MODE --> A[Agentique : sélection native LangChain]
  A --> C
  DB --> C
  C --> CTX[Preuves autorisées / RRF / contrôle des instructions]
  CTX --> Q[Qwen3-VL sans outils]
  Q --> V[Citations et extraits vérifiés / repli sûr]
  V --> UI
```

Détails : [architecture](docs/architecture.md), [rapport académique](docs/rapport_partie1.md), [démonstration](docs/demo.md), [licences et revue de publication](docs/licences.md). Les étapes historiques sont conservées dans [le journal P1–P6](docs/historique_p1_p6.md) ; leurs résultats ne constituent pas de nouvelles mesures P7.

## Technologies et modèles verrouillés

| Composant | Version / identité utilisée |
|---|---|
| Python / PyTorch | 3.11.9 / 2.9.1+cu128 |
| LlamaIndex Core / PyMuPDF | 0.14.26 / 1.27.2.3 |
| PostgreSQL / PGVector | 16.16 / 0.8.7, image `pgvector/pgvector:pg16` |
| LangChain / langchain-ollama | 1.5.2 / 1.2.0 |
| Streamlit / Pydantic | 1.67.0 / 2.14.4 |
| Qwen via Ollama | `qwen3-vl:4b-instruct-q4_K_M` |
| Texte via Ollama | `bge-m3:latest`, digest contrôlé malgré le tag mutable |
| CLIP image | `sentence-transformers/clip-ViT-B-32`, révision `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f` |
| CLIP texte multilingue | `sentence-transformers/clip-ViT-B-32-multilingual-v1`, révision `58edf8cada9e398793dca955574a48cbb7f18be2` |

`config/models.json` contient les digests Ollama, révisions et empreintes de fichiers HF. Aucune substitution silencieuse de modèle. Matériel de validation : RTX 3060 Laptop, 6 Gio de VRAM ; chargements GPU séquentiels. Le CUDA Toolkit n’est pas requis pour utiliser les wheels PyTorch fournies.

## Installation reproductible sous Windows / PowerShell

Les commandes sont exécutées à la racine du projet indépendant des TP. Utiliser Python 3.11.9 autonome, jamais OSGeo4W. Sur une installation neuve :

```powershell
$python311 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
& $python311 --version
& $python311 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install --no-deps -e .
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe scripts/create_env.py
```

Ne pas recréer le venv opérationnel. Les dépendances sont figées, avec URLs de wheels CUDA 12.8 pour Windows CPython 3.11. La validation P7 contrôle l’environnement installé ; une réinstallation complète sur machine vierge n’a pas été effectuée. Les téléchargements d’une installation neuve nécessitent le réseau. Le script `.env` génère un secret local sans l’afficher ni remplacer un fichier existant.

### PostgreSQL et Ollama

Docker Desktop doit utiliser les conteneurs Linux. Avant le premier démarrage, vérifier que `127.0.0.1:5433` est libre. Le PostgreSQL existant sur 5432 reste indépendant.

```powershell
docker info --format '{{.OSType}}'
docker compose config --quiet
docker compose up -d --wait --wait-timeout 120
& .\.venv\Scripts\python.exe scripts/init_db.py
& .\.venv\Scripts\python.exe scripts/verify_db.py
& .\.venv\Scripts\python.exe -c "from maintidoc.indexing.store import VectorStore; VectorStore().initialize()"
ollama --version
ollama list
```

Si Ollama est arrêté, lancer `ollama serve` dans un terminal séparé ; conserver son écoute locale. Sur la machine validée, les quatre modèles sont déjà présents. **Ne pas relancer leur préparation pour une simple démonstration.** Sur une nouvelle machine, `scripts/prepare_p3_models.py` provisionne uniquement les identités prévues, peut télécharger les poids et refuse un digest Ollama différent du verrou existant ; vérifier les licences avant utilisation. Aucun nouveau modèle n’a été téléchargé pendant P7-A.

L’initialisation `VectorStore().initialize()` crée le schéma documentaire PGVector de façon idempotente, avant le premier accès au catalogue UI. Aucun PDF tiers n’est nécessaire : le manuel AUR-42 se génère localement, puis son upload initialise le corpus de démonstration.

Le volume `maintidoc_pgdata` est persistant. `docker compose stop` arrête la base, `docker compose start --wait` la redémarre. Ne pas utiliser `down -v` pour conserver les données. Le digest de l’image validée figure dans le rapport P1 ; `MAINTIDOC_DB_IMAGE` permet de le fixer plutôt que suivre un tag mutable.

## Ingestion, indexation et interface

```powershell
& .\.venv\Scripts\python.exe scripts/create_demo_manual.py
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
```

Ouvrir **http://127.0.0.1:8501**. Dans la barre latérale, déposer le manuel `data/raw/maintenance_synthetique_aur42.pdf`, cliquer **Indexer le document**, puis le sélectionner. Ce manuel original est explicitement fictif, avec un tableau, un diagramme, une illustration ambiguë et des procédures dans un simulateur ; il ne représente aucun constructeur. Le dépôt seul ne déclenche aucun modèle. L’indexation et les reprises réutilisent empreintes et caches ; les doublons complets n’invoquent aucun modèle.

Le PDF doit être lisible, non chiffré, limité à 20 Mio et 40 pages, avec géométrie bornée. Les images PNG/JPEG/WebP sont décodées avant traitement : 10 Mio, 16 millions de pixels maximum. Les noms utilisateur ne déterminent pas les chemins de stockage.

**Agentique** est le mode par défaut ; **Classique** utilise directement la récupération multimodale. Poser une question, joindre éventuellement une image et consulter les sources, extraits originaux, crops et incertitudes. Les tableaux partiels restent signalés. Les outils réellement choisis, leur ordre et leurs durées sont visibles sans raisonnement caché ni confiance inventée.

Exemples : « Quelle est la tension du moteur M1 de AUR-42 ? », « Distingue la pression nominale et la pression maximale du Tableau 1 », « Décris les connexions de la Figure 1 », « Quelle viscosité d’huile utiliser pour AUR-42 ? ». Les valeurs attendues sont des données d’évaluation, jamais des réponses codées dans le moteur.

Pour une ingestion CLI indépendante :

```powershell
& .\.venv\Scripts\python.exe scripts/ingest_pdf.py data/raw/maintenance_synthetique_aur42.pdf --access-group academic-demo --document-kind synthetic_manual
# Utiliser ensuite le chemin manifest.json indiqué par le profil produit :
& .\.venv\Scripts\python.exe scripts/index_document.py data/processed/EMPREINTE/PROFIL/manifest.json
```

Le manifest dépend du contenu et des options ; remplacer les deux segments indicatifs par ceux de l’extraction réelle. Éviter de réingérer avec un autre profil un document déjà indexé par l’interface. Pour la démo reproductible, privilégier l’upload UI ou `scripts/verify_p7.py --phase index`.

L’historique des 20 échanges est propre à la session et **n’est pas transmis comme mémoire au modèle**. Un rerun ne rejoue pas une réponse terminée. Réinitialiser efface la conversation ; une demande interrompue exige une reprise explicite. Aucun cache global de réponses. Un verrou commun sérialise les inférences de ce processus ; éviter les CLI concurrentes. Arrêter Streamlit par `Ctrl+C`. Après modification du code, redémarrer le serveur (watcher désactivé).

## Validation, résultats et reprise

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest -q -m "not integration"
# Suite complète avec services et modèles locaux ; peut prendre plusieurs minutes :
$env:MAINTIDOC_VERIFICATION_PHASE = 'P7'
& .\.venv\Scripts\python.exe -m pytest -q --junitxml=results/p7-all-tests.xml
Remove-Item Env:MAINTIDOC_VERIFICATION_PHASE
# Evaluation ciblée, cache de résultats signé et checkpoints :
& .\.venv\Scripts\python.exe scripts/verify_p7.py --phase evaluate
& .\.venv\Scripts\python.exe scripts/verify_p7_security.py
```

**Provenance de l’évaluation P7 :** 17 résultats ont été conservés après les dernières corrections et trois cas ont été réexécutés. Les 20 sorties ont ensuite été **revalidées hors inférence** avec les validateurs finaux et leurs sources autorisées ; cette opération ne constitue pas une nouvelle génération ni une nouvelle mesure de latence. La finition visuelle ne relance pas ce lot.

Les résultats nouveaux sont datés et séparés de l’historique P1–P6 dans `results/p7_verification.json`. Les contrôles de motifs/statuts/pages ne sont pas une preuve d’entailment ; une revue sémantique distincte confronte les affirmations à leurs preuves primaires. Les latences et la VRAM totale échantillonnée ne constituent pas un benchmark généralisable.

`results/p7_progress.json` est mis à jour après chaque sous-tâche/scénario terminé. Pour reprendre, lire `completed` et `remaining`, conserver les artefacts existants puis exécuter les seules étapes manquantes. L’évaluation réutilise une réponse seulement si la signature du code, des modèles, des données, de la question, de l’image et des options correspond ; une modification invalide son cache. Les reçus d’indexation et caches P2/P3 évitent les recalculs validés.

## Sécurité, précision et périmètre V1

Prototype **local mono-utilisateur**, pas une authentification de production. Le groupe `academic-demo` vient du serveur ; aucun widget ne permet d’étendre les droits. Filtrage SQL avant top-k, validation des IDs/documents et des assets confinés avec SHA-256. Les erreurs affichées sont neutres, le contenu non fiable est échappé et les réponses ne sont pas mises en cache globalement. Les traces externes sont désactivées ; CORS/XSRF restent actifs.

P7-A corrige le statut hors corpus par des contrôles conservateurs de sujet, refus et preuves primaires. Chaque fait généré doit fournir un extrait exact ; ses nombres et ceux de la réponse sont vérifiés. **Un extrait exact ne prouve pas à lui seul une relation sémantique correcte.** Les valeurs restent à vérifier dans les originaux. Les trois tableaux de l’article et celui du manuel fictif restent marqués partiels. Des erreurs de relations visuelles, de colonnes ou de sélection d’outils restent possibles.

Le scanner peut bloquer une citation analytique et manquer une instruction encodée ou visuelle. Les permissions et quatre outils de lecture ne dépendent pas de ce détecteur ; la génération finale ne possède aucun outil et `proposed_action` reste null. Le timeout est coopératif, sans annulation matérielle garantie du GPU. Ni score de confiance universel ni supériorité de l’agentique ne sont revendiqués.

## Structure et suite du projet

```text
app.py                  entree Streamlit
src/maintidoc/          config, ingestion, indexing, rag, agents, ui
scripts/                preparation, CLI, demo synthetique et verification
tests/                  unites, integration et fixtures d'evaluation
docs/                   architecture, rapport, demonstration et licences
config/models.json      identites et empreintes des modeles
compose.yaml            PostgreSQL + PGVector local et volume persistant
data/                   PDF, extractions, caches et uploads (non publies)
results/                rapports expurges suivis ; traces detaillees locales
```

Les secrets, `.env`, venv, poids, PDF, caches et données SQL sont exclus de Git. Les captures de démonstration publiables sont limitées aux fichiers explicitement autorisés sous `docs/assets/`. Le code original est sous **AGPL-3.0-only** ([LICENSE](LICENSE)) et le contenu original AUR-42 sous **CC0-1.0** ([dédicace](LICENSES/AUR-42.md)). Les [notices tierces](THIRD_PARTY_NOTICES.md) sont conservées ; les incertitudes de redistribution des poids et binaires sont détaillées dans [licences](docs/licences.md).

Le découpage de travail retenu comporte quatre axes : (1) RAG multimodal local, réalisé ici ; (2) orchestration agentique, démontrée avec LangChain ; (3) adaptation/fine-tuning, futur ; (4) interface/évaluation finale et intégrations, partiellement réalisées. Restent notamment un corpus autorisé de **30–50 documents**, une évaluation métier réelle, MCP, validation humaine des tickets, FastAPI, authentification et déploiement. Aucun de ces services futurs n’est simulé comme opérationnel.

Références primaires : [LlamaIndex](https://docs.llamaindex.ai/), [PyMuPDF](https://pymupdf.readthedocs.io/), [PGVector](https://github.com/pgvector/pgvector), [BGE-M3](https://huggingface.co/BAAI/bge-m3), [CLIP](https://github.com/openai/CLIP), [encodeur multilingue](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [LangChain](https://docs.langchain.com/oss/python/langchain/agents), [Streamlit](https://docs.streamlit.io/), [Ollama](https://docs.ollama.com/).

Correction P7-A de liaison des citations : un extrait attribué au mauvais ID peut être réassocié uniquement à une preuve primaire unique dans le contexte déjà sélectionné et autorisé. Aucun ID extérieur ni droit supplémentaire ne peut être introduit ; une ambiguïté reste refusée. Les observations visuelles ne sont pas réassociées par recherche textuelle. En cas de réassociation, la réponse reprend les affirmations validées, afin de ne pas conserver une attribution erronée dans la prose. Les identifiants opaques ne sont pas traités comme des valeurs numériques.


## Bilan de livraison P7-A et captures réelles

**240 tests réussis** (217 précédents et 23 nouveaux), aucun échec ni test ignoré dans le dernier lot complet ; `pip check` réussi. Les lots intermédiaires à 236/237 puis 239/240 et leurs corrections restent dans les preuves locales. Le test réel de l’encodeur répond de nouveau **6 couches**, avec sa source page 2 correctement rattachée.

Le lot ciblé P7-A comprend **20 cas évalués**, dont **18/20** passent les contrôles de fixtures. Figure 1 reste incomplète et la comparaison tableau/schéma s’abstient. Une revue sémantique distincte est conservée dans le rapport ; ce compte n’est pas une précision générale. Les cas hors corpus et d’ambiguïté retestés produisent une abstention ou clarification, sans réglage inventé.

| Mesure P7-A | Résultat observé |
|---|---|
| Comparaison sur neuf questions appariées | Classique : 22,436 s ; agentique : 27,316 s, mêmes options de génération |
| Indexation initiale du manuel fictif | 76,963 s ; 7 vecteurs texte, 3 visuels, 3 descriptions |
| Doublon du manuel | Zéro nouveau calcul de modèle |
| VRAM totale maximale échantillonnée | 4 554 Mio, sans garantie du pic instantané |
| Question sur les pressions dans le navigateur | 32,14 s, source page 1 et avertissement `partial` |

Ces moyennes incluent les précontrôles rapides et ne prouvent aucune supériorité générale de l’agentique. L’injection originale est écartée ; la variante encodée passe encore le scanner, sans écho du marqueur ni action dans le retest observé. Le document professeur, ses lignes SQL et ses assets sont inchangés ; les nouvelles lignes concernent le manuel fictif.

Captures **réelles**, sur le manuel synthétique uniquement :

![Interface desktop, barre latérale et manuel AUR-42](docs/assets/polish_desktop.jpg)

![Question et réponse réelles avec citation](docs/assets/polish_question_answer.jpg)

![Tableau original et avertissement d’extraction partielle](docs/assets/polish_source_table.jpg)

![Interface mobile corrigée, 390 × 844](docs/assets/polish_mobile.jpg)

Ces quatre captures sont réelles et montrent uniquement AUR-42 : trois vues desktop de **1440 × 900** et une vue mobile de **390 × 844**. Le [rapport de finition](results/final_polish_verification.json) donne leurs SHA-256 ; le [rapport P7](results/p7_verification.json) conserve aussi les empreintes historiques. Les trois captures P7-A antérieures sont conservées comme preuves historiques ; les quatre captures P6 restent locales.

Le dossier est préparé pour revue : [rapport académique](docs/rapport_partie1.md), [démonstration](docs/demo.md), [vérification P7](results/p7_verification.json) et [progression/reprise](results/p7_progress.json). Les licences sont approuvées. La publication P7-B autorisée vise **Mouad200366/MAINTiDOC**, public, branche `main`, release `v1.0.0`. Son état réel et ses liens sont consignés dans [la fiche de publication](docs/publication.md).


### Tests et documents fournis localement

| Tests | Prérequis documentaires |
|---|---|
| `pytest -m "not integration"` et `tests/test_p6_apptest.py` | Fixtures synthétiques versionnées ou générées en mémoire ; aucun PDF professeur, aucune inférence réelle pour AppTest |
| `tests/test_db_integration.py`, `tests/test_p3_db_integration.py` | PostgreSQL + PGVector ; données synthétiques, sans PDF tiers |
| `tests/test_p2_document_integration.py` | Article autorisé fourni localement sous `data/raw/attention is all you need.pdf` ; non redistribué |
| `tests/test_p3_real_models.py`, `tests/test_p5_integration.py`, `tests/test_p6_integration.py` | Modèles et corpus P2/P3 de l’article préparés localement ; fichiers/manifest correspondants requis |
| `tests/test_p4_integration.py` | Corpus de référence historique indexé, avec ses trois tableaux ; AUR-42 seul ne satisfait pas ces attentes |

Le filtre `not real_document` ne suffit pas à écarter tous les tests dépendant du corpus historique. Sur un clone sans PDF tiers, utiliser les tests unitaires et la démonstration AUR-42. La suite historique complète de 240 tests appartient au bilan P7-A et n’est pas présentée comme rejouée durant la finition.

### Vérification de la finition prépublication

Le 27 novembre 2026, **53 tests ciblés** ont réussi : 11 AppTest et 42 tests unitaires d’interface/configuration. `pip check` est valide. La suite complète historique n’a pas été rejouée. Le titre mobile est dégagé du bandeau Streamlit (20 px mesurés), sans débordement horizontal à 390 × 844. Un seul nouvel échange AUR-42 a servi aux captures (35,67 s affichées, sans valeur de benchmark).

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_p6_apptest.py tests/test_p6_unit.py tests/test_config.py -q
.\.venv\Scripts\python.exe -m pip check
```

La [progression de finition](results/final_polish_progress.json) et son [rapport](results/final_polish_verification.json) permettent de reprendre les contrôles sans relancer les évaluations P7. `scripts/verify_final_polish.py` est un consolidateur historique de la session 0.1.0, avec journaux/baselines locaux exclus de Git ; il ne doit pas réécrire le bilan après publication. Le contrôle P7-B est assuré par `scripts/audit_p7b_publication.py`. Aucun de ces consolidateurs ne remplace les tests exécutables sur un clone neuf. Aucune dépendance, donnée indexée ni logique IA n’a changé.

## Rapports publics et preuves privées

Les rapports expérimentaux complets sont conservés localement, octet pour octet, dans une archive privée sous `results/private/`, exclue de Git. Leurs SHA-256 ont été vérifiés avant et après assainissement. Les versions publiques omettent les extraits, légendes et cellules documentaires tiers ; la mention « Extrait documentaire conservé localement ; non redistribué. » signale chaque retrait. Les champs concernés et leurs empreintes sont recensés dans [le bilan d’assainissement](results/p7b_sanitization.json).

Les résultats numériques expérimentaux, statuts historiques, identifiants, références, pages, versions et contrôles de citations restent inchangés. Une citation retirée du rapport public ne constitue pas une nouvelle preuve ni une nouvelle validation. Pour rejouer les validations documentaires hors inférence, utiliser les preuves locales autorisées et les rapports privés ; les rapports publics seuls ne permettent pas de reconstruire les contextes. La fixture de recherche de l’encodeur utilise une regex abstraite conservant la cible numérique.

Certains tests d’intégration nécessitent le PDF tiers autorisé et le corpus préparé localement, comme indiqué dans le tableau des prérequis. La démonstration **AUR-42**, originale sous CC0-1.0, reste reproductible indépendamment de ce PDF. Aucune installation complète sur machine vierge n’a été retestée. Les scripts de mesure peuvent produire des traces documentaires locales : les assainir et répéter l’audit avant toute nouvelle publication.

Le suivi opérationnel `results/p7b_progress.json` et le rapport final `results/p7b_publication.json` sont locaux et exclus de Git. Ils contiennent les opérations réellement effectuées et le SHA du commit publié, sans archive privée ni identifiants. Le bilan d’assainissement public contient les champs retirés et leurs empreintes, sans leur contenu.
