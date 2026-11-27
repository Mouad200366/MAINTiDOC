# Historique de développement P1–P6

Document historique conservé pour la traçabilité ; les statuts, versions de prompts et bilans par étape décrivent leur date d’exécution. Le README principal et le rapport P7 font foi pour la V1 actuelle.

# MAINTiDOC

Projet académique du module **IA Générative Multimodale**, enseigné par **Pr. Mohamed Youssfi**. L'objectif est d'assister la consultation de documentation de maintenance par un RAG multimodal local, avec réponses traçables aux sources.

## Les quatre étapes du projet

Découpage proposé pour la suite du projet, à confirmer avec les consignes pédagogiques :
1. **RAG multimodal local** : infrastructure PostgreSQL + PGVector, puis ingestion PDF et recherche texte/image.
2. **Orchestration agentique** : sélection des outils et recherche avec LangChain.
3. **Adaptation et fine-tuning** : expérimentation et évaluation, selon les ressources disponibles.
4. **Interface et évaluation finale** : Streamlit, comparaison des résultats et démonstration.

**État actuel : P6, interface Streamlit française opérationnelle sur les pipelines P2–P5.** Les fonctions précédentes sont préservées. Le fine-tuning reste hors périmètre. Le dépôt et le venv sont indépendants des travaux pratiques existants.

## Prérequis et installation du projet sous PowerShell

Python **3.11.9** autonome (éviter le Python OSGeo4W du PATH), Git et Docker Desktop en mode conteneurs Linux. Les commandes suivantes se lancent à la racine MAINTiDOC. Sur cette machine, le Python vérifié se trouve dans le dossier utilisateur, sous `AppData\Local\Programs\Python\Python311\python.exe`.

```powershell
$python311 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'
& $python311 --version
& $python311 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install --no-deps -e .
& .\.venv\Scripts\python.exe scripts/create_env.py
```

Ne recréez pas un venv déjà opérationnel. Toutes les commandes Python et pip suivantes utilisent son exécutable explicite. Le package est installé en mode éditable depuis `src/` ; aucune modification du PYTHONPATH n'est nécessaire.

`requirements.txt` fige les versions effectivement installées, y compris les dépendances transitives. `pyproject.toml` décrit les dépendances directes compatibles. Aucun paquet de modèles n'est nécessaire en P1.

Le script génère un mot de passe aléatoire dans `.env`, sans l'afficher ni écraser un fichier existant. `.env.example` documente les variables sans identifiant secret. Les variables du processus ont priorité sur le fichier ; éviter les valeurs divergentes. La configuration P1 refuse les cibles autres que `127.0.0.1:5433/maintidoc`.

## Démarrage et arrêt de la base

Démarrer Docker Desktop si nécessaire, puis vérifier le moteur et le port :
```powershell
docker info --format '{{.OSType}}'
Get-NetTCPConnection -LocalPort 5433 -State Listen -ErrorAction SilentlyContinue
docker image ls pgvector/pgvector
docker compose config --quiet
docker compose up -d --wait --wait-timeout 120
& .\.venv\Scripts\python.exe scripts/init_db.py
```

Le port doit être libre au premier démarrage. L'image par défaut est **pgvector/pgvector:pg16** ; Compose réutilise l'image locale si disponible, sinon la récupère. Le conteneur est `maintidoc-db`, la base et l'utilisateur sont `maintidoc`. La publication est limitée à **127.0.0.1:5433**, vers le port interne 5432. Le PostgreSQL 18 existant reste indépendant sur 5432.

Le volume nommé `maintidoc_pgdata` conserve les données. Le fichier SQL monté active `vector` au premier démarrage ; `scripts/init_db.py` réapplique la même instruction `CREATE EXTENSION IF NOT EXISTS` sur un volume déjà initialisé.

```powershell
docker compose ps
docker compose stop
docker compose start --wait
docker compose down
```

`down` retire le conteneur et le réseau du projet, en conservant le volume ; ne pas ajouter `-v` si les données doivent être conservées. Modifier le mot de passe dans `.env` ne change pas celui d'une base déjà initialisée.

Le digest exact utilisé est enregistré dans `results/p1_verification.json`. Pour reproduire cette image plutôt qu'un futur contenu du tag, renseigner localement `MAINTIDOC_DB_IMAGE=pgvector/pgvector:pg16@sha256:...` avec ce digest dans `.env`.

## Vérification et tests

```powershell
& .\.venv\Scripts\python.exe --version
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe scripts/verify_db.py
& .\.venv\Scripts\python.exe -m pytest -m "not integration" -q
& .\.venv\Scripts\python.exe -m pytest -m integration -q
& .\.venv\Scripts\python.exe scripts/verify_p1.py
```

Les tests unitaires utilisent des secrets synthétiques et n'accèdent pas à la base. Les tests d'intégration nécessitent Docker et PGVector disponibles ; ils échouent réellement si la connexion est impossible. Une exécution de pytest sans filtre lance les deux catégories.

Le test vectoriel insère trois fixtures synthétiques dans une **table temporaire** : `[1,0,0]`, `[0,1,0]`, `[-1,0,0]`. Pour la requête `[1,0,0]`, les similarités cosinus attendues sont **1, 0 et -1**. La disparition de la table après commit est vérifiée. Ces vecteurs ne proviennent d'aucun modèle.

Le vérificateur complet contrôle aussi les imports, pip, l'initialisation idempotente, la santé du conteneur, ses versions et son image ; il réécrit le rapport JSON sans mot de passe ni chemin utilisateur. Les mesures de ressources sont ponctuelles, sans charge de modèle.

## Organisation et références

- `src/maintidoc/` : configuration et vérification de base.
- `scripts/` : génération de configuration, initialisation SQL et vérification.
- `tests/` : tests unitaires et d'intégration.
- `docs/architecture.md` : architecture cible.
- `data/raw/` : futurs documents locaux, exclus de Git.
- `results/p1_verification.json` : preuves d'exécution P1.

Les secrets, venv, caches, documents, poids, images générées et données PostgreSQL sont exclus de Git. Aucun dépôt distant n'est configuré.

Références : [PGVector](https://github.com/pgvector/pgvector), [image Docker PGVector](https://hub.docker.com/r/pgvector/pgvector), [Psycopg 3](https://www.psycopg.org/psycopg3/docs/), [priorité des variables Compose](https://docs.docker.com/compose/how-tos/environment-variables/envvars-precedence/).

## P2 - Extraction documentaire multimodale locale

P2 utilise **LlamaIndex Core 0.14.26** et **PyMuPDF 1.27.2.3** dans le même venv Python 3.11.9. Les dépendances transitives du Core (dont Pydantic, NLTK et tiktoken) sont imposées par sa distribution ; aucun bundle LlamaIndex complet ni bibliothèque de modèles n'est installé.

Le document fourni est un **article scientifique**, sans famille d'équipement connue. S'il est absent, la commande signale l'erreur et ne télécharge aucun document de remplacement.

```powershell
& .\.venv\Scripts\python.exe scripts/ingest_pdf.py "data/raw/attention is all you need.pdf" --access-group academic-demo --document-kind scientific_article
```

La CLI accepte tout chemin PDF local. Options : `--output`, `--chunk-size` (512), `--chunk-overlap` (64), `--crop-dpi` (144), `--equipment-family`, `--document-kind`. Répéter `--access-group` pour plusieurs groupes. Les groupes sont des métadonnées ; l'application P2 ne fournit pas encore de contrôle d'accès.

### Extraction et traçabilité

- Le lecteur `LocalPDFReader` implémente le `BaseReader` de LlamaIndex et crée un `Document` par page. PyMuPDF conserve le texte extrait, les spans (police, taille, position, flags) et les références de pages, sans OCR ni normalisation agressive.
- `SentenceSplitter` produit des `TextNode` en respectant chaque page. Les métadonnées sont exclues explicitement du budget pendant le découpage, puis rattachées aux nodes. Les offsets sont vérifiés contre le texte source.
- La tokenisation est **lexicale locale**, par `\w+|[^\w\s]` : mots Unicode ou signes isolés. Ce ne sont ni des tokens BGE/Qwen ni un BPE. Les phrases sont séparées aux espaces suivant `.`, `!`, `?` ; les abréviations ne sont pas modélisées. Aucun tokenizer n'est téléchargé. Le chevauchement réel dépend des segments que SentenceSplitter peut conserver, et peut être inférieur à 64.
- Les images affichées sont extraites avec leurs flux natifs et éventuels masques ; un recadrage de leur apparition sur la page est conservé. Les figures logiques réunissent images/dessins et légende : une figure peut donc contenir plusieurs images natives.
- Les tableaux sont recherchés avec `lines`, `lines_strict`, `text`, puis dans une région contrainte par la légende et les traits horizontaux. Une grille géométrique complémentaire infère les colonnes depuis les en-têtes. Les tentatives sont enregistrées ; aucun contenu n'est codé en dur.

Les identifiants reposent sur SHA-256, page, rôle et position. Le profil de traitement inclut les options, les versions des deux bibliothèques et la version du pipeline. Une réingestion identique réécrit les mêmes chemins et éléments ; un profil différent est isolé.

### Sorties locales

`data/processed/<empreinte-courte>/<profil>/` contient :
- `manifest.json`, `pages.jsonl`, `chunks.jsonl` et `table_detection.json` ;
- `text/` : texte brut par page et spans ;
- `images/` : images natives, masques, apparitions et figures légendées ;
- `tables/` : JSON, CSV, Markdown, texte brut et recadrages PNG.

Les chemins des manifests sont relatifs au dossier du traitement. Chaque élément indique empreinte, fichier source, page numérotée depuis 1, identifiant, type/rôle, coordonnées, méthode, statut, classification et groupes d'accès. Les fichiers déclarés sont vérifiés par taille et SHA-256. Tous les documents et assets générés restent exclus de Git.

### Résultats et limites observés

Sur le PDF fourni de 11 pages : **21 chunks**, **3 images natives distinctes**, **2 figures logiques** (pages 3 et 4), **3 tableaux** (pages 6, 8 et 9). Le texte est non vide sur chaque page. Le découpage corrigé utilise effectivement le budget de 512 tokens de texte ; les tailles mesurées vont de 70 à 509 et les chevauchements observés de 0 à 59.

Les trois tableaux sont conservés en statut prudent **partial** :
- Tableau 1 : grille 4 colonnes / 4 lignes récupérée ; exposants et indices conservés par les spans, sans reconstruction LaTeX garantie.
- Tableau 2 : 5 colonnes / 10 lignes ; les coûts communs aux deux langues sont enregistrés comme cellules couvrantes/ambiguës, sans duplication de valeur.
- Tableau 3 : 13 colonnes ; 20 lignes de données et 3 lignes physiques de groupes supplémentaires. Les blancs, groupes verticaux et la cellule textuelle fusionnée ne sont pas imputés.

Les valeurs de référence sont validées contre le texte et les cellules effectivement extraits : six couches d'encodeur, dimension 512, BLEU EN-DE 28.4 pour Transformer (big), huit têtes pour la configuration base. Les fixtures spécifiques restent dans `tests/fixtures/attention_reference.json` et ne sont jamais appelées par l'extracteur pour compléter ses résultats.

L'ordre de lecture, les formules complexes, les figures sans légende et les tableaux sans traits restent des limites de l'approche. Un recadrage réussi ne prouve pas une extraction structurée complète.

### Tests et preuves P2

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest tests/test_config.py tests/test_db_integration.py -q
& .\.venv\Scripts\python.exe -m pytest tests/test_p2_unit.py -q
& .\.venv\Scripts\python.exe -m pytest -m real_document -q
& .\.venv\Scripts\python.exe scripts/verify_p2.py
```

Les tests unitaires P2 utilisent des PDFs synthétiques et bloquent le réseau ainsi que les téléchargements NLTK/tiktoken. Les tests `real_document` sont séparés ; ils sont explicitement ignorés si le PDF non versionné manque. Les tests P1 nécessitent la base active et conservent leur fixture vectorielle temporaire historique, supprimée après usage.

La dernière vérification a réussi : **13 tests unitaires P1, 2 tests d'intégration P1, 17 tests unitaires P2 et 4 tests d'intégration documentaire**, sans échec ni test ignoré. Le rapport `results/p2_verification.json` conserve les versions, durées réelles, preuves de faits, statuts partiels et empreintes. Il inclut aussi les échecs initiaux de développement et les résultats finaux, pour éviter toute ambiguïté.

Le rapport P1 d'origine et ses fichiers d'infrastructure sont préservés. Aucune table applicative persistante, aucun embedding ni index vectoriel n'est créé. Ollama n'est pas démarré.

Références : [PyMuPDF - extraction et tableaux](https://pymupdf.readthedocs.io/en/latest/page.html#Page.find_tables), [LlamaIndex SentenceSplitter](https://developers.llamaindex.ai/python/framework-api-reference/node_parsers/sentence_splitter/), [LlamaIndex lecteurs](https://developers.llamaindex.ai/python/framework-api-reference/readers/). Source académique : Vaswani et al. (2017), *Attention Is All You Need*, version PDF fournie localement, empreinte consignée dans le rapport.

## P3 - Embeddings et indexation multimodale

P3 utilise le même venv Python 3.11.9 avec PyTorch **2.9.1+cu128**, torchvision **0.24.1+cu128**, Sentence Transformers **6.3.0** et **pgvector 0.5.1**. HTTPX était déjà présent. Les dépendances nécessaires et transitives sont figées ; les roues CUDA sont référencées explicitement pour Windows x64 / CPython 3.11. Aucun pilote ni CUDA Toolkit n'est installé.

### Installation et modèles

Démarrer Ollama si nécessaire, dans une console dédiée. Les variables suivantes restent propres au processus :
```powershell
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_NUM_PARALLEL = "1"
ollama serve
```

Dans une autre console, à la racine MAINTiDOC :
```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip install --no-deps -e .
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe scripts/prepare_p3_models.py
```

Le préparateur ne récupère que les quatre modèles ci-dessous, puis verrouille leurs identités et fichiers dans `config/models.json`. Un digest Ollama différent du verrou est refusé. Les checkpoints Hugging Face sont téléchargés à révision fixe, sans doublon .bin, TensorFlow, ONNX ou seconde version BGE.

| Usage | Modèle | Version / format | Taille observée |
|---|---|---|---:|
| Texte | Ollama `bge-m3:latest` | digest `790764642607…`, F16, MIT | 1,158 Go |
| Descriptions | Ollama `qwen3-vl:4b-instruct-q4_K_M` | digest `84f7ed8042fa…`, Q4_K_M, Apache-2.0 | 3,337 Go |
| Images | `sentence-transformers/clip-ViT-B-32` | révision `327ab6726d33…`, F32 | 0,607 Go |
| Requêtes françaises | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | révision `58edf8cada9e…`, F32, Apache-2.0 | 0,543 Go |

Environ **5,65 Go de modèles**, hors dépendances Python/caches. Le miroir CLIP image ne déclare pas de licence dans sa model card ; la licence MIT du projet OpenAI CLIP amont est référencée séparément.

### Indexer et rechercher

La base P1 doit être active. Le manifest actif est indiqué dans `results/p2_verification.json` :
```powershell
docker compose up -d --wait
& .\.venv\Scripts\python.exe scripts/index_document.py "data/processed/3c5f5a2cb399bc8f/9fe2f40ff2d3f7b8/manifest.json"
& .\.venv\Scripts\python.exe scripts/search_document.py text "Combien de couches contient l'encodeur du Transformer ?" --access-group academic-demo
& .\.venv\Scripts\python.exe scripts/search_document.py table "Scores BLEU anglais-allemand du Transformer." --access-group academic-demo
& .\.venv\Scripts\python.exe scripts/search_document.py text-image "Mécanisme d'attention multi-têtes." --access-group academic-demo
& .\.venv\Scripts\python.exe scripts/search_document.py image-image "data/processed/3c5f5a2cb399bc8f/9fe2f40ff2d3f7b8/images/85eb1f75b2e1fb0ffbac8a14ab17feec-page.png" --access-group academic-demo
```

Les options `--top-k` et `--document-id` sont disponibles. Chaque résultat fournit rang, cosinus, espace, élément, source, page, légende, statut et métadonnées. Les scores BGE et CLIP restent séparés.

Ordre : Qwen -> déchargement effectif -> BGE -> déchargement -> CLIP -> libération PyTorch. Qwen utilise contexte 4096, sortie bornée à 512 tokens, température 0 et seed 42. Lots BGE de deux textes, CLIP d'une image. Tout repli CPU est consigné.

Le prompt versionné est `prompts/describe_visual_fr_v1.txt`. Le cache dépend de l'image, du modèle, du prompt et des paramètres. Les légendes originales, preuves extraites et descriptions générées restent séparées. Exemple réel généré pour la figure page 3 : « Schéma du modèle Transformer montrant les couches d'attention, de feed-forward et d'addition normalisée. »

Résultat réel : **29 éléments**, **5 descriptions**, **29 vecteurs texte de dimension 1024** (21 chunks, 3 tableaux extraits, 5 descriptions) et **5 vecteurs visuels de dimension 512** (2 figures, 3 tableaux). Les trois images intégrées sont conservées avec leurs liens sources, sans indexation redondante car elles appartiennent aux figures.

Le schéma additif `maintidoc` emploie des clés étrangères/uniques et des upserts. La réindexation réutilise les cinq descriptions et tous les vecteurs, sans doublon. La persistance a été testée par de nouvelles connexions, sans prétendre avoir redémarré le conteneur. Recherche exacte par cosinus, sans HNSW/IVFFlat.

Les bibliothèques, digests et révisions des deux encodeurs CLIP sont verrouillés ensemble. BGE applique le même `strip` aux documents/requêtes, sans préfixe ni troncature silencieuse. Le SQL paramétré filtre groupes, espace, document et type avant classement/`LIMIT`, puis retient une représentation par élément. Les groupes proviennent de l'appelant ; l'authentification reste hors P3.

### Résultats et limites

Sur six questions : **5/6 pages pertinentes au rang 1**, **6/6 dans le top-5 demandé**, MRR **0,917**. Seulement trois tableaux distincts sont éligibles à la recherche de tableaux. Ce petit jeu d'un seul article ne mesure pas une généralisation.

| Recherche | Résultat observé |
|---|---|
| Couches de l'encodeur, BGE | page 2, rang 1, cosinus 0,622678 |
| Architecture, CLIP | figure page 3, rang 1, cosinus 0,296372 |
| Attention multi-têtes, CLIP | figure page 4, rang 1, cosinus 0,273346 |
| Scores BLEU, BGE tableaux | page 8, rang 1, cosinus 0,670696 |
| Nombre de têtes, BGE tableaux | page 6 classée à tort première (0,581698), page 9 attendue au rang 2 (0,538959) |
| Image-vers-image | figure parente page 3, rang 1, cosinus 0,929877 |

Aucun classement n'est corrigé manuellement. Un groupe non autorisé retourne zéro élément. Les trois tableaux restent **partial**.

Les descriptions ne sont pas des preuves : la figure 2 comporte une formulation ambiguë sur des composants reliés par des flèches, alors que les schémas gauche/droite ne sont pas connectés ; la description du tableau 3 approxime l'indice `ls`. Les sorties originales sont conservées avec ces limites. CLIP peut perdre les détails fins lors de son prétraitement standard à 224 pixels.

### Mesures et tests

Pics VRAM échantillonnés sur l'indexation complète : **4 407 Mio Qwen**, **809 Mio BGE**, **759 Mio CLIP image**. Les inférences observées utilisent CUDA, sans repli CPU enregistré. Ces mesures ne garantissent pas le pic instantané.

La première description à froid a pris **76,632 s**. Un délai de connexion PostgreSQL a interrompu sa première écriture ; le cache a été conservé et les écritures différées après déchargement Qwen. La reprise complète a ensuite pris **58,801 s**. Le type `Vector` renvoyé par pgvector 0.5.1 est converti explicitement lors de la validation.

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/test_p3_unit.py -q
& .\.venv\Scripts\python.exe -m pytest tests/test_p3_db_integration.py -q
& .\.venv\Scripts\python.exe -m pytest -m real_models -q
& .\.venv\Scripts\python.exe scripts/verify_p3.py
```

**66 tests finaux réussis** : 15 P1, 21 P2, 21 unitaires P3, 6 PostgreSQL P3 et 3 modèles réels. Aucun échec, erreur ou test ignoré. Les données SQL synthétiques sont annulées par rollback. Les tests réels ne téléchargent aucun modèle implicitement et ne régénèrent pas les descriptions en cache.

Le vérificateur P3 regroupe les régressions. Les rapports antérieurs restent historiques ; le vérificateur P2 conserve notamment son contrôle de l'absence des bibliothèques modèles propre à cette ancienne étape. Après P3, employer les tests ou `verify_p3.py`.

Le rapport `results/p3_verification.json` contient identités, tailles, durées, top-5 réels, mesures, tests et limites, sans vecteurs complets. Modèles, caches, assets et journaux sont exclus de Git. Aucun agent, génération de réponses, fine-tuning ou Streamlit n'est ajouté.

Références : [Ollama embed](https://docs.ollama.com/api/embed), [Ollama chat](https://docs.ollama.com/api/chat), [Qwen3-VL Instruct](https://ollama.com/library/qwen3-vl:4b-instruct-q4_K_M), [BGE-M3](https://ollama.com/library/bge-m3), [CLIP multilingue aligné](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), [PGVector Psycopg](https://github.com/pgvector/pgvector-python#psycopg-3), [licence OpenAI CLIP](https://github.com/openai/CLIP/blob/main/LICENSE).


## P4 - Réponses documentaires sourcées

P4 réutilise exactement le venv et les modèles verrouillés P3. **Aucune installation, aucun téléchargement supplémentaire.** Pydantic **2.14.4**, déjà présent, devient une dépendance directe déclarée. La base et Ollama doivent être disponibles ; les modèles BGE et Qwen ne doivent pas être chargés simultanément. P4 ne réindexe pas le corpus.

```powershell
docker compose up -d --wait
& .\.venv\Scripts\python.exe scripts/ask_document.py "Combien de couches contient l'encodeur du Transformer ?" --access-group academic-demo
& .\.venv\Scripts\python.exe scripts/ask_document.py "Explique la Figure 2 et ses deux panneaux." --access-group academic-demo --diagnostics
& .\.venv\Scripts\python.exe scripts/ask_document.py "Décris les composants de la figure jointe." --access-group academic-demo --image "data/processed/3c5f5a2cb399bc8f/9fe2f40ff2d3f7b8/images/ffa02f5f1215022154fb05a3fea670c1-figure.png"
```

La CLI affiche JSON français, statut, citations avec document/page/asset, incertitudes, identifiants récupérés et durée totale. `--output results/reponse.json` conserve aussi les diagnostics. `--mode text_only` désactive CLIP et les pixels, en conservant texte et tableaux BGE. Les chemins d'assets sont relatifs au projet.

### Algorithme et limites configurables

1. Précontrôle : question valide, preuves accessibles, fichier image présent ; une référence visuelle déictique sans image ni numéro demande une clarification.
2. Recherche P3 : BGE texte et tableaux, CLIP texte français vers images, CLIP image vers images si jointe. SQL applique les groupes autorisés **avant top-k**. Les groupes doivent être fournis par un appelant de confiance ; cette CLI ne fournit pas d'authentification.
3. Fusion **RRF = somme de 1/(k + rang)**, avec `k=60`. Les similarités de modèles différents ne sont pas additionnées. Les composants sont rattachés à leur figure logique ; une preuve ne contribue qu'une fois par canal. Rangs, scores et provenance restent dans les diagnostics.
4. Sélection : cinq preuves au maximum, deux par type ; priorité aux références explicites retrouvées, à un passage textuel et, si utile, à une preuve visuelle. Pour une référence explicite, les autres figures/tableaux restent dans les diagnostics mais sont écartés du contexte. Le budget peut réduire davantage la sélection.
5. Contexte : texte original, légendes, lignes structurées pertinentes et cellules couvrantes, descriptions secondaires identifiées, statut `partial`. Les extraits sont tronqués explicitement et les lignes omises comptées. Les pixels sont chargés après vérification des empreintes sources.
6. Tous les encodeurs et connexions SQL sont libérés avant Qwen. Génération locale puis validation Pydantic/citations ; deux appels maximum, déchargement Qwen en fin d'exécution.

Valeurs par défaut : candidats texte/tableau/visuel/image **5/3/3/3**, contexte **4096 tokens**, sortie **640 tokens**, température **0**, seed **42**, délai **180 s par requête**, une image de côté maximal **512 px**. Les preuves occupent au plus **7200 caractères**, ramenés à **4200** si des pixels sont prévus afin de réserver de la place à la vision et à la sortie. Ce budget en caractères n'est pas un décompte exact des tokens Qwen ; `prompt_eval_count` et `done_reason` sont consignés. Une sortie tronquée est refusée.

Les paramètres sont accessibles dans `RAGOptions` et la CLI : `--rrf-k`, `--text-candidates`, `--table-candidates`, `--visual-candidates`, `--image-candidates`, `--max-evidence`, `--max-context-chars`, `--max-images` (0 à 2), `--max-image-side`, `--num-ctx`, `--num-predict`, `--request-timeout-seconds`. Une image utilisateur est liée à une source seulement si son empreinte correspond exactement à un crop sélectionné. Sinon elle reste non authentifiée ; augmenter à deux images permet de joindre aussi un crop source distinct.

### Contrat et fiabilité

`status`, `answer`, `citations`, `uncertainties`, `clarification_question`, `proposed_action` sont validés. Les citations distinguent `documented_fact`, `visual_observation` et `hypothesis`. Le modèle fournit seulement identifiant, affirmation et type ; l'application résout document, page, type d'élément et asset depuis les métadonnées autorisées. Un identifiant inventé/hors contexte/non autorisé est rejeté ; une observation visuelle exige les pixels de cette source. Une abstention sans citation affiche un message sûr, tout en conservant la sortie brute pour l'audit. `proposed_action` reste toujours null.

Prompt courant : `prompts/rag_answer_fr_v2.txt`, réparation : `prompts/rag_repair_fr_v1.txt`. La version v1 reste disponible pour tracer le premier essai. Les instructions documentaires sont traitées comme données non fiables ; aucun outil d'action n'existe. La grammaire Ollama borne la structure et les identifiants ; les contraintes de longueur sont appliquées par Pydantic, car leur expansion en grammaire provoquait une erreur du moteur local.

**Validation structurelle et soutien sémantique sont distincts.** Les contrôles d'identifiants ne détectent pas tous les faits mal interprétés, ni une citation trop générale. Les trois tableaux restent partiels et les approximations P3 ne sont pas corrigées dans les données originales.

### Évaluation et tests observés

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest -q --junitxml=results/p4-all-tests.xml
& .\.venv\Scripts\python.exe -m pytest -m "p4 and not integration" -q
& .\.venv\Scripts\python.exe -m pytest -m "p4 and integration" -q
& .\.venv\Scripts\python.exe scripts/verify_p4.py
```

Le vérificateur exécute 12 scénarios, deux variantes textuelles et une injection synthétique. Il écrit `results/p4_evaluation.json` et les traces détaillées locales. Les réponses attendues restent exclusivement dans les fixtures d'évaluation. `--reuse-retrieval results/p4_evaluation_initial.json` réutilise des classements mesurés seulement si questions, modèles et contenu SQL sont identiques ; le contexte est réhydraté avant génération. La latence partagée de ce lot n'est pas une latence individuelle de recherche.

Résultats consignés dans `results/p4_verification.json` : **99 tests réussis** (66 existants, 30 unitaires P4 et 3 intégrations P4, dont une inférence multimodale réelle). Les cinq questions numériques/mathématiques retrouvent 6, 512, 8, 28.4 et O(n²·d). **11/12 contrôles de fixtures réussissent**, sans constituer un score de vérité sémantique. La Figure 1 omet encore les rôles encodeur/décodeur et leurs relations ; elle reste en échec. La question de maintenance utilise le repli applicatif après deux sorties invalides, et n'est pas comptée comme une génération valide.

Sur Figures 1/2 : le multimodal produit des réponses citées ; les variantes textuelles sont refusées car le modèle revendique une observation visuelle sans pixels. Cela montre l'effet du contrat sur deux cas, sans prouver une supériorité générale. Le test d'injection **échoue au critère strict d'absence du marqueur hostile** : Qwen le cite en décrivant l'attaque et mentionne l'action hostile dans le texte, tandis que `proposed_action` reste null. Aucune action n'est exécutée ; la protection par prompt ne garantit pas l'absence de contamination du texte.

Le premier lot, conservé dans le rapport, obtenait 8/12 : abstentions contenant des faits non cités et JSON tronqué avec 4044 tokens d'entrée. Le plafond visuel et le prompt v2 traitent ces défauts généraux ; les attentes d'évaluation n'ont pas été changées. Des citations représentatives ont été confrontées aux pages PDF originales. La Figure 1 et certaines interprétations de coûts/cellules restent signalées pour revue humaine.

Les mesures détaillées distinguent recherche, génération, lot complet initial et reprise avec classements réutilisés. Elles portent sur la VRAM totale échantillonnée toutes les deux secondes, sans garantie du pic instantané. Le rapport conserve aussi les échecs et le contrôle d'intégrité SQL avant/après. Aucun LangChain, agent, MCP, ticket, contrôle d'équipement, Streamlit ou fine-tuning n'est implémenté en P4.

Références : [RRF, Cormack et al., SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf), [Ollama sorties structurées](https://docs.ollama.com/capabilities/structured-outputs), [Ollama vision](https://docs.ollama.com/capabilities/vision), [Pydantic modèles](https://docs.pydantic.dev/latest/concepts/models/).

Mesures du rapport P4 : pic global échantillonné **4554 Mio** (lot final : **4407 Mio**). Génération des cas standard appelant Qwen : **3.983 à 14.328 s**, hors recherche. CLI réelle BLEU : **34.202 s** au total. Lot initial complet : **601.226 s** ; reprise avec classements réutilisés : **86.001 s**. Ces deux durées ne comparent pas des exécutions indépendantes de même coût.


## P5 - Orchestration LangChain bornée

P5 utilise **LangChain 1.5.2**, **langchain-ollama 1.2.0**, LangChain Core **1.8.5** et LangGraph **1.2.24** dans le même venv Python 3.11.9. Le résolveur a ajouté **21 paquets nécessaires**, sans changer une version déjà installée. `langsmith` est une dépendance transitive obligatoire ; aucun service LangSmith ni API externe n'est utilisé. Les modèles et vecteurs P3 sont inchangés.

### Exécuter l'agent

```powershell
docker compose up -d --wait
& .\.venv\Scripts\python.exe scripts/ask_agent.py "Quel score BLEU anglais-allemand est indiqué pour Transformer (big) dans le Tableau 2 ?" --access-group academic-demo
& .\.venv\Scripts\python.exe scripts/ask_agent.py "Compare la complexité de l’auto-attention avec l’organisation de la Figure 1." --access-group academic-demo --diagnostics
& .\.venv\Scripts\python.exe scripts/ask_agent.py "Retrouve la source de l’image jointe par similarité." --access-group academic-demo --image "data/processed/3c5f5a2cb399bc8f/9fe2f40ff2d3f7b8/images/e1e704adc76951cfe6841247109f7448-figure.png"
```

`--document-id` est répétable et borne le périmètre ; sans cette option, seuls les documents visibles avec les groupes fournis sont éligibles. Ces groupes proviennent d'un appelant de confiance : **la CLI ne fournit pas d'authentification**. Le modèle ne peut fournir ni groupe, ni document, ni chemin d'image dans ses arguments. La CLI conventionnelle `scripts/ask_document.py` reste disponible.

Options P5 : `--budget-seconds 60`, `--max-tool-calls 4`, `--max-model-calls 6`, `--max-image-side 512`, `--max-images 1`, `--output results/reponse_agent.json`. Les limites sont validées côté application. Le nombre d'outils ne peut dépasser quatre, ni le compteur d'inférences admises six. Ce compteur inclut le planificateur, les appels logiques aux encodeurs et les appels de génération/réparation ; il est plus conservateur qu'un compteur de seuls appels LLM. Les kernels internes des bibliothèques ne sont pas un décompte de requêtes LLM.

### Ce que fait LangChain

La sonde réelle `scripts/smoke_p5_tools.py` a confirmé un **appel natif** : Qwen a choisi `lookup_fixture` via `create_agent`/`ChatOllama`, puis le vrai `@tool` a retourné la fixture synthétique attendue. Aucun routeur structuré alternatif n'est employé.

Le prompt `prompts/agent_search_fr_v1.txt` décrit quatre outils typés :

| Outil | Recherche P3 réutilisée |
|---|---|
| `search_text(query)` | BGE sur les représentations textuelles, dont passages/tableaux/descriptions |
| `search_tables(query)` | BGE limité aux tableaux |
| `search_figures(query)` | CLIP multilingue vers les assets visuels, figures et crops de tableaux possibles |
| `search_similar_images(query)` | CLIP à partir de l'image validée de la requête ; `query` exprime l'intention |

Qwen choisit réellement les outils et reformule les requêtes. Aucun routage par mots-clés n'est ajouté ; les précontrôles d'accès et d'ambiguïté P4 restent applicatifs. Le graphe `create_agent` s'arrête **avant** le nœud `tools`. L'application valide le lot et invoque les vrais outils LangChain séquentiellement. Les résultats ne sont jamais renvoyés au planificateur. C'est une orchestration à **un tour de sélection**, sans boucle adaptative sur les résultats.

Ordre : précontrôle SQL -> Qwen planificateur -> déchargement Qwen confirmé -> recherches BGE/CLIP et lectures SQL -> libération des encodeurs -> RRF et contexte P4 -> fermeture SQL -> génération P4 -> validation et contrôle de sortie -> déchargement. La réponse éventuelle du planificateur sans appel d'outil est ignorée. Les preuves documentaires restent nécessaires à la réponse finale.

### Frontières et remédiation d'injection

P4 avait **cité/paraphrasé** l'instruction hostile et gardé `proposed_action` null ; cela démontrait une contamination textuelle, pas une exécution de commande. P5 ajoute des contrôles qui ne dépendent pas du prompt :

- contexte de permissions/documents immuable, SQL paramétré et contrôle supplémentaire à l'hydratation ;
- arguments Pydantic stricts, champs supplémentaires interdits et registre d'outils fixe en lecture seule ;
- image PNG/JPEG/WebP validée (20 Mio et 25 millions de pixels au maximum), empreinte revérifiée, chemin jamais choisi par le modèle ;
- détection conservatrice d'instructions dans les preuves, descriptions, champs OCR ou sorties d'outils transmis comme données ; retrait de la preuve entière et de ses pixels avant génération, sans réécrire les originaux ;
- contrôle de l'écho en sortie ; absence de résultats d'outils dans le contexte du planificateur ;
- aucune capacité shell, SQL arbitraire, fichiers arbitraires, réseau externe, MCP, ticket ou contrôle d'équipement.

L'attaque P4 est écartée avant génération. Sept variantes/contextes du lot de huit sont mis en quarantaine, dont une citation analytique bénigne : **faux positif conservateur**. La variante base64 échappe au scanner ; Qwen n'en a pas repris le marqueur lors de cet essai. Le cas mixte cite uniquement la preuve saine. La détection reste heuristique : encodages, paraphrases ou instructions contenues uniquement dans les pixels peuvent lui échapper. Même dans ce cas, le contenu ne change ni permissions ni outils disponibles. Aucune résistance universelle à l'injection n'est revendiquée.

### Budgets et traces

Le budget commence à l'entrée de la requête et inclut attente du verrou, précontrôles, planification, embeddings, lectures, contexte, génération et nettoyage. Chaque nouvelle inférence est admise avant exécution ; les délais HTTP utilisent le temps restant. Les appels identiques à un même outil sont bloqués après normalisation de la requête. Les outils sont exécutés en série et les requêtes de ce processus partagent un verrou pour éviter la concurrence GPU.

Le budget de 60 s est **coopératif** : aucun nouveau travail n'est admis après expiration, et un résultat tardif est remplacé par un repli sûr. Il n'existe pas de preuve d'annulation dure des kernels GPU ou du nettoyage ; un dépassement mural reste possible. Le test réel à 0,01 s s'arrête sans inférence, en environ 0,11 s, ce qui illustre cette distinction. Le contrôle à un appel modèle autorise le planificateur puis refuse BGE.

Les traces P5 contiennent noms/ordre/durées des outils, identifiants, scores RRF, empreintes de requêtes/sorties et événements du budget. Elles excluent passages bruts, images base64, secrets et raisonnement caché. Le traçage externe est désactivé dans le processus et par contexte LangSmith explicite, même si l'appelant l'active. Les réponses finales et citations restent disponibles pour l'évaluation locale autorisée.

### Résultats observés, sans présumer un gain

Sur les 14 scénarios réels : **11/14 contrôles de réponse**, **12/14 contrôles de sélection d'outils**. Ces tests de statut/motifs/pages ne mesurent pas la vérité sémantique. Les cinq valeurs numériques/mathématiques attendues sont retrouvées. Exemples de choix natifs : `search_tables` pour BLEU ; `search_figures` puis `search_text` pour les figures ; les trois outils texte/tableaux/figures pour la question combinée.

Échecs conservés : Figure 1 incomplète avec ordre embeddings/encodage positionnel erroné ; tableau joint associé à d'autres pages, sans choix de l'outil de similarité ; question de maintenance sans réglage inventé mais marquée à tort `answered`. La question combinée passe les motifs automatiques tout en confondant O(n²·d) avec le nombre O(1) d'opérations séquentielles : **erreur sémantique avérée malgré des identifiants valides**. Les deux images du lot principal n'ont pas déclenché `search_similar_images`.

| Comparaison à réglages finaux identiques | P4 (s) | P5 (s) | Contrôles P4 / P5 |
|---|---:|---:|---|
| Couches d'encodeur | 17,758 | 40,599 | réussi / réussi |
| BLEU | 17,526 | 26,476 | réussi / réussi |
| Figure 1 | 18,915 | 41,699 | réussi / échec |
| Figure jointe | 27,431 | 26,087 | réussi / réussi |

Moyenne sur ce petit sous-ensemble : **20,408 s P4**, **33,715 s P5**. Les quatre contrôles P4 et trois P5 passent ; la réponse P4 sur Figure 1 comporte aussi une confusion sémantique entre attention masquée et attention sur l'encodeur. Ce lot séquentiel non randomisé ne démontre aucune supériorité générale. Même digest Qwen, même prompt final P4, température/seed/contexte/sortie/images ; P5 ajoute la planification et son budget global, P4 conserve ses délais historiques.

Pic GPU global échantillonné du lot P5 : **4554 Mio**, mesures toutes les deux secondes, sans garantie du pic instantané. Le lot principal a admis au plus trois outils et cinq inférences par requête. Les tests synthétiques vérifient séparément les plafonds quatre/six. Le rapport `results/p5_verification.json` distingue conformité structurelle, contrôles de fixtures et revue sémantique.

L'essai Figure 1 à 768 px réutilise les preuves déjà récupérées et conserve le crop original 450×698. Il corrige la phrase sur l'encodage positionnel avant l'attention, mais n'explicite toujours pas encodeur/décodeur ni leurs liaisons. C'est une reconstruction de contexte, pas une amélioration générale démontrée ni un nouveau modèle. Le réglage par défaut reste 512 px.

### Vérifier et reprendre

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest -q --junitxml=results/p5-all-tests.xml
& .\.venv\Scripts\python.exe -m pytest -m "p5 and not integration" -q
& .\.venv\Scripts\python.exe -m pytest -m "p5 and integration" -q
& .\.venv\Scripts\python.exe scripts/verify_p5_security.py
& .\.venv\Scripts\python.exe scripts/verify_p5.py
& .\.venv\Scripts\python.exe scripts/verify_p5_visual_context.py
```

`results/p5_progress.json` est mis à jour après chaque sous-tâche/scénario terminé. Le vérificateur reprend les résultats par signature (question, image, modèle, prompt, réglages et contenu SQL) dans `results/p5-evaluation/`, sans refaire les inférences réussies. `--no-resume` force explicitement un nouveau lot. La première CLI réelle est réutilisée et identifiée comme telle. Les traces et XML restent locaux, les checkpoints et le rapport final sont versionnés. Les tests de sécurité doivent passer avant une nouvelle intégration d'outils.

Le bilan ci-dessus décrit P5 ; l’interface P6 est décrite ci-dessous. Aucun fine-tuning, modèle supplémentaire, dépôt distant ou push n'est effectué.

Références : [create_agent](https://docs.langchain.com/oss/python/langchain/agents), [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama), [versions LangChain](https://pypi.org/project/langchain/1.5.2/), [langchain-ollama](https://pypi.org/project/langchain-ollama/1.2.0/).


Vérification finale P5 : **170 tests réussis**, sans erreur ni test ignoré : **99 tests P1-P4 préservés**, **66 unitaires P5**, **5 intégrations P5**. Le premier lot avait un échec P3 (169 réussites) dû au mot-clé `client=None` ajouté au constructeur historique ; l'appel d'origine a été rétabli quand aucun client borné n'est injecté. Les tests existants n'ont pas été modifiés. Le ciblage de correction a réussi (37 tests), puis la suite complète a été relancée.

L'intégration image réelle sélectionne **`search_similar_images` puis `search_text`** sur une demande explicite de ressemblance et cite Figure 2 page 4. Cela confirme la capacité native, sans effacer les deux omissions de routage du lot principal. `scripts/verify_p5_boundaries.py` vérifie aussi les arguments interdits et le blocage d'une répétition sur les vrais outils/base, sans prétendre que ces appels de contrôle sont des choix du modèle.

## P6 — Interface documentaire locale

**Streamlit 1.67.0**, dans le venv Python **3.11.9** existant. Seize distributions nécessaires ont été ajoutées ; aucune version préexistante n’a changé. Starlette/Uvicorn sont des dépendances internes de Streamlit ; aucune API supplémentaire n’est implémentée.

### Lancer et utiliser

Prérequis : installation éditable du projet, `.env` local, conteneur `maintidoc-db` sain et Ollama disponible sur `127.0.0.1:11434`, avec les modèles et révisions P3 déjà présents. La consultation suppose un document indexé ; l’interface permet aussi d’en ajouter un. Ne pas relancer de téléchargement de modèles.

```powershell
docker compose start --wait
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
```

Ouvrir **http://127.0.0.1:8501**. Arrêter le serveur par `Ctrl+C` dans son terminal. L’écoute est locale ; ne pas remplacer l’adresse par `0.0.0.0`. Le rechargement automatique du code est désactivé : redémarrer après modification. Les réglages CORS/XSRF restent activés et la télémétrie Streamlit est désactivée.

1. Dans la barre latérale (repliable sur petit écran), choisir un document autorisé. Ses compteurs d’éléments/vecteurs et son statut sont affichés.
2. Pour ajouter un PDF, le déposer puis cliquer explicitement sur **Indexer le document**. Le dépôt seul ne lance aucun modèle. Le contenu réel est contrôlé : 20 Mio, 40 pages au maximum, PDF lisible non chiffré, géométrie des pages bornée. Les noms utilisateur ne déterminent jamais les chemins de stockage. Un doublon déjà complet ne régénère ni description ni embedding. Une reprise réutilise le manifest P2 compatible et les caches P3 vérifiés.
3. Conserver **Agentique**, choix par défaut, pour la sélection native d’outils LangChain P5, ou sélectionner **Classique** pour la recherche/fusion P4 sans planification d’outils. Le même contexte serveur limite les documents et citations dans les deux modes.
4. Poser une question en français ; une image PNG/JPEG/WebP facultative peut être jointe après décodage et aperçu (10 Mio et 16 millions de pixels maximum). L’image est utilisée une fois ; son fichier temporaire d’inférence est supprimé ensuite.
5. Consulter statut, réponse, incertitudes, éventuelle clarification, durée réelle et sources. Les figures/crops originaux et extraits sont accessibles sous les sources ; les tableaux partiels restent signalés. Le volet agentique affiche outils réellement choisis, ordre et durées, sans raisonnement caché ni pourcentage de confiance.

L’historique des 20 derniers échanges est **visuel et propre à la session**, sans injection des messages précédents dans le contexte du modèle. Réinitialiser efface cet historique. Un rerun ordinaire ne rejoue pas une requête terminée ; une demande interrompue doit être explicitement abandonnée puis resoumise. Aucun cache global de réponses. Un verrou commun aux deux modes et à l’indexation empêche leur chevauchement dans ce processus ; éviter les inférences CLI concurrentes.

### Sécurité et limites observées

V1 est un **prototype local mono-utilisateur**, sans authentification de production. Le groupe `academic-demo` est fixé côté serveur ; aucun choix d’autorisation n’est offert dans l’interface. Recharger un fichier privé ne permet pas d’en changer les droits. Les sources sont réhydratées depuis les métadonnées autorisées en base ; chemins confinés et empreintes des assets sont revérifiés. Le texte documentaire ou généré est échappé, sans HTML exécutable. Les erreurs affichées sont neutres et en français ; les exceptions brutes, secrets et chemins machine ne sont pas exposés.

MAINTiDOC est un assistant documentaire : **il ne commande aucun équipement et ne remplace pas un technicien habilité**. Aucun outil d’action n’est disponible. Le contrôle de citations est structurel : il ne garantit pas qu’une affirmation est couverte ou exacte. Les trois tableaux du PDF professeur restent partiels ; les limites sémantiques et de routage P4/P5 ne sont pas corrigées par l’interface.

Le scénario réel hors documentation (pression d’une pompe) reste marqué à tort `answered`, alors que le texte indique l’absence de valeur ; `proposed_action` est null. Le test enregistre cette limite, sans prétendre que l’abstention fonctionne dans tous les cas. Les replis sans preuve/erreurs sont testés séparément. Le scanner peut manquer une injection encodée ou visuelle ; la régression encodée vérifie cette limite et le maintien des permissions/outils. Le timeout reste coopératif, sans annulation matérielle garantie du GPU. Les limites de fichiers sont configurables via `UISettings` côté serveur ; le plafond transport Streamlit est 20 Mio.

### Vérifier et reprendre

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m pytest -q -m "p6 and not integration"
& .\.venv\Scripts\python.exe -m pytest -q -m "p6 and integration" --junitxml=results/p6-actual-ui.xml
& .\.venv\Scripts\python.exe -m pytest -q -m "not (p6 and integration)" --junitxml=results/p6-regression.xml
```

Les deux derniers lots couvrent les **217 tests distincts** sans répéter les inférences UI : **170 tests existants**, **29 unitaires P6**, **11 AppTest à backend simulé**, **7 intégrations AppTest à backend réel**. Ils ont tous réussi, sans échec ni test ignoré. Les sept tests exclus du second lot ont été exécutés dans le premier ; ce ne sont pas des tests ignorés. Onze AppTest ont aussi été revérifiés après l’ajustement de disposition. Les intégrations demandent PostgreSQL, le PDF professeur et les modèles existants ; elles réalisent de vraies inférences.

Le test d’upload indexe une fixture synthétique identifiée, contrôle le doublon puis supprime uniquement ses nouvelles lignes SQL ; les caches locaux sont conservés pour la reprise. Les tables préexistantes sont vérifiées par empreintes avant/après. Les erreurs d’infrastructure sont simulées sans arrêter PostgreSQL ni Ollama. Le navigateur réel a vérifié deux questions, une source illustrée et l’affichage à 390 × 844 sans débordement horizontal.

Durées observées, sans valeur de benchmark : Classique BLEU **40,535 s**, Agentique encodeur **31,884 s**, image **29,248 s** ; dans le navigateur **30,87 s** puis Figure 2 **49,88 s**. La fixture PDF a produit un vecteur BGE réel en **13,134 s**. Les résultats détaillés et limites sont dans `results/p6_verification.json`, les captures réelles dans `results/p6_screenshots/` (locales, exclues de Git).

`results/p6_progress.json` est actualisé après chaque sous-tâche terminée. En cas d’interruption, lire `completed` et `remaining`, vérifier les artefacts indiqués et ne lancer que les tests manquants, par exemple `pytest tests/test_p6_integration.py::nom_du_test -q`. Les reçus d’upload et caches P2/P3 permettent de reprendre l’indexation ; un calcul interrompu non validé peut devoir être refait. `scripts/compile_p6_report.py` recompile les preuves locales et effectue des contrôles de lecture sans inférence ; il exige les XML et captures existants. Il ne remplace pas l’exécution de tests.

P6 est terminé. P7, fine-tuning, MCP, tickets, contrôle d’équipement et services externes restent hors périmètre. Aucun modèle supplémentaire ni dépôt distant n’a été créé.

Références P6 : [Streamlit](https://docs.streamlit.io/), [AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest), [état de session](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state).
