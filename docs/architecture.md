# Architecture V1 — Partie 1

## Objectif et frontières

MAINTiDOC fournit une assistance documentaire locale et traçable à partir de PDF autorisés. Il ne contrôle aucun équipement et ne remplace pas un technicien habilité. La Partie 1 couvre ingestion, indexation, RAG classique/agentique et Streamlit ; fine-tuning, MCP, tickets approuvés, FastAPI et déploiement sont des travaux futurs.

```mermaid
flowchart TD
  PDF[PDF / validation PyMuPDF / empreinte] --> EXT[Pages, texte, figures et tableaux]
  EXT --> CH[Documents et TextNodes LlamaIndex]
  EXT --> VIS[Crops originaux et metadonnees]
  CH --> BGE[BGE-M3 : 1024 dimensions]
  VIS --> DESC[Descriptions Qwen : secondaires et cachees]
  DESC --> BGE
  VIS --> CLIP[CLIP image : 512 dimensions]
  BGE --> PG[(PostgreSQL 16 + PGVector)]
  CLIP --> PG
  UI[Streamlit / contexte serveur fixe] --> Q[Question et image optionnelle]
  Q --> MODE{Mode}
  MODE --> CLASSIC[Plan de recherche P4 fixe]
  MODE --> NATIVE[create_agent + ChatOllama : selection native]
  NATIVE --> TOOLS[Quatre outils de lecture sequentiels]
  CLASSIC --> RET[Récupération filtrée avant top-k]
  TOOLS --> RET
  PG --> RET
  RET --> RRF[RRF et selection des preuves]
  RRF --> GATE[Quarantaine heuristique et contexte borne]
  GATE --> GEN[Qwen3-VL sans outils]
  GEN --> CHECK[Contrats Pydantic / preuves primaires / citations]
  CHECK --> SOURCES[Rehydratation autorisee et assets verifies]
  SOURCES --> UI
```

## Ingestion et indexation

`ingestion/reader.py` crée un `Document` par page avec texte et positions. `SentenceSplitter` produit des nodes par page, avec tokenisation lexicale locale et chevauchement borné. Le budget n’est pas un compte exact de tokens BGE/Qwen. PyMuPDF extrait images embarquées, crops d’apparition, figures logiques et tableaux. Les méthodes de détection et états `complete`/`partial` restent enregistrés. Aucun OCR général ni imputation de cellules manquantes.

SHA-256, page, rôle et géométrie déterminent les IDs. Le profil inclut options, versions et version du pipeline. Le manifest conserve chemins relatifs, tailles et empreintes des assets, vérifiés lors de leur chargement. Les originaux ne sont pas réécrits pour corriger une réponse.

P3 charge les modèles existants en série : descriptions Qwen, embeddings texte BGE-M3, puis CLIP image. Le texte multilingue CLIP est aligné sur l’encodeur image. Les descriptions générées restent secondaires et ne constituent pas une preuve autonome. Les espaces 1024 et 512 dimensions sont distincts ; leurs cosinus ne sont pas additionnés. Identités, poids et prétraitements sont verrouillés dans `config/models.json` et dans les clés de cache.

PGVector a été retenu pour associer transactions PostgreSQL, métadonnées, autorisations et vecteurs dans une base locale cohérente, sans service vectoriel supplémentaire. Les sept tables `documents`, `elements`, `models`, `descriptions`, `description_sources`, `text_vectors`, `visual_vectors` conservent ces relations. Les filtres de groupes/documents précèdent le top-k ; la V1 réalise une recherche exacte, sans promesse de passage à un grand corpus sans mesure.

## Recherche, génération et correction P7-A

Le RAG classique P4 recherche texte, tableaux et images, fusionne les rangs avec RRF (k=60), déduplique les figures et limite le contexte. Une référence explicite à une figure/table privilégie l’asset correspondant et les textes des mêmes pages/document, pour limiter les citations périphériques. Ce resserrement peut omettre une explication sur une autre page ; une limite à évaluer sur un corpus plus large.

La préparation ferme les lectures SQL et décharge les encodeurs avant la génération. Le contexte contient passages et cellules primaires, provenance, statut d’extraction, avertissements et pixels originaux lorsque requis. Le profil courant utilise `num_ctx=4096`, `num_predict=640`, température 0 et graine 42, avec deux tentatives au plus. Les deux modes comparés utilisent ces mêmes options ; leurs plans de récupération diffèrent par construction.

`rag/grounding.py` ajoute des contrôles conservateurs : référence d’équipement explicite absente des preuves sélectionnées, réponse exprimant l’absence d’information, hypothèses seules, extrait primaire inexistant et nombres non soutenus. Le prompt v3 exige `source_quote` pour les faits documentés. Le générateur vérifie l’extrait contre texte/légende/grille primaires, sans accepter la description générée comme témoin. Les nombres des affirmations et d’une réponse factuelle sont confrontés aux extraits. Une identité d’équipement demandée à partir d’une image non authentifiée déclenche une clarification.

La validation conserve les restrictions d’IDs, groupes, pages et pixels pour une observation visuelle. Une sortie rejetée ne peut pas devenir un candidat de secours ; après la réparation bornée, l’application s’abstient. Les codes de rejet précis sont disponibles pour la réparation et l’audit, sans exception brute exposée à l’utilisateur.

**Ces contrôles ne constituent pas une preuve générale d’entailment.** Une relation fausse peut partager un extrait et ses nombres avec la source ; certaines formulations peuvent échapper aux heuristiques ou déclencher une abstention excessive. Les résultats séparent conformité structurelle, correspondance d’extrait et revue sémantique des relations/colonnes.

## Orchestration native et sécurité

P5 construit `create_agent(ChatOllama, tools=...)`, interrompu avant l’exécution des outils. Le modèle sélectionne noms et requêtes, puis l’application valide et exécute un seul lot séquentiel. Les outils sont `search_text`, `search_tables`, `search_figures`, `search_similar_images`. Ils ne créent ni action, ni ticket, ni accès shell/réseau arbitraire. Les arguments LLM n’incluent jamais groupes, documents ou chemins d’image.

`TrustedScope` reçoit le périmètre du code appelant. Hydratation et accès aux assets revérifient les droits et l’image utilisateur est liée par empreinte. Le budget P5 borne quatre outils, six appels logiques de modèle et 60 s par défaut. Le délai est coopératif, sans annulation matérielle garantie des kernels GPU. Aucun ordonnanceur interprocessus ni modification globale d’Ollama n’est ajouté.

`EvidenceGate` traite tout contenu documentaire comme non fiable et retire une preuve suspecte avec ses pixels, sans modifier l’original ni la base. Il bloque les instructions usuelles, peut surbloquer des citations analytiques et manquer les attaques encodées/visuelles. Les frontières de permissions et les outils de lecture ne dépendent pas du scanner. La génération finale n’expose aucun outil et `proposed_action` reste null. Les tests P7 reprennent les fixtures originales et encodées isolées, jamais indexées.

## Interface et persistance locale

`app.py` délègue à `ui/app.py`, tandis que `ui/service.py` adapte les pipelines existants. Le contexte de démonstration `academic-demo` est fixé côté serveur, sans sélecteur d’autorisation. V1 est mono-utilisateur local, sans authentification de production. La configuration limite Streamlit à `127.0.0.1:8501`, garde CORS/XSRF et désactive la télémétrie.

Les uploads sont décodés et bornés avant stockage dans des répertoires contrôlés par empreinte. Un clic explicite lance l’indexation. Un doublon complet ne relance aucun modèle ; les reçus et caches valides permettent la reprise. Un verrou commun aux deux modes et à l’indexation empêche les traitements coûteux concurrents dans le processus UI.

L’état de session conserve au plus 20 échanges, sans mémoire conversationnelle transmise au modèle ni cache global de réponses. Un rerun ne rejoue pas un échange terminé. Les erreurs sont des messages français statiques. Le texte non fiable est échappé ; seul le CSS statique utilise HTML. Les sources affichées viennent des métadonnées réhydratées, avec noms/pages/chemins contrôlés. Les crops originaux sont affichés à largeur adaptative ; les extraits cités sont revérifiés avant affichage. Les traces visibles excluent raisonnement caché et journaux bruts.

## Validation et livraison

Le PDF professeur reste le témoin scientifique historique. Le manuel AUR-42, original et explicitement fictif, fournit texte, table, diagramme, illustration ambiguë et procédures de simulateur pour un premier essai de maintenance. Il ne remplace pas un corpus métier autorisé de 30–50 documents.

`results/p7_progress.json` conserve les étapes terminées et le reste à faire. Les résultats nouveaux, signatures de reprise, qualité revue, latences, VRAM échantillonnée et intégrité des données sont consolidés dans `results/p7_verification.json`. Les rapports P1–P6 restent historiques. Dépendances, modèles et bases ne sont pas réinstallés pour la validation. Documents, poids, secrets, logs et données SQL sont exclus de la publication prévue. Les licences AGPL-3.0-only/CC0-1.0 sont approuvées ; l’autorisation de publication appartient à P7-B ; aucun tag/remote/push en P7-A.

Correction P7-A de liaison des citations : un extrait attribué au mauvais ID peut être réassocié uniquement à une preuve primaire unique dans le contexte déjà sélectionné et autorisé. Aucun ID extérieur ni droit supplémentaire ne peut être introduit ; une ambiguïté reste refusée. Les observations visuelles ne sont pas réassociées par recherche textuelle. En cas de réassociation, la réponse reprend les affirmations validées, afin de ne pas conserver une attribution erronée dans la prose. Les identifiants opaques ne sont pas traités comme des valeurs numériques.
