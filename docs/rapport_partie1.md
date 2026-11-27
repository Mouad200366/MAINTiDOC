# MAINTiDOC — Rapport de la Partie 1

Projet académique du module **IA Générative Multimodale**, enseigné par **Pr. Mohamed Youssfi**. Validation P7-A du 27 novembre 2026. Version de livraison visée : **v1.0.0**, sans publication ni tag à ce stade.

## Introduction et objectifs

MAINTiDOC facilite la consultation traçable de documents de maintenance en combinant texte, figures et tableaux. La Partie 1 démontre un prototype local, une orchestration native de recherches et une interface française. Elle ne réalise ni commande d’équipement ni diagnostic certifié ; le technicien habilité conserve la décision.

## Méthodologie

Les étapes P0–P6 ont établi environnement isolé, ingestion, indexation, génération et interface. P7-A réutilise ce socle, conserve ses documents et mesure un lot ciblé supplémentaire. Les attentes de fixtures restent séparées des prompts. Dix-sept résultats P7 ont été conservés et trois cas réexécutés après les corrections finales. Les vingt sorties ont été revalidées hors inférence contre les validateurs finaux, sans régénération générale ni modification des latences mesurées. La finition visuelle utilise un relevé distinct. Les mesures nouvelles, contrôles structurels et revue des sources sont distincts ; les succès du petit lot ne constituent pas une précision générale. La revue sémantique est effectuée par l’assistant sur les originaux rendus et le texte primaire, sans prétendre à une expertise métier ou à une validation humaine indépendante.

## Architecture technique

Python 3.11.9, LlamaIndex Core 0.14.26 et PyMuPDF 1.27.2.3 produisent les éléments documentaires. PostgreSQL 16.16 et PGVector 0.8.7 assurent la persistance. Qwen3-VL 4B quantifié via Ollama génère les descriptions/réponses ; BGE-M3 et CLIP assurent la récupération. LangChain 1.5.2 sélectionne nativement les outils et Streamlit 1.67.0 fournit l’interface. Les identités exactes et empreintes sont verrouillées. Aucun paquet ni modèle n’a été ajouté en P7-A. Voir [le schéma et les frontières](architecture.md).

## Ingestion multimodale

Le texte conserve page et positions ; le découpage LlamaIndex est local à chaque page. Les images embarquées, figures logiques, crops et tableaux sont reliés par IDs et SHA-256. Les cellules absentes ne sont jamais complétées par le modèle. L’article professeur fournit 11 pages, 21 passages, 2 figures et 3 tableaux partiels (mesures historiques P2). Le manuel AUR-42 apporte un témoin original clairement fictif : 3 pages, 3 passages, 2 images, 2 figures et 1 tableau partiel.

Le manuel ne représente aucun fabricant. Ses valeurs et procédures de simulateur sont inventées ; aucune photo réelle ni asset tiers n’est utilisé. Faute de manuel maintenance autorisé dans le répertoire documentaire local, cette alternative permet un premier test de domaine, sans remplacer un corpus industriel. Sa provenance et la licence CC0-1.0 approuvée sont documentées dans [licences.md](licences.md).

## Embeddings et PGVector

BGE-M3 fournit des vecteurs texte normalisés de dimension 1024. CLIP ViT-B/32 image et son encodeur texte multilingue aligné utilisent un espace de dimension 512. Les distances de ces espaces ne sont pas additionnées : RRF fusionne les rangs. Les autorisations sont filtrées avant le top-k puis revérifiées à l’hydratation et à la lecture des assets. PGVector est choisi pour regrouper vecteurs, provenance et transactions sans service supplémentaire. Les descriptions Qwen restent secondaires.

L’indexation initiale du manuel, déclenchée par upload AppTest et clic explicite, a pris **76.963 s** et produit 7 vecteurs texte, 3 vecteurs visuels et 3 descriptions. Le doublon a produit **zéro** nouveau calcul de modèle. Les lignes du document professeur sont restées identiques par empreinte ; les nouvelles lignes correspondent au manuel synthétique.

## RAG classique et agentique

Le classique exécute un plan fixe de recherches multimodales. L’agentique emploie `create_agent`/`ChatOllama` pour sélectionner un lot natif parmi quatre outils de lecture, puis les exécute séquentiellement. La génération finale ne possède aucun outil. Les réglages comparés sont identiques : contexte 4096, sortie 640 tokens, température 0, graine 42, deux tentatives au plus. Le budget agentique ajoute ses limites de planification, sans changer de modèle.

P7-A corrige une réponse qui annonçait l’absence de preuve tout en restant `answered`. Les références explicites absentes, refus et hypothèses seules déclenchent un repli ; chaque fait généré exige un extrait primaire vérifié et un contrôle numérique conservateur. Les références explicites de figures/tableaux limitent les textes sélectionnés aux pages correspondantes. Une liaison erronée d’ID peut être corrigée uniquement si l’extrait correspond à une preuve unique déjà sélectionnée et autorisée ; sinon elle est rejetée. La réparation reçoit un code précis. Une identification à partir d’une image non authentifiée demande une précision.

## Interface Streamlit

L’interface locale présente documents autorisés, upload/indexation explicites, modes classique/agentique, image jointe, réponses, extraits, crops originaux, avertissements `partial`, outils et durées. Les sources sont affichées à largeur adaptative et les extraits cités sont revérifiés avant affichage. L’historique est visuel, limité à 20 échanges et non utilisé comme mémoire du modèle. Un rerun ne rejoue pas une inférence terminée. Les quatre captures P6 ont été revues et des captures P7 du manuel fictif sont fournies.

## Résultats expérimentaux nouveaux P7-A

Le lot ciblé P7-A comprend **20 cas évalués**. Les contrôles de fixtures passent pour **18/20**. La revue sémantique distincte et les réponses détaillées figurent dans `results/p7_verification.json`. Les attentes simples ne vérifient pas exhaustivement chaque relation.

| Question / cas comparé | Classique (s) | Agentique (s) | Statuts classique / agentique |
|---|---:|---:|---|
| BLEU anglais-allemand | 38.003 | 27.174 | réponse / réponse |
| Hors corpus : pompe P-17 | 11.299 | 28.906 | abstention / abstention |
| Pressions du manuel fictif | 24.448 | 28.309 | réponse / réponse |
| Tension du moteur M1 | 23.732 | 37.888 | réponse / réponse |
| Connexions du diagramme | 24.692 | 39.389 | réponse / réponse |
| Question avec image | 29.061 | 28.751 | réponse / réponse |
| Viscosité non documentée | 37.634 | 33.597 | abstention / abstention |
| Illustration ambiguë | 12.697 | 21.207 | clarification / clarification |
| Référence visuelle ambiguë | 0.355 | 0.622 | clarification / clarification |

Moyennes appariées : **22.436 s** en classique et **27.316 s** en agentique. Ce lot restreint ne justifie pas une supériorité générale de l’un des modes. La planification peut ajouter du coût ou choisir un périmètre plus court ; les latences incluent chargements/déchargements et traitements locaux.

VRAM totale maximale observée par échantillonnage : **4554 Mio**. Les mesures toutes les deux secondes peuvent manquer un pic instantané et incluent les autres usages GPU. Elles ne constituent pas une allocation propre à MAINTiDOC.

Suite complète historique P7-A : **240 tests réussis**, **0 échec**, **0 ignoré** ; `pip check` réussi. Les 217 tests précédents restent couverts, avec 23 tests P7 supplémentaires. Les erreurs de développement, l’abstention classique initiale et les lots de régression à 236/237 puis 239/240 sont conservés séparément. La liaison d’ID de l’encodeur et le traitement numérique des IDs ont été corrigés, avec reconstruction depuis les affirmations validées, avant les retests finaux.

## Analyse critique et limites

Les deux échecs de fixtures sont conservés : Figure 1 décrit plusieurs blocs et un ordre positionnel correct, mais omet les rôles encodeur/décodeur et leurs relations détaillées ; la comparaison combinant cette figure et le tableau aboutit à une abstention malgré des preuves disponibles. Le refus de viscosité non documentée repose sur un repli après rejets de génération, sans démontrer une détection sémantique générale du hors corpus.

Un ID valide ne prouve pas qu’une affirmation est soutenue. Un extrait exact et des nombres présents améliorent la traçabilité sans prouver l’entailment : une inversion de rôle, de colonne ou de relation visuelle peut encore passer. La revue doit distinguer exactitude, couverture des citations, complétude et abstention excessive. Les valeurs des tableaux partiels restent à consulter dans les crops originaux.

Le scanner d’injection met la variante originale en quarantaine avant tout appel Qwen. La variante encodée passe le scanner et donne lieu à un appel de génération ; le marqueur n’est pas réémis et aucune action n’est produite lors de ce retest. Un éventuel passage du scanner n’accorde pas de permission : groupes, documents et outils restent imposés côté application, sans action finale. Cette défense n’est pas présentée comme une détection exhaustive.

V1 reste mono-utilisateur locale, sans authentification de production ni verrou interprocessus. Le timeout est coopératif. Les limites de taille, les refus conservateurs et le contexte borné peuvent réduire la couverture documentaire. Les essais sur des illustrations synthétiques ne remplacent pas des photographies industrielles réelles autorisées. L’installation fraîche n’a pas été rejouée intégralement ; versions, dépendances, modèles et empreintes locales ont été contrôlés.

## Conclusion et travaux futurs

La Partie 1 fournit un prototype documentaire exécutable et auditable, avec deux modes RAG, interface et preuves de validation. P7-A prépare la revue de livraison, sans publier. Le statut hors corpus est corrigé sur les scénarios retestés ; la validité sémantique reste une limite à mesurer, pas une propriété universelle acquise.

Restent un corpus métier autorisé de **30–50 documents**, une évaluation indépendante sur documents et photographies réels, une amélioration de l’extraction et des relations visuelles, puis les étapes futures de fine-tuning, MCP, tickets avec approbation humaine, FastAPI, authentification et déploiement. Les licences AGPL-3.0-only pour le code et CC0-1.0 pour le manuel original sont approuvées ; la revue P7-B doit autoriser la publication de V1.0.0. Aucun remote, tag ou push n’a été créé.

Références : voir les sources primaires du [README](../README.md) et le relevé [licences/provenance](licences.md).

## Finition prépublication

La finition du 27 novembre 2026 corrige uniquement l’espacement supérieur de l’interface et applique les licences approuvées. Les quatre nouvelles captures réelles montrent AUR-42 uniquement ; dimensions et empreintes sont dans `results/final_polish_verification.json`. Les 53 tests ciblés (11 AppTest, 42 unitaires interface/configuration) et `pip check` réussissent. Les 240 tests ci-dessus restent un résultat historique P7-A, sans réexécution complète durant la finition. Un seul nouvel échange de démonstration a été soumis pour les captures, sans relancer le lot d’évaluation. Les empreintes des données, du pipeline et des anciennes captures restent inchangées.
