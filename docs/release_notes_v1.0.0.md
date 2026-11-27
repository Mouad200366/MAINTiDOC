# MAINTiDOC v1.0.0 — Première livraison de la Partie 1

MAINTiDOC est un projet académique du module **IA Générative Multimodale**, enseigné par **Pr. Mohamed Youssfi**. Cette première livraison de la Partie 1 présente un prototype documentaire local et mono-utilisateur. Elle ne clôt pas le projet académique et ne constitue pas un système industriel prêt pour la production. L’assistant ne commande aucun équipement et ne remplace pas un technicien habilité.

## Fonctionnalités livrées

- Ingestion multimodale de PDF : texte, figures et tableaux, via LlamaIndex et PyMuPDF, avec provenance, pages et empreintes.
- Embeddings texte BGE-M3 et espace visuel CLIP ViT-B/32 avec encodeur de texte multilingue compatible.
- Persistance dans PostgreSQL 16 et PGVector ; index et caches conservés localement.
- Génération et interprétation visuelle par Qwen3-VL via Ollama, avec chargements séquentiels adaptés à la RTX 3060 Laptop.
- RAG classique et RAG agentique : sélection native LangChain de quatre outils de recherche en lecture, budgets et génération finale sans outils.
- Interface Streamlit française : upload explicite, sélection du document et du mode, questions texte/image, citations, originaux et avertissements d’extraction partielle.
- Démonstration **AUR-42**, manuel entièrement fictif et original sous CC0-1.0, reproductible sans PDF du professeur.

## Validation et méthodologie

- **240 tests réussis pendant P7-A** ; résultat historique de la suite complète.
- **53 tests ciblés réussis pendant la finition** : 11 AppTest et 42 tests unitaires interface/configuration, avec `pip check` valide.
- **210 tests hors intégration réussis pendant P7-B**, sans inférence ; 30 tests d’intégration désélectionnés. `pip check` valide après alignement du package sur 1.0.0.
- **18/20 contrôles de scénarios réussis** dans le lot P7-A. Il s’agit de contrôles de fixtures, statuts, motifs et pages ; ce taux n’est pas une mesure générale de précision sémantique.
- Après les dernières corrections P7, 17 réponses ont été conservées et trois cas réexécutés ; les 20 sorties ont été revalidées hors inférence contre les validateurs finaux et les preuves locales autorisées. Cette revalidation n’est ni une régénération générale ni une nouvelle mesure de latence.
- Les moyennes historiques sur neuf questions appariées sont de 22,436 s en classique et 27,316 s en agentique, sans démontrer de supériorité générale. La VRAM totale maximale échantillonnée était de 4 554 Mio, sans garantie du pic instantané.

Les originaux expérimentaux complets sont archivés et vérifiés localement. Les rapports publics omettent explicitement les reproductions documentaires tierces ; les autres valeurs expérimentales sont inchangées. Voir `results/p7b_sanitization.json`. Certains tests exigent des PDF autorisés, les extractions et modèles fournis localement. Aucune installation complète sur machine vierge n’a été retestée.

## Limites connues

- Extraction de quatre tableaux marquée partielle ; aucun blanc inventé ni OCR général. L’interprétation complète de la Figure 1 et certaines comparaisons restent insuffisantes ou conduisent à une abstention.
- Un extrait exact, une citation valide et un contrôle numérique ne prouvent pas toutes les relations sémantiques. Vérifier les originaux ; erreurs et abstentions excessives restent possibles.
- Le détecteur heuristique d’instructions peut surbloquer et manquer des variantes encodées ou visuelles. Les permissions serveur et outils en lecture restent des frontières distinctes ; aucune action sur une machine n’est autorisée.
- Prototype localhost mono-utilisateur, sans authentification de production ni verrou interprocessus ; timeout coopératif sans garantie d’arrêt d’un calcul GPU.
- Corpus limité à deux documents lors de l’évaluation ; AUR-42 est synthétique et ne valide pas des photographies ou manuels industriels réels.
- Redistribution future des poids du miroir CLIP et des runtimes/binaires CUDA à examiner séparément. Ils sont exclus de cette livraison.

## Licences et suite académique

Code original : **GNU AGPL-3.0-only**. Contenu original AUR-42 : **CC0-1.0**. Les licences et notices tierces sont conservées. Aucun modèle, PDF tiers, archive privée, secret ou binaire non autorisé n’est attaché à cette release.

Restent notamment un corpus métier autorisé de 30–50 documents, une évaluation métier indépendante, l’amélioration de l’extraction et des relations visuelles, puis les étapes académiques futures d’adaptation/fine-tuning, MCP, tickets avec validation humaine, FastAPI, authentification et déploiement. Ces étapes ne sont pas annoncées comme réalisées par v1.0.0.
