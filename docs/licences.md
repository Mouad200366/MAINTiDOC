# Licences, provenance et revue avant V1.0.0

Relevé effectué le 27 novembre 2026 à partir des métadonnées installées, du registre verrouillé et des sources officielles. Il conserve les régimes propres aux composants tiers, distincts de la licence approuvée du projet. Aucun poids ni PDF tiers ne sera inclus dans le dépôt prévu.

| Élément | Licence / condition vérifiée | Source primaire |
|---|---|---|
| Qwen3-VL-4B-Instruct | Apache-2.0 ; digest Ollama conservé | [fiche Qwen](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) |
| BGE-M3 | MIT ; digest Ollama conservé | [fiche BAAI](https://huggingface.co/BAAI/bge-m3) |
| CLIP original | MIT ; le miroir Sentence Transformers image ne déclare pas de licence dans le registre local | [licence OpenAI](https://github.com/openai/CLIP/blob/main/LICENSE), [miroir utilisé](https://huggingface.co/sentence-transformers/clip-ViT-B-32) |
| CLIP texte multilingue | Apache-2.0, révision figée | [fiche Sentence Transformers](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) |
| PyMuPDF 1.27.2.3 | Double régime AGPLv3 / licence commerciale | [licences Artifex](https://pymupdf.io/licensing) |
| LlamaIndex Core / LangChain | MIT, métadonnées des distributions locales | [LlamaIndex](https://github.com/run-llama/llama_index), [LangChain](https://github.com/langchain-ai/langchain) |
| Streamlit / Sentence Transformers | Apache-2.0, métadonnées locales | [Streamlit](https://github.com/streamlit/streamlit), [Sentence Transformers](https://github.com/huggingface/sentence-transformers) |
| PyTorch / Psycopg | BSD-3-Clause / LGPL-3.0-only, métadonnées locales | [PyTorch](https://github.com/pytorch/pytorch), [Psycopg](https://www.psycopg.org/psycopg3/docs/) |

## Décision de l’auteur, approuvée avant publication

- Code source original MAINTiDOC : **GNU AGPL-3.0-only**. Texte intégral dans [LICENSE](../LICENSE), déclaration de portée dans [NOTICE.md](../NOTICE.md), métadonnée SPDX dans `pyproject.toml`.
- Manuel original synthétique AUR-42 : **CC0-1.0**. Voir [dédicace et empreinte](../LICENSES/AUR-42.md) et [texte légal](../LICENSES/CC0-1.0.txt). Le code du générateur conserve AGPL-3.0-only.
- Destination future approuvée : **Mouad200366/MAINTiDOC**, publique, branche **main**, cible **v1.0.0**, documentation française. Aucun dépôt distant, tag ou push n’est créé pendant la finition.

## Compatibilité et notices

Le choix AGPL-3.0-only suit le régime libre proposé pour PyMuPDF. La documentation GNU décrit la compatibilité des licences permissives usuelles et Apache-2.0 avec la famille GPLv3/AGPLv3 ; les licences tierces et leurs obligations ne disparaissent pas pour autant. Psycopg reste LGPL-3.0-only, PyTorch BSD-3-Clause, et les composants MIT/Apache-2.0 conservent leurs notices. Les licences et notices disponibles dans huit fichiers des distributions directes installées sont préservées sous `LICENSES/third-party/`, avec leur provenance dans [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

Références vérifiées : [compatibilité GNU](https://www.gnu.org/licenses/license-compatibility.en.html), [FAQ GNU, compatibilité AGPL](https://www.gnu.org/licenses/gpl-faq.html#AllCompatibility), [texte AGPLv3 et section 13](https://www.gnu.org/licenses/agpl-3.0.en.html), [compatibilité Apache/GPLv3](https://apache.org/licenses/GPL-compatibility.html), [régime PyMuPDF](https://pymupdf.io/licensing). La distribution source doit conserver les notices et la licence ; un déploiement réseau doit respecter les obligations de mise à disposition du code source correspondant prévues par l’AGPL. Les notices Producer/copyright existantes des PDF ne sont pas supprimées.

### Incertitudes restantes et limites de cette vérification

Le miroir CLIP image ne déclare pas sa licence dans le registre local. La licence MIT du CLIP OpenAI amont ne suffit pas à certifier tout futur paquet de poids dérivé : **les poids ne sont pas redistribués**. Les runtimes CUDA/NVIDIA et dépendances transitives ont leurs propres conditions ; leurs binaires ne sont pas inclus dans le dépôt prévu. Une future image de déploiement, distribution de wheels ou archive de poids demanderait une nouvelle revue de ces éléments. Cette vérification de la livraison source ne constitue pas une certification globale de toutes les distributions binaires possibles. Les droits des futurs documents métier devront être établis séparément.

Le seul document initial de `data/raw/` était l’article professeur *Attention Is All You Need*. Son original et ses extractions complètes restent locaux ; ses droits de redistribution n’ont pas été établis ici. Il n’est donc pas inclus dans le dépôt ni dans les captures destinées à la publication. Les rapports historiques décrivent des mesures sur ce document ; ils ne distribuent pas le PDF.

Le manuel **AUR-42** a été créé pour P7-A par `scripts/create_demo_manual.py` avec PyMuPDF/Pillow. Texte, valeurs, schéma, maquette et procédures sont originaux et **entièrement fictifs**, sans contenu constructeur ni asset tiers. Il sert seulement à l’évaluation académique. L’auteur a approuvé CC0-1.0 pour ce contenu original. La mention « proposée » dans l’exemplaire P7-A est historique et remplacée par la dédicace versionnée ; le PDF indexé et son empreinte restent intacts. Le PDF reste exclu de Git ; son générateur et la provenance permettent sa reconstruction. Les captures choisies montrent uniquement cette démonstration originale.

Les images des modèles et leurs descriptions ne prouvent aucune homologation ni sécurité de maintenance. La publication des poids, d’un corpus métier ou de nouveaux documents demanderait une vérification de droits propre à chaque source.

## Assainissement P7-B des rapports publics

L’audit complémentaire a identifié des reproductions documentaires dans les rapports P2 à P7. Avant leur retrait, les originaux complets ont été archivés avec un manifeste SHA-256 vérifié, sous `results/private/p7b_pre_sanitization/`, explicitement exclu de Git. Aucun original expérimental n’a été supprimé.

Les versions publiques remplacent les reproductions tierces par « Extrait documentaire conservé localement ; non redistribué. ». Les métriques d’expérience et résultats historiques hors contenu documentaire sont comparés aux originaux et conservés. Les légendes recopiées dans certaines réponses/citations sont également retirées, sans modifier leur ancien statut de validation. L’inventaire détaillé des champs et les empreintes originales figurent dans [le bilan public](../results/p7b_sanitization.json) ; il ne contient pas les extraits retirés.

Les fixtures publiques conservent des questions originales, des références, pages, identifiants et attentes factuelles limitées ; la regex documentaire de l’encodeur est abstraite. Les tests exigeant un PDF tiers nécessitent un document autorisé fourni séparément. Le manuel fictif AUR-42 et sa démonstration restent autonomes sous la dédicace CC0-1.0. Les notices logicielles tierces sont préservées intégralement selon leurs propres licences. L’absence de réinstallation complète sur machine vierge reste explicite.
