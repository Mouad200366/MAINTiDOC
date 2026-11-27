# Notices des composants tiers

Les composants ci-dessous sont des dépendances installées séparément. Leur code et leurs binaires ne sont pas vendus ou incorporés dans le dépôt source prévu. Leurs licences restent applicables ; AGPL-3.0-only ne les remplace pas. Les textes et notices disponibles dans les distributions locales ont été conservés sans modification.

| Composant / version | Texte ou notice conservé |
|---|---|
| PyMuPDF 1.27.2.3 | [LICENSES/third-party/PyMuPDF/COPYING](LICENSES/third-party/PyMuPDF/COPYING) |
| llama-index-core 0.14.26 | [LICENSES/third-party/llama-index-core/LICENSE](LICENSES/third-party/llama-index-core/LICENSE) |
| langchain 1.5.2 | [LICENSES/third-party/langchain/LICENSE](LICENSES/third-party/langchain/LICENSE) |
| psycopg 3.3.9 | [LICENSES/third-party/psycopg/LICENSE.txt](LICENSES/third-party/psycopg/LICENSE.txt) |
| torch 2.9.1+cu128 | [LICENSES/third-party/torch/LICENSE](LICENSES/third-party/torch/LICENSE) |
| torch 2.9.1+cu128 | [LICENSES/third-party/torch/NOTICE](LICENSES/third-party/torch/NOTICE) |
| sentence-transformers 6.3.0 | [LICENSES/third-party/sentence-transformers/LICENSE](LICENSES/third-party/sentence-transformers/LICENSE) |
| sentence-transformers 6.3.0 | [LICENSES/third-party/sentence-transformers/NOTICE.txt](LICENSES/third-party/sentence-transformers/NOTICE.txt) |

Streamlit, Sentence Transformers et leurs composants Apache-2.0 conservent leurs notices amont. Les modèles Qwen, BGE-M3 et CLIP ne sont pas redistribués ; leurs conditions et références sont recensées dans [docs/licences.md](docs/licences.md). Le miroir CLIP image ne déclare pas sa licence dans le registre local : la licence MIT amont OpenAI ne vaut pas validation automatique de tout futur paquet de poids.

Les textes PyTorch préservent notamment les mentions de ses composants tiers ; les runtimes NVIDIA/CUDA conservent leurs conditions spécifiques. Aucune conclusion générale sur une future distribution binaire, image de déploiement ou archive de poids n’est revendiquée ici.

Les notices conservées proviennent des distributions effectivement installées ; leurs SHA-256 sont consignés dans le rapport de finition. Les mises à jour de dépendances nécessiteront un nouveau relevé.

`.gitattributes` conserve les octets et fins de ligne des textes juridiques. Seule la notice Torch est exemptée du contrôle des espaces finaux : ces espaces proviennent de la distribution amont, vérifiée à l’identique ; ils ne sont pas réécrits. Ses chemins de compilation publics ne sont pas des chemins personnels de la machine MAINTiDOC.
