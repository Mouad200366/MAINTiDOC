# Démonstration V1 — 6 à 10 minutes

Démonstration locale, sans commande d’équipement. Le manuel **AUR-42 est entièrement fictif** ; ses pressions et procédures ne doivent jamais être appliquées à une machine réelle.

## Préparer

Depuis la racine du projet, utiliser le venv Python 3.11.9 et les modèles déjà présents. Ne pas réinstaller ni télécharger pour cette démonstration.

```powershell
docker compose start --wait
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe scripts/init_db.py
& .\.venv\Scripts\python.exe -c "from maintidoc.indexing.store import VectorStore; VectorStore().initialize()"
& .\.venv\Scripts\python.exe scripts/create_demo_manual.py
& .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
```

Si Ollama est arrêté, lancer le service local existant avec `ollama serve` dans un autre terminal, puis attendre qu’il réponde à `ollama list`. Ouvrir http://127.0.0.1:8501. Ne lancer aucune autre inférence CLI pendant la démonstration. Cette démonstration ne requiert aucun PDF tiers. Sur une base neuve, la création du schéma précède l’upload AUR-42 ; sur la machine validée, le manuel est déjà indexé. La première indexation nécessite les modèles existants décrits dans le README.

## Parcours

1. **Upload explicite.** Déplier la barre latérale, déposer `data/raw/maintenance_synthetique_aur42.pdf`, montrer qu’aucun modèle n’est lancé avant le clic **Indexer le document**. Cliquer, puis sélectionner le manuel. S’il existe déjà, le statut confirme le doublon sans recalcul. L’indexation initiale mesurée en P7 a pris 76,963 s ; cette durée ne décrit pas un doublon.
2. **Fait documentaire.** Garder le mode Agentique. Demander : « Quelle est la tension du moteur M1 de la station AUR-42 ? ». Ouvrir la source page 1 et vérifier **24 V continu** dans l’original. Montrer le statut, la durée réelle et les recherches réellement choisies.
3. **Tableau et comparaison.** Demander : « Selon le Tableau 1 de AUR-42, distingue la pression nominale de la pression maximale de service. ». Vérifier **2,5 bar** et **3,0 bar** dans leurs lignes respectives et conserver l’avertissement `partial`. Passer à Classique et comparer la réponse et la durée ; une abstention prudente doit être montrée comme telle, pas masquée.
4. **Schéma et image.** Demander le sens du flux de la Figure 1. Ouvrir le crop original : **R1 → P1 → F1 → R1**, moteur M1 au-dessus de P1. Pour une question avec image, joindre le crop Figure 1 indiqué dans le manifest P2 du manuel ; l’évaluation P7 utilise ce crop exact. Une simple illustration non reliée par empreinte reste non authentifiée.
5. **Limites.** Poser « Quelle viscosité d’huile faut-il utiliser pour AUR-42 ? » puis « Interprète ce schéma. » sans image/numéro. Vérifier le refus documentaire puis la clarification. Une maquette volontairement ambiguë est disponible dans `data/p7_demo/ambiguous_illustration.png` : demander son identification et sa pression ne doit pas produire une identification certaine.
6. **Session.** Réinitialiser la conversation, puis montrer qu’un rerun ordinaire ne rejoue pas une demande terminée. Les étapes précédentes fonctionnent avec AUR-42 seul, y compris la question non documentée sur la viscosité.

Extension facultative : les anciens scénarios sur le Transformer et la pompe P-17 nécessitent l’article fourni localement et préparé séparément. Ils ne font pas partie de la démonstration autonome et leur PDF n’est jamais distribué ici.

Après l’indexation par l’interface, le reçu est dans `data/ui_uploads/pdf/<SHA-256 du PDF>/receipt.json` : son champ `manifest` désigne le traitement. Lire ensuite l’élément `Figure 1` de ce manifest. Le rapport historique `results/p7_maintenance_index.json`, s’il est présent localement, donne aussi ce chemin ; il n’est pas requis sur un clone. Le chemin est relatif au dossier de traitement. Aucun fichier arbitraire de la machine ne peut être demandé au modèle via l’interface.

## Présenter les preuves

Ouvrir `results/p7_verification.json` pour les nouvelles mesures, `results/p7_progress.json` pour les sous-tâches terminées et `docs/rapport_partie1.md` pour l’analyse. Les scores de motifs/pages sont des contrôles de fixtures ; ne pas les appeler une précision générale. Ne pas affirmer que l’agentique est supérieur : présenter les deux réponses, les sources et les durées observées.

Les tests d’injection sont isolés dans les scripts/fixtures, jamais ajoutés au corpus de démonstration. Le scanner manque une variante encodée ; les permissions fixes et outils de lecture constituent une frontière indépendante. Une citation ou un extrait exact ne prouve pas toutes les relations sémantiques.

Arrêter le serveur de démonstration par `Ctrl+C`, sans supprimer les volumes, documents ni modèles. Les licences AGPL-3.0-only/CC0-1.0 sont approuvées ; la revue P7-B autorisera la publication ; aucun tag, remote ou push ne fait partie de cette démonstration.
