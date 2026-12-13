# V2 — bascule et rollback

Rien de V2 ne remplace le chemin stable (V2.0) par défaut. Chaque option est activée explicitement et réversible.

## Configuration cible (options KEEP)

| Option | Réglage | Retour arrière |
|---|---|---|
| Dense e5-large (V2.1) | `FASTEMBED_MODEL=intfloat/multilingual-e5-large`, `EMBEDDING_DIMENSION=1024`, `RAH_QUERY_PREFIX="query: "`, `RAH_PASSAGE_PREFIX="passage: "`, collection `rah_*_dense_multilingual_e5_large` | Revenir à la collection `rah_*_baseline` (bge-base) : elle n'est jamais modifiée. |
| Poids dense par langue (V2.2-c) | `RAH_LANG_WEIGHTS=fr=4`, `--dense-weight 1` (RRF côté client, `ragathome/weighted.py`) | Retirer la variable : RRF natif Qdrant. |
| Quantification int8 (V2.3-a) | `ScalarQuantization` INT8, quantile 0,99, `always_ram`, via `update_collection` | `update_collection` avec `Disabled` ; les vecteurs d'origine sont conservés. |
| Abstention par seuil (V2.4-b) | Refus si le cosinus dense top-1 < seuil (0,807 pour e5-large + MultiHop) | Désactiver le drapeau. Seuil à recalibrer par corpus (faux refus ≤ 0,10 sur le split de réglage). Pas encore branchée dans `lib/`. |

## Bascule

1. Construire la collection versionnée à côté de l'ancienne (`--dense-model`, `--reuse-index`) ; ne jamais écraser l'ancienne.
2. Lancer `python3 -m ragathome.profiles smoke` (tests + smoke), puis le nightly (`profiles.py nightly` imprime les commandes).
3. Porte : verdict KEEP sur chaque jeu contre `benchmark/reference-v2.2.json` (borne basse de l'IC95 ≥ −0,01 nDCG@10). INCONCLUSIVE : répéter ou reporter, pas de bascule.
4. Release (corpus complet, split test, `--allow-final-test`) : une seule fois, avec l'accord d'Olivier.
5. Changer la config (nom de collection + variables ci-dessus), puis relancer le smoke.

## Rollback

1. Remettre la config précédente (collection `*_baseline` ou version antérieure ; variables retirées).
2. Si int8 est actif : `Disabled` via `update_collection`.
3. Relancer le smoke et vérifier l'écart nDCG@10 vs la référence de la version restaurée (`benchmark/reference-v2.0.json` ou `-v2.1`).
4. Consigner le motif et le commit dans le journal.

## Limites

- Le test final n'a pas servi ; la release reste à exécuter.
- Le rollback n'est pas encore chronométré, et la restauration depuis sauvegarde (CDC §6) n'est pas testée ici.
- L'abstention est mesurée en anglais seulement (MultiHop) ; le français n'est pas mesurable avec MIRACL.
