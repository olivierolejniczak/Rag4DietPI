# rag@home V2 — V2.0 (référence mesurable)

Code isolé du runtime actuel : rien dans `lib/` ni dans les scripts n'est modifié.
Python standard uniquement.

```bash
cd v2
python3 -m unittest discover -s tests -v
python3 -m ragathome.harness --out /tmp/smoke.json
```

Présent : manifeste, temps par étape, métriques, décision KEEP/REVERT/INCONCLUSIVE,
jeux synthétiques, contrôle suppression/modification, harnais.

Pas encore fait : adaptateur de la baseline dense+SPLADE (Qdrant), chargement de
MIRACL et MultiHop-RAG, temps par étape dans le pipeline existant, OCR, formats
binaires, évaluation des réponses et des citations.

`MemoryBM25` sert à tester le harnais : ses scores ne mesurent pas Qdrant.
