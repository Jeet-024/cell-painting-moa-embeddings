# Cell Painting MoA embeddings (BBBC021)

Can image embeddings group compounds by biological mechanism of action,
for compounds the model has never seen?

MCF-7 cells treated with 113 small molecules, imaged in 3 fluorescence
channels (DNA, F-actin, beta-tubulin) - BBBC021, Broad Bioimage Benchmark
Collection: https://bbbc.broadinstitute.org/BBBC021

Only 38 of those compounds carry a mechanism label, so this project uses
those 38 compounds across 12 MoA classes. One replicate plate per compound
group gives 408 labelled fields of view from 17 of the 55 plates. DMSO and
taxol 0.3 uM are plate controls, not classes to predict.

## Evaluation design (read this first)

Evaluation is **compound-disjoint**: all images of a compound (every well,
concentration and field of view) are held out together. Image-level splits
leak compound appearance and inflate scores. BBBC021 has only 2-4 compounds
per MoA class, so we use leave-one-compound-out cross-validation rather than
a single train/val/test split. See `src/splits.py`, `tests/test_splits.py`
and `EDA-notes.md`.

Metrics: macro-F1 and balanced accuracy (classes are imbalanced),
mean ± sd over seeds; kNN MoA retrieval precision@k for embedding quality.

## Results

| Model | Split | Macro-F1 | Balanced acc. | Notes |
|---|---|---|---|---|
| Pretrained ResNet-18 embeddings + logistic regression | leave-one-compound-out | 0.584 | 0.575 | baseline, no training, one replicate (408 fields of view) |
| Pretrained embeddings + kNN retrieval | leave-one-compound-out | P@1 0.528, P@5 0.435, P@10 0.375 | - | cosine similarity, one replicate |
| Fine-tuned backbone (layer4 + head) | leave-one-compound-out | 0.748 | 0.740 | 8 epochs, AdamW 1e-4, one replicate |
| Ablation: grayscale-fused input | leave-one-compound-out | 0.586 | 0.571 | channels fused; pretrained features barely use channel identity |

## Reproduce

```bash
make data       # download metadata (a few MB) and build data/manifest.csv
make test       # split-leakage tests
python3 src/embed.py     # pretrained embeddings (needs plate images)
python3 src/baseline.py  # leave-one-compound-out baseline
python3 src/retrieval.py # kNN MoA retrieval precision@k
python3 src/finetune.py  # fine-tune layer4+head, LOCO (needs GPU + images)
python3 src/ablation_grayscale.py  # grayscale ablation (needs GPU + images)
```

## Limitations

_TBD - write these honestly as results land: class imbalance, plate/batch
effects, single cell line, concentration effects._
