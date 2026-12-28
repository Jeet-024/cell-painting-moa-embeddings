# Cell Painting MoA embeddings (BBBC021)

Can image embeddings group compounds by biological mechanism of action,
for compounds the model has never seen?

MCF-7 cells treated with 113 small molecules, imaged in 3 fluorescence
channels (DNA, F-actin, beta-tubulin) - BBBC021, Broad Bioimage Benchmark
Collection: https://bbbc.broadinstitute.org/BBBC021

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
| Pretrained ResNet-18 embeddings + logistic regression | leave-one-compound-out | _TBD_ | _TBD_ | baseline, no training |
| Pretrained embeddings + kNN retrieval | leave-one-compound-out | _TBD_ (P@k) | - | |
| Fine-tuned backbone | leave-one-compound-out | _TBD_ | _TBD_ | staged unfreezing |
| Ablation: grayscale-fused input | leave-one-compound-out | _TBD_ | _TBD_ | do channels matter? |

## Reproduce

```bash
make data       # download metadata + chosen plate subset (not all 55 archives)
make baseline   # pretrained embeddings + logistic regression
make test       # split-leakage tests
```

## Limitations

_TBD - write these honestly as results land: class imbalance, plate/batch
effects, single cell line, concentration effects._
