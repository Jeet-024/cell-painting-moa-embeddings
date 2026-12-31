# Cell Painting MoA embeddings (BBBC021)

Can image embeddings group compounds by biological mechanism of action,
for compounds the model has never seen?

**Key findings.** Pretrained ResNet-18 embeddings already organise
compounds by mechanism: leave-one-compound-out macro-F1 0.584, and the
nearest neighbour of an unseen compound shares its mechanism 52.8% of
the time. Fusing the three fluorescence channels into grayscale barely
changes the pretrained result (0.586), so generic features read cell
shape and texture, not channel-specific biology. Fine-tuning only the
last block and a new head on labelled compounds raises macro-F1 to
0.748 on held-out compounds. Training is what teaches the model the
biology.

![UMAP of pretrained embeddings coloured by mechanism](umap_moa.png)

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
single run, seed 42 where applicable; kNN MoA retrieval precision@k for embedding quality.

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

- One replicate, 408 fields of view, 38 compounds. Small data; results
  are a proof of concept, not a benchmark.
- One cell line (MCF-7), one dataset (BBBC021). Generalisation to other
  cell lines or imaging setups is untested.
- Classes are imbalanced (2-4 compounds per class) and compounds are
  grouped by experimental week, so plate and batch effects may inflate
  or deflate scores. DMSO controls could support normalisation later.
- Concentrations vary within compounds and are not modelled.
- Single seed per experiment. Numbers may vary slightly on different
  hardware or library versions (baseline was 0.582 on Kaggle, 0.584 on
  Colab).
