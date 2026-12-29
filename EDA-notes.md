# BBBC021 metadata EDA (28 Dec 2026)
- Images metadata: 13,200 fields of view, 113 compounds, 55 plates.
- MoA metadata: 104 compound-concentration rows, 12 MoA classes plus DMSO control.
- Compounds per MoA class: Protein degradation 4, DNA replication 4, DNA damage 4,
  Microtubule destabilizers 4, Epithelial 3, Protein synthesis 3, Aurora kinase
  inhibitors 3, Actin disruptors 3, Microtubule stabilizers 3, Kinase inhibitors 3,
  Eg5 inhibitors 2, Cholesterol-lowering 2, DMSO 1.
- Design implication: with only 2-4 compounds per class, a single 70/15/15
  compound-disjoint split leaves some classes with no test compound. Use
  leave-one-compound-out or grouped cross-validation instead, and report
  per-class results. DMSO is a control, not a class to predict.
- Split code tests: 4/4 pass.

## Plate selection (29 Dec 2026)
- Joining image metadata to MoA labels on compound + concentration gives
  38 labelled compounds in 12 classes (DMSO aside). The other compounds
  have no MoA label, so most of the 41 GB is unusable for this question.
- Each labelled compound sits on 3 replicate plates from the same week.
  One replicate per compound group covers everything: 17 plates, 408
  labelled fields of view (20-56 per class). Two replicates would double
  that to 816 fields of view and 34 plate archives, roughly 27 GB of
  downloads, so start with one replicate for the baseline and add the
  second only if the baseline needs more data.
- Taxol at 0.3 uM appears on every plate (1,332 fields of view) alongside
  DMSO: both are plate controls. Counting them as a class would swamp
  Microtubule stabilizers, so the manifest excludes them. Taxol at 1 and
  3 uM is a labelled treatment and stays in.
- Batch warning: compounds are grouped by week, and some classes appear
  in only one week (Kinase inhibitors in Week7, Cholesterol-lowering in
  Week9). A model could partly learn week/plate instead of mechanism.
  Report this in Limitations, and consider per-plate DMSO normalisation
  before claiming the embeddings learned biology.
