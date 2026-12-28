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
