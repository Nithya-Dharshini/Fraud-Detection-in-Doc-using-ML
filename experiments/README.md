# Early experiments

Baseline scripts kept to show how the approach evolved. **Do not quote their scores.**

- The `cnn_*` scripts label pairs by class (genuine or forged), not by writer, so two forgeries count as a "same" pair. They expect `dataset/{train,test}/{original,forged}/`.
- The `cedar_*` scripts pair signatures without matching writers. They also label genuine pairs as 1 while the sigmoid output behaves like a distance, so the reported accuracy is unreliable. They expect `signatures/full_org` and `signatures/full_forg`.

The final benchmark is in `src/signature_benchmark.py`.
