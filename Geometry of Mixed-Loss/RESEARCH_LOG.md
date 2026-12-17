# Research Experiment Log — CE–KL

**Start date:** December 16, 2026

## Experiment 1B — All-Learner Counterfactual CE vs. KD

**Date:** December 16, 2026  
**Status:** Implemented; awaiting HPC execution.

### Experiment

Investigate whether ground-truth CE updates reduce accuracy only for Oracle-selected learners or more generally for KD-trained learners. At selected rounds, copy all nine learners under AccDiff and MWM_AccDiff and train each copy for one epoch using identical starting states and minibatches but different objectives:

- CE on true labels.
- Original KD (0.9 KL + 0.1 peer CE).
- Mixed loss (0.9 KL + 0.1 true-label CE).
- Scaled CE (0.1 true-label CE).
- No update (baseline).

Compare immediate accuracy changes to determine whether CE underperforms KD, whether the effect differs between pairing policies at comparable accuracy, and whether retaining KL helps beyond reducing the CE coefficient.

CIFAR-10, ResNet-18, seeds 42–44, 220 rounds; probes before rounds 40, 60, 80, 100, 150 and 220. Evaluation uses a separate diagnostic validation subset.

Technical details and execution instructions: [EXPERIMENT_1B.md](EXPERIMENT_1B.md).

### Results

Pending. Add observed results and a brief interpretation after the HPC jobs finish.

**December 17, 2026 update:** Experiment 1B jobs have not yet been submitted. Waiting for existing HPC jobs to finish. No new results available.
