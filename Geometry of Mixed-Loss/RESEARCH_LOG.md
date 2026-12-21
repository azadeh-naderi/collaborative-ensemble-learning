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

**December 19, 2026:** Pilot jobs submitted (SLURM array 1797474, tasks 0 and 3).

**December 21, 2026 — Pilot results:** Both policies produced 54 probe observations each (seed 42). Mean accuracy gains in percentage points:

| Policy | CE | KD | Mixed | Scaled CE | CE minus KD | Mixed minus scaled CE | CE hurts / KD helps |
|---|---:|---:|---:|---:|---:|---:|---:|
| AccDiff | 1.303704 | 0.299259 | 1.447407 | 5.765185 | 1.004444 | -4.317778 | 9.26% |
| MWM_AccDiff | 0.029630 | 0.020741 | 1.028148 | 4.971852 | 0.008889 | -3.943704 | 12.96% |

Scaled CE gives the largest mean immediate gain under both policies. Mixed loss improves over standard CE but underperforms scaled CE, motivating investigation of CE update magnitude and optimizer effects. These are single-seed aggregate results, not evidence of a confirmed mechanism. Accuracy-conditioned analysis and replication remain pending. Source: HPC analyze_all.py console output supplied by researcher; raw JSON/CSV and SLURM exit status not yet verified.

