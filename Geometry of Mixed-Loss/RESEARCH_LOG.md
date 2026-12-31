# Research Experiment Log — CE–KL

**Start date:** December 16, 2026

## Experiment 1B — All-Learner Counterfactual CE vs. KD

**Date:** December 16, 2026  
**Status:** Six runs finished; detailed analysis pending.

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

**December 23, 2026 — Full results:** Remaining SLURM array 1801488 tasks 1,2,4,5 completed with exit code 0. All six runs produced 54 probes each (324 total). Accuracy gains in percentage points, from researcher-supplied analysis output:

| Policy | Seed | CE | KD | Mixed | Scaled CE | CE minus KD | Mixed minus scaled | CE hurts / KD helps | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AccDiff | 42 | 1.303704 | 0.299259 | 1.447407 | 5.765185 | 1.004444 | -4.317778 | 0.092593 | 54 |
| AccDiff | 43 | -0.596296 | 0.071111 | 0.954074 | 4.904444 | -0.667407 | -3.950370 | 0.203704 | 54 |
| AccDiff | 44 | -0.004444 | 0.436296 | 1.153333 | 4.845185 | -0.440741 | -3.691852 | 0.185185 | 54 |
| MWM_AccDiff | 42 | 0.029630 | 0.020741 | 1.028148 | 4.971852 | 0.008889 | -3.943704 | 0.129630 | 54 |
| MWM_AccDiff | 43 | -0.805926 | -0.359259 | 0.561481 | 4.834815 | -0.446667 | -4.273333 | 0.148148 | 54 |
| MWM_AccDiff | 44 | 0.114074 | 0.131852 | 1.082963 | 4.988148 | -0.017778 | -3.905185 | 0.166667 | 54 |

Mean gains (CE, KD, mixed, scaled CE): AccDiff (+0.234, +0.269, +1.185, +5.172); MWM_AccDiff (-0.221, -0.069, +0.891, +4.932). Scaled CE has the highest mean gain in every run. The pilot policy contrast is less consistent across seeds. Retaining KL is not necessary for the observed aggregate improvement; update magnitude and optimizer effects warrant investigation. These aggregate results do not establish the mechanism, late-stage effects, or long-term benefit. Next: inspect raw probes by accuracy, rank, LR, round and selection, and compare with existing LR controls before designing new experiments. Raw HPC JSON/CSV not yet archived in GitHub.

## Experiment 1C — CE Scaling vs. Learning Rate and Momentum

**Date:** December 23, 2026
**Status:** Six runs completed and aggregate results analyzed.

### Experiment

Repeat the 1B protocol with standard CE, scaled CE, low-LR CE, each with inherited momentum or reset momentum, plus KD, zero CE, no update, and an SGD equivalence control (scaled CE with momentum buffer and weight decay also scaled by 0.1). Compare immediate accuracy/loss gains and gradient norms, actual step norms and epoch displacement. This separates loss scaling from LR and inherited optimizer effects. Same policies, seeds and probe rounds as 1B. New runs regenerate checkpoints; exact cross-experiment trajectory equivalence is not established.

### Results

Pending.

**December 24, 2026 — Experiment 1C pilot results:** SLURM array 1811341, tasks 0 and 3; seed 42, 54 probes per policy. Mean accuracy gains (percentage points):

| Policy | CE | Scaled CE | Low LR | Scaled reset | Low LR reset | CE reset | SGD equivalent | Zero CE | KD | None |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AccDiff | 1.303704 | 5.765185 | 5.809630 | 5.854074 | 5.831852 | 0.904444 | 5.803704 | -12.181481 | 0.299259 | 0 |
| MWM_AccDiff | 0.029630 | 4.971852 | 5.086667 | 5.104444 | 5.108148 | -0.125926 | 5.095556 | -14.413333 | 0.020741 | 0 |

Scaled CE and low-LR CE yield similar gains, including after momentum reset. SGD equivalence mean gain differences are -0.005926 and +0.008889 pp. Zero CE substantially degrades accuracy. Pilot supports sensitivity to CE update strength rather than inherited momentum as the primary explanation, but does not establish a mechanism or KD specificity. Replication and accuracy-conditioned/norm analysis pending. Source: researcher-supplied console summary; raw files and SLURM exit status not independently verified.

**December 25, 2026 — Pilot optimization measurements (seed 42):** Mean values across 54 probes per policy. Step norm is actual parameter movement per minibatch; displacement is net parameter movement over one epoch. Loss change is diagnostic CE after minus before.

| Policy | Branch | Gradient norm | Step norm | Displacement | Loss change |
|---|---|---:|---:|---:|---:|
| AccDiff | CE | 1.247716 | 0.249362 | 17.340143 | -0.036561 |
| AccDiff | Scaled CE | 0.118624 | 0.027772 | 4.646346 | -0.180566 |
| AccDiff | Low LR | 1.156773 | 0.024327 | 3.138842 | -0.182564 |
| AccDiff | Scaled reset | 0.117651 | 0.025084 | 4.414770 | -0.182513 |
| AccDiff | Low LR reset | 1.156451 | 0.024231 | 3.135880 | -0.182633 |
| AccDiff | CE reset | 1.246802 | 0.248328 | 17.283657 | -0.023837 |
| AccDiff | SGD equivalent | 0.115674 | 0.024327 | 3.138883 | -0.182581 |
| AccDiff | Zero CE | 0 | 0.007479 | 3.860666 | +0.470452 |
| AccDiff | KD | 0.650706 | 0.122009 | 8.638120 | -0.009713 |
| AccDiff | None | 0 | 0 | 0 | 0 |
| MWM_AccDiff | CE | 1.246540 | 0.247894 | 17.192093 | +0.001398 |
| MWM_AccDiff | Scaled CE | 0.119920 | 0.028326 | 4.873895 | -0.156328 |
| MWM_AccDiff | Low LR | 1.165098 | 0.024074 | 2.965160 | -0.159605 |
| MWM_AccDiff | Scaled reset | 0.118339 | 0.024847 | 4.498673 | -0.159937 |
| MWM_AccDiff | Low LR reset | 1.164621 | 0.023939 | 2.959076 | -0.159839 |
| MWM_AccDiff | CE reset | 1.247347 | 0.247015 | 17.156885 | +0.006690 |
| MWM_AccDiff | SGD equivalent | 0.116512 | 0.024075 | 2.965446 | -0.159689 |
| MWM_AccDiff | Zero CE | 0 | 0.008562 | 4.361164 | +0.578486 |
| MWM_AccDiff | KD | 0.627634 | 0.149158 | 10.437264 | +0.003048 |
| MWM_AccDiff | None | 0 | 0 | 0 | 0 |

Initial inherited momentum norms: 2.709695 (AccDiff), 3.578409 (MWM_AccDiff); reset branches have zero initial momentum and equivalence branches scale these norms by 0.1.

Interpretation: low-LR CE retains a large raw gradient but reduces actual step size by roughly tenfold, improving both accuracy and diagnostic loss similarly to scaled CE. This supports update-strength sensitivity rather than raw gradient magnitude alone. Zero CE degrades performance despite smaller steps, so smaller movement is not universally beneficial. The mechanism and specificity to KD remain unresolved.

Remaining four runs submitted December 25 (SLURM array 1821957, tasks 1, 2, 4, 5; seeds 43 and 44 for both policies), reported running. Full replication pending. Source: researcher-supplied seed.csv and queue output; raw per-probe files not yet archived.

**December 27, 2026:** All six Experiment 1C result folders are available. Complete results analysis is pending.

**December 28, 2026 — Full Experiment 1C analysis:** Retrieved seed.csv and accuracy.csv from main, results/optimizer_counterfactual/analysis. Six runs, 54 probes each (324 total). Mean accuracy gains (pp):

| Branch | AccDiff | MWM_AccDiff |
|---|---:|---:|
| CE | 0.234 | -0.221 |
| Scaled CE | 5.172 | 4.932 |
| Low LR | 5.270 | 5.030 |
| Scaled reset | 5.276 | 5.064 |
| Low LR reset | 5.274 | 5.055 |
| CE reset | 0.044 | -0.369 |
| SGD equivalent | 5.261 | 5.041 |
| Zero CE | -12.393 | -13.436 |
| KD | 0.269 | -0.069 |
| None | 0 | 0 |

Pooled optimization measurements: CE vs low LR raw gradient norm 1.245 vs 1.164, mean step norm 0.245431 vs 0.023906, epoch displacement 17.082 vs 3.017, diagnostic loss change -0.00185 vs -0.16862. Scaled CE step norm 0.027795 and loss change -0.16628. Low LR outperforms CE in all six runs; mean gain 5.150 vs 0.007 pp. Momentum reset does not remove the benefit. SGD equivalence mean gain 5.151 pp. Zero CE mean gain -12.914 pp.

Accuracy-conditioned pooled means (weighted by probe count):

| Pre-accuracy (%) | n | CE | Scaled CE | Low LR | KD |
|---|---:|---:|---:|---:|---:|
| (60,65] | 1 | 9.000 | 14.120 | 15.000 | 5.920 |
| (65,70] | 44 | 0.957 | 6.990 | 7.145 | 0.681 |
| (70,75] | 140 | 0.187 | 5.884 | 5.969 | 0.034 |
| (75,80] | 97 | -0.545 | 4.708 | 4.816 | -0.085 |
| (80,85] | 40 | -0.545 | 0.831 | 0.886 | 0.000 |
| (85,90] | 2 | -0.260 | 0.660 | 0.480 | 0.000 |

Interpretation: smaller CE updates improve immediate diagnostic accuracy and loss, including at 75–85% pre-accuracy. Low LR preserves most raw gradient magnitude while reducing actual step size about tenfold. This supports update-strength sensitivity, not a demonstrated geometric mechanism. Accuracy and scheduler stage are confounded; extreme bins are sparse. Seed-level replication is descriptive, not 324 independent replicates. Next: LR response curve with matched CE-trained controls to test KD specificity; later test sustained interventions and final accuracy. No new GPU experiment initiated.

## Experiment 1D — Learning-rate sensitivity across training histories

**Date:** December 28, 2026
**Status:** Implemented; runtime validation pending.

### Experiment

Compare conventional CE-only training with CEL-Net AccDiff and MWM_AccDiff on CIFAR-10/ResNet-18, seeds 42–44. At checkpoints, clone models and apply one true-label CE epoch at absolute LRs 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, resetting inherited momentum in every probe while retaining SGD momentum coefficient and weight decay. Use matched augmented batches within each checkpoint and the same diagnostic split as 1C. CEL-Net probes all nine learners at the original six rounds; CE-only probes one independent model per seed before epochs 5,10,15,20,30,40,50,75,100,120,150,180,220. Compare gain, loss and displacement within overlapping accuracy, prior update-count and historical LR strata. Unequal checkpoint sampling and training trajectories limit causal claims; fixed-teacher KD and matched-history intervention are deferred. No runtime tests yet.

### Results

Pending.

**December 31, 2026 — Experiment 1D results:** Nine original jobs completed; seed summaries contain 54 checkpoints per CEL-Net run and 13 per CE-only run. Mean immediate accuracy gain (pp), equally weighted seeds:

| Probe LR | AccDiff | CE-only | MWM_AccDiff |
|---:|---:|---:|---:|
| .001 | 3.6314 | 3.9190 | 3.5570 |
| .0025 | 4.3869 | 4.4708 | 4.2580 |
| .005 | 4.8896 | 4.7744 | 4.7168 |
| .01 | 5.3030 | 4.9559 | 4.9973 |
| .02 | 5.1857 | 4.5754 | 4.8864 |
| .05 | 2.8990 | 2.8133 | 2.6523 |
| .1 | -0.8847 | -0.8174 | -1.3719 |
| .2 | -6.1390 | -8.0256 | -6.5956 |

All histories peak at .01 among tested rates; CE-only also degrades at high LR. At .01 diagnostic loss changes are -.1738, -.1504, -.1633; at .2 they are +.2000, +.2180, +.2224 respectively. Displacement increases with LR. Aggregate sensitivity is not unique to KD. Exploratory matched strata (80–85% accuracy, 100–119 prior updates, historical LR .1) show seed-mean gain at probe LR .1 of -.533 CE-only vs -4.382 MWM, but only three and seven checkpoints respectively. Unequal sampling and observational matching preclude causal conclusions. Next: fork identical checkpoints into controlled supervision histories.
