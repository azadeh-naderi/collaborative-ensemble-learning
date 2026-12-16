# Research Experiment Log — CE–KL Objective Interference

**Start date:** December 16, 2026  
**Project:** Geometry of Mixed-Loss  
**Researcher:** Azadeh Naderi

## Research objective

Investigate when and why ground-truth cross-entropy (CE) updates temporarily degrade classification accuracy in learners trained through knowledge distillation (KD), distinguish objective-dependent effects from supervision allocation and optimization effects, and identify conditions and interventions that mitigate degradation.

## Logging protocol

Each experiment receives a stable ID. Record the motivation, hypotheses, configuration, code revision, execution dates, job IDs, results (including negative findings), limitations, interpretation, and next decision. Preserve original hypotheses and append dated observations rather than rewriting history. Distinguish planned, running, completed, and failed runs. Report accuracy changes in percentage points and treat independent seeds, not individual updates, as independent replicates.

## Experiment index

| ID | Date initiated | Experiment | Status |
|---|---|---|---|
| 1B | 2026-12-16 | All-Learner Counterfactual Objective Intervention | Implemented; awaiting HPC availability and validation |

## Background — observations predating this log

These are prior findings, not new experiments initiated on the log start date.

CEL-Net uses nine ResNet-18 learners and one non-training label oracle on CIFAR-10. Each round has one true-label CE update and four peer KD updates. AccDiff assigns the oracle to the weakest learner; MWM_AccDiff can assign it to other lower-half ranks because scalar accuracy-difference matching has multiple optima. Earlier experiments found negative cumulative oracle gains under MWM policies and positive gains under greedy policies. Removing peer KL or forcing greedy oracle allocation eliminated the observed negative cumulative gain in earlier ablations.

The existing oracle-selected counterfactual experiment (Experiment 1A, retrospective identifier) compared real CE with a copied learner receiving KD from its best peer. The repository's analysis_output.txt reports 660 comparisons per policy across seeds 42–44:

| Policy | Mean CE gain (pp) | Mean KD gain (pp) | CE minus KD (pp) | CE worse share |
|---|---:|---:|---:|---:|
| MWM_AccDiff | -0.87 | +0.35 | -1.22 | 68% |
| MWM_ClassDist | -0.15 | +0.94 | -1.08 | 67% |

The relative CE disadvantage appeared at advanced learning stages; subsequent real updates often recovered accuracy. These observations do not establish permanent harm or its mechanism. Experiment 1A probes only oracle-selected learners, does not match augmented batches exactly, and evaluates on the pairing validation set.

Source: [existing analysis](results/celnet_counterfactual/analysis_output.txt).

---

## Experiment 1B — All-Learner Counterfactual Objective Intervention

### 2026-12-16 — Design and implementation

**Status:** Code committed; draft PR #1; runtime tests and HPC jobs pending. The researcher will run the experiment after current HPC jobs finish. No new results are available.

### Motivation and research questions

1. Does negative CE gain occur among non-oracle-selected learners?
2. Do AccDiff and MWM_AccDiff learners respond differently at comparable pre-update accuracy?
3. Does CE underperform KD from the same checkpoint, rather than merely being assigned to different learners?
4. Does retaining KL while introducing true labels improve immediate performance beyond reducing the CE coefficient alone?
5. Are effects associated with previous CE/KD exposure, rank, teacher quality or learning rate?

### Hypotheses (prospective, not findings)

- H1: At advanced learning stages, CE may yield negative immediate gain and lower gain than KD.
- H2: If allocation alone explains the policy difference, accuracy-conditioned CE responsiveness should be similar across policies; differences may instead indicate policy-dependent training histories, without proving their causal mechanism.
- H3: Mixed supervision may outperform scaled CE, consistent with a beneficial contribution from the peer KL term.
- H4: Longer uninterrupted KD exposure may be associated with greater CE disadvantage.

### Protocol

At the beginning of selected rounds, before real updates, probe all nine learners. Clone each learner and its optimizer, including momentum and BatchNorm state. Use identical cached augmented minibatches and the current learning rate for each training branch. Select the most accurate other learner by round-start pairing accuracy as the fixed peer teacher. Discard experimental copies; continue normal CEL-Net training. Dedicated loaders and RNG preservation are intended to isolate probes from the real trajectory.

| Branch | Objective |
|---|---|
| CE | CE on true labels |
| KD | 0.9 T² KL(teacher || student) + 0.1 CE on teacher argmax |
| Mixed | 0.9 T² KL(teacher || student) + 0.1 CE on true labels |
| Scaled CE | 0.1 CE on true labels |
| None | No update |

### Configuration

| Parameter | Value |
|---|---|
| Dataset / architecture | CIFAR-10 / ResNet-18 |
| Policies | AccDiff, MWM_AccDiff |
| Seeds | 42, 43, 44 |
| Rounds | 220 |
| Probe rounds (before updates) | 40, 60, 80, 100, 150, 220 |
| Learners | 9 plus oracle |
| Branch duration | 1 epoch |
| Batch size | 64 |
| SGD initial LR / momentum / weight decay | 0.1 / 0.9 / 0.0001 |
| Scheduler | Original CEL-Net per-learner scheduler |
| Temperature / alpha | 4 / 0.9 |
| Label noise | 0 |
| Data split | 45,000 training; 2,500 pairing validation; 2,500 diagnostic validation; 10,000 final test |
| Planned workload | 6 runs, 324 probes, 1,296 extra training epochs |

### Measurements and analysis

Primary: immediate diagnostic accuracy gain (post minus pre), CE minus KD gain, and fraction of probes with CE harm and KD improvement. Secondary: diagnostic loss change, mixed minus scaled CE gain, oracle-selected vs non-selected comparisons, accuracy-conditioned comparisons, rank, learning rate, teacher gap, and CE/KD history. Summarize by seed and policy; inspect overlap and sample counts in accuracy bins. Do not infer causal training-history effects from associations alone.

### Reproducibility and execution

- Branch: experiment-1b-all-learner
- Draft PR: https://github.com/azadeh-naderi/collaborative-ensemble-learning/pull/1
- Implementation revision before this log: 663e18e17a370341fb4d50b248d467964be67eb4
- Runner: experiments/celnet_all_learner_counterfactual.py
- Probe: experiments/probe_all.py
- Unit test: experiments/test_probe.py
- Analysis: experiments/analyze_all.py
- SLURM: scripts/slurm_all_learner_counterfactual.sh
- Instructions: [EXPERIMENT_1B.md](EXPERIMENT_1B.md)
- Output: results/all_learner_counterfactual/

Run the unit test first; pilot array tasks 0 and 3 (seed 42 for each policy), then tasks 1,2,4,5 after validation. Record the actual code revision, environment, job IDs, and dates at execution.

### Limitations and design decisions

The diagnostic split reduces the original pairing validation set from 5,000 to 2,500, so trajectories may differ from earlier runs. The strongest learner may receive a weaker counterfactual teacher. Scaled CE changes the data-loss coefficient, not momentum or weight decay. Probe isolation is designed but not runtime-verified; compare with a no-probe run under the same split. The 20-hour SLURM limit is unvalidated. No paired recovery trajectories or gradient alignment measurements are included yet. This experiment tests immediate objective effects, not permanent harm or a specific mechanism.

### Execution record — pending

| Policy | Seed | Job ID | Start date | End date | Status |
|---|---:|---|---|---|---|
| AccDiff | 42 | — | — | — | Pending pilot |
| MWM_AccDiff | 42 | — | — | — | Pending pilot |
| AccDiff | 43 | — | — | — | Pending |
| AccDiff | 44 | — | — | — | Pending |
| MWM_AccDiff | 43 | — | — | — | Pending |
| MWM_AccDiff | 44 | — | — | — | Pending |

### Results — pending

| Policy | CE gain | KD gain | CE minus KD | Mixed gain | Scaled CE gain | CE harm / KD help rate |
|---|---|---|---|---|---|---|
| AccDiff | — | — | — | — | — | — |
| MWM_AccDiff | — | — | — | — | — | — |

### Interpretation, anomalies and next decision — pending

Append dated entries after the pilot and full runs. Include failed jobs, deviations, figures, seed-level results, uncertainty, alternative explanations, and whether each hypothesis is supported, contradicted, or unresolved. Choose subsequent experiments based on the evidence.

