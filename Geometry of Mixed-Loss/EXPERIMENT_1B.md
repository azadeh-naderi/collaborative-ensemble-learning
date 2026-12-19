# Experiment 1B

Run from repository root with the existing torch-cuda environment.

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python "Geometry of Mixed-Loss/experiments/test_probe.py"
mkdir -p logs
sbatch --array=0,3 "Geometry of Mixed-Loss/scripts/slurm_all_learner_counterfactual.sh"
# After pilot validation:
sbatch --array=1,2,4,5 "Geometry of Mixed-Loss/scripts/slurm_all_learner_counterfactual.sh"
python "Geometry of Mixed-Loss/experiments/analyze_all.py"
```

Six runs, 220 rounds, all nine learners before rounds 40,60,80,100,150,220.
Each probe uses the same augmented batches and copied optimizer state for CE,
KD, mixed, scaled CE and no update. Teacher is the best other learner by
round-start pairing accuracy. The strongest learner may have a weaker teacher.
The original validation set is split into pairing and diagnostic halves;
the test set is reserved for final evaluation. This changes the pairing
sample relative to the original CEL-Net runs. Compare policies within this
new protocol. Use --probe_rounds with no values for a no-probe control
under the same split. Probe RNG is isolated; deterministic GPU equivalence
must still be verified. Scaled CE scales the data loss, not momentum or decay.
The scheduler steps after each real epoch; probe branches use the current LR.
Only clean labels are supported. Results are saved after each probe round.
No resume support; reruns overwrite the output. Seed-level summaries are
descriptive, not independent-update significance tests. Runtime and GPU
memory have not been measured. No gradient or paired recovery analysis yet.
