# Length Generalisation Failure in Differentiable Stacks: code

Code for the experiments, figures and quoted numbers of the paper. Everything runs on a CPU.

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing the paper

```bash
bash run_all.sh --quick    # smoke test of the whole chain, a few minutes
bash run_all.sh            # everything: training, recordings, figures, numbers
```

`run_all.sh` lists every command. All outputs go to `results/`:

- `results/grid/<task>/<controller>/seed<k>/` holds the training log and the checkpoints.
  Each `loss_<level>/` folder holds the checkpoint saved the first time the validation loss fell
  below that level, with its recordings (`records_*.npz`, `tokens.csv`, `tokens_free.csv`).
- `results/figures/paper/` holds the figures, under the file names used in the paper.
- `results/paper_numbers.txt` holds the numbers quoted in Section 6 and Appendix B.

Training is seeded: the seed fixes the initialisation and the training data. Results can still
differ slightly across platforms and JAX versions.

## Files (in `experiments/`)

| File | Purpose |
|---|---|
| `stack_utils.py` | The differentiable stack (Section 3). |
| `model.py`, `model_extra.py` | The StackRNN with the affine, MLP and deep MLP controllers. |
| `tasks.py` | Sequence reversal, Dyck-2 and stack manipulation: training batches, evaluation inputs and reference stack actions. |
| `train_utils.py` | Training step, checkpoint loading, teacher-forced recording. |
| `train_checkpoints.py` | Trains one model and saves checkpoints at fixed validation losses. |
| `record_checkpoints.py` | Teacher-forced recordings at lengths chosen per checkpoint; V_n, correctness and the filter of every output token. |
| `record_free_running.py` | The same inputs, decoded greedily (free-running). |
| `analyse.py`, `retrieval_checkpoints.py` | Cumulative variance and the exact retrieval probability of every filtered output token. |
| `plots.py` | The accuracy, retrieval and stack figures. |
| `figure_constant_error.py` | The constant-error figure of Section 5. |
| `paper_numbers.py` | The numbers quoted in Section 6 and Appendix B. |
| `test_analysis.py` | Checks the exact retrieval computation against the closed form of Section 5. |
