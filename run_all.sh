#!/usr/bin/env bash
# Reproduces the experiments, figures and numbers of the paper. Run from the repository root.
#   bash run_all.sh --quick    # smoke test of the whole chain (a few minutes)
#   bash run_all.sh            # everything; the 120 training runs take most of the time
set -euo pipefail
cd "$(dirname "$0")/experiments"

if [[ "${1:-}" == "--quick" ]]; then
  python test_analysis.py
  python train_checkpoints.py --task stack_manipulation --controller affine --quick
  python record_checkpoints.py --only quick --levels 100 --max-length 200
  python record_free_running.py --only quick --levels 100
  python figure_constant_error.py --inputs 20 --samples 200 --out ../results/quick_figures
  echo "Smoke test passed. Outputs in results/; delete them with: rm -rf results"
  exit 0
fi

# 1. Training: ten seeds, three tasks, four controllers (each run is independent and can run in parallel).
for seed in $(seq 0 9); do
  for task in reversal dyck2 stack_manipulation; do
    python train_checkpoints.py --task "$task" --controller affine --seed "$seed"
    python train_checkpoints.py --task "$task" --controller mlp --seed "$seed"
    python train_checkpoints.py --task "$task" --controller mlp --seed "$seed" --layers 5 --steps 60000 \
        --levels 1e-1 3e-2 1e-2 3e-3 1e-3
    python train_checkpoints.py --task "$task" --controller mlp --seed "$seed" --hidden 256 --state-dim 256
  done
done

# 2. Teacher-forced and free-running recordings at validation loss 1e-1, 1e-2, 1e-3, and retrieval probabilities.
python record_checkpoints.py
python record_free_running.py
python retrieval_checkpoints.py --free --workers 4

# 3. Figures.
G=../results/grid
F=../results/figures
python figure_constant_error.py --out "$F/constant_error"
python plots.py --stack "$G/dyck2/affine/seed4/loss_1e-01" --stack-sample 24 --out "$F/stack"
python plots.py --grid "$G" --free --window-ok-only --no-bands --short-title --controllers affine mlp mlp64x5 --out "$F/free"
python plots.py --grid "$G" --window-ok-only --no-bands --short-title --controllers affine mlp mlp64x5 --out "$F/teacher_forced"
python plots.py --grid "$G" --free --window-ok-only --no-bands --short-title --controllers mlp256 --out "$F/mlp256"
python plots.py --retrieval "$G/retrieval_free_window_ok.csv" --free --controllers affine mlp mlp64x5 --out "$F/free"

# Copies under the file names used in the paper.
mkdir -p "$F/paper"
cp "$F"/constant_error/stack_decay_exact_100_0.08.pdf "$F/paper/stack_decay_exact_100_0.08.pdf"
cp "$F"/stack/fig10_stack_dyck2_affine_seed4_loss_1e-01_L*_input24.pdf "$F/paper/stack_illustration.pdf"
cp "$F/free/fig9_grid_free_window_ok_no_bands_short_title.pdf" "$F/paper/accuracy_grid_free.pdf"
cp "$F/teacher_forced/fig9_grid_window_ok_no_bands_short_title.pdf" "$F/paper/accuracy_grid_teacher_forced.pdf"
cp "$F/mlp256/fig9_grid_free_window_ok_no_bands_short_title.pdf" "$F/paper/accuracy_grid_free_mlp256.pdf"
cp "$F/free/fig11_retrieval_grid_free.pdf" "$F/paper/retrieval_grid.pdf"
cp "$F/free/fig12_retrieval_scaled_grid_free.pdf" "$F/paper/retrieval_scaled_grid.pdf"

# 4. The numbers quoted in Section 6 and Appendix B.
python paper_numbers.py | tee ../results/paper_numbers.txt
