#!/bin/bash
#SBATCH --job-name=seq_trial_peak
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -p pi_fiete
#SBATCH --time=2:00:00
#SBATCH --mail-user=arily
#SBATCH --mail-type=FAIL
#SBATCH -o seq_trial_peak_%j.out

# Single-trial peak reliability (seq_detect/seq_trial_peak.py) for all good
# units of the 515 stack insertions, six stimulus-aligned types, one job:
# compute (all insertions; ~1 ms per unit and type locally) then stack.
#   sbatch seq_detect/run_seq_trial_peak_slurm.sh
# Output: $ONE_CACHE_DIR/dmn/res/seq_trial_peak/seq_trial_peak.npz

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

REPO_DIR="${REPO_DIR:-$HOME/int-brain-lab/bwm_dmn}"
ONE_CACHE_DIR="${ONE_CACHE_DIR:-/orcd/data/fiete/001/om2/arily/int-brain-lab/ONE/alyx}"
export ONE_CACHE_DIR
OUT="${OUT:-$ONE_CACHE_DIR/dmn/res/seq_trial_peak}"

module load miniforge
conda activate ~/conda_envs/ibl
cd "$REPO_DIR"
echo "Host: $(hostname) Date: $(date) OUT=$OUT"
git log -1 --oneline

python3 -u seq_detect/seq_trial_peak.py compute --out "$OUT" --one-cache-dir "$ONE_CACHE_DIR"
python3 -u seq_detect/seq_trial_peak.py stack --out "$OUT"
ls -lh "$OUT"/seq_trial_peak.npz
echo "Done: $(date)"
