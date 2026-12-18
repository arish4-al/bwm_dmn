#!/bin/bash
#SBATCH --job-name=seq_trial_spikes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH -p pi_fiete
#SBATCH --time=6:00:00
#SBATCH --mail-user=arily
#SBATCH --mail-type=FAIL
#SBATCH -o seq_trial_spikes_%j.out

# Trial-level spike times, six trial types, stimulus- and movement-aligned,
# for all good units of the 515 stack insertions (seq_detect/seq_trial_spikes.py),
# one job: compute then stack, and verify the rebuilt odd/even PETHs against
# P_circ of the per-type stimulus run (seq_detect/) and movement run
# (seq_detect_move/).
#   sbatch seq_detect/run_seq_trial_spikes_slurm.sh
# Output: /orcd/data/fiete/001/om2/arily/int-brain-lab/ONE/alyx/dmn/res/seq_trial_spikes_all/seq_trial_spikes.npz
# (the LLL / RRR export in seq_trial_spikes/ is left as it is)

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

REPO_DIR="${REPO_DIR:-$HOME/int-brain-lab/bwm_dmn}"
ONE_DIR=/orcd/data/fiete/001/om2/arily/int-brain-lab/ONE/alyx
OUT="${OUT:-$ONE_DIR/dmn/res/seq_trial_spikes_all}"
SEQ="${SEQ:-$ONE_DIR/dmn/res/seq_detect/seq_detect.npz}"
SEQ_MOVE="${SEQ_MOVE:-$ONE_DIR/dmn/res/seq_detect_move/seq_detect.npz}"

module load miniforge
conda activate ~/conda_envs/ibl
cd "$REPO_DIR"
echo "Host: $(hostname) Date: $(date) OUT=$OUT"
git log -1 --oneline

python3 -u seq_detect/seq_trial_spikes.py compute --out "$OUT" --one-cache-dir "$ONE_DIR"
python3 -u seq_detect/seq_trial_spikes.py stack --out "$OUT" --verify "$SEQ" --verify-move "$SEQ_MOVE"
ls -lh "$OUT"/seq_trial_spikes.npz
echo "Done: $(date)"
