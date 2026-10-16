#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:00:00
#SBATCH -J ev-serve
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
#
# Start one sweep server and hold it until the job ends or <server dir>/STOP appears, for
# interactive debugging. (Full runs use sweep/launch.sbatch; other job scripts source
# sweep/serve_lib.sh directly.) Clients join the job's node with:
#   srun --jobid <id> --overlap ./ctr python -m sweep.run_eval --server-dir <server dir> --kinds smoke
#
#   sweep/submit.sh -J ev-serve-ornith9b sweep/serve.sbatch ornith9b-bf16-base 1 [tools]
set -uo pipefail
KEY=${1:?usage: serve.sbatch KEY K [tools]}
K=${2:?usage: serve.sbatch KEY K [tools]}
TOOLS=${3:-}
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
cd "$ROOT" || exit 1
# shellcheck source=serve_lib.sh
source sweep/serve_lib.sh
SERVER_DIR=results/servers/${KEY}.mtp${K}${TOOLS:+.tools}-${SLURM_JOB_ID}
sweep_serve_start "$KEY" "$K" "$SERVER_DIR" "$TOOLS" || exit 2
sweep_serve_wait || exit 3
echo "== serving $KEY at $SWEEP_BASE_URL on $(hostname); server dir $SWEEP_SERVER_DIR; touch STOP there to end"
while kill -0 "$SWEEP_SPID" 2>/dev/null && [[ ! -e "$SWEEP_SERVER_DIR/STOP" ]] \
      && (( $(date +%s) < SWEEP_JOB_END - 120 )); do
  sleep 10
done
sweep_serve_stop
./ctr python -m sweep.serverstats "$SWEEP_SERVER_DIR"
