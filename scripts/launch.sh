#!/usr/bin/env bash
# Run a command as a named run on this machine (the experiment scripts call it to submit their jobs).
#   scripts/launch.sh [--time T] [--cpus N] [--mem M] [--resume] [--after JOB] <run_name> <num_gpus|none> -- <command ...>
# The run directory runs/<run_name> receives stdout.log and status.txt; FF3D_RUN_DIR points to it inside the command.
# Runs execute in the foreground, one after another (--time, --cpus, --mem and --after are accepted and ignored; with a
# batch scheduler, wrap the same command in a job instead). The GPU used is the one in CUDA_VISIBLE_DEVICES.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/server_env.sh
while [[ "${1:-}" == --* ]]; do
  case "$1" in --resume) shift ;; *) shift 2 ;; esac
done
run="$1"; gpus="$2"; shift 2; [[ "${1:-}" == "--" ]] && shift
rundir="$FF3D_ROOT/runs/$run"
mkdir -p "$rundir"
echo "run $run gpus=$gpus start $(date -Iseconds)" >> "$rundir/stdout.log"
set +e
FF3D_RUN_DIR="$rundir" bash -c "$*" >> "$rundir/stdout.log" 2>&1
rc=$?
set -e
echo "exit=$rc $(date -Iseconds)" > "$rundir/status.txt"
echo "finished $run exit=$rc"
exit $rc
