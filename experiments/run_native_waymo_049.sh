#!/usr/bin/env bash
# Run from the repository root in the streetcrafter environment.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
work=experiments/work/waymo-049-native-diffusion
guides="$work"
mkdir -p "$work"
exec 9>"$work/run.lock"
flock -n 9 || { echo "A native-resolution run is already active." >&2; exit 1; }
if [[ ! -s "$guides/camera.json" || ! -s "$guides/guides/000123.png" ]]; then
    python -c 'from experiments.author_waymo_guides import main; from pathlib import Path; main(Path("experiments/work/waymo-049-native-diffusion"), use_loader_resolution=True)' --config configs/waymo_val_049.yaml mode diffusion
fi
if [[ ! -s "$work/condition.pt" ]]; then
    python -m experiments.native_waymo_diffusion prepare
fi
if [[ ! -s "$work/sample.pt" ]]; then
    python -m experiments.native_waymo_diffusion denoise
fi
python -m experiments.native_waymo_diffusion decode
