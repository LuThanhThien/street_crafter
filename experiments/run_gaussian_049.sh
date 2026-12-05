#!/usr/bin/env bash
# Run from the repository root in the streetcrafter environment. All phases are serial.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
work=experiments/work/gaussian-waymo-049
reference=experiments/work/waymo-049-author-website
mkdir -p "$work"
exec 9>"$work/run.lock"
flock -n 9 || { echo "Gaussian experiment is already running." >&2; exit 1; }
if [[ ! -s "$reference/camera.json" || ! -s "$reference/guides/000123.png" ]]; then
    python -m experiments.author_waymo_guides --config configs/waymo_val_049.yaml mode diffusion
fi
python -m experiments.gaussian_colmap
if [[ ! -e "$work/seed.done" ]]; then
    python -m experiments.gaussian_seed
    touch "$work/seed.done"
fi
while [[ ! -s "$work/trained_model/iteration_30000.pth" ]]; do
    status=0
    python -m experiments.gaussian_049 fit || status=$?
    case "$status" in
        0) test -s "$work/trained_model/iteration_30000.pth" ;;
        75) python -m experiments.gaussian_049 refresh ;;
        *) exit "$status" ;;
    esac
done
python -m experiments.gaussian_049 render
if [[ ! -s "$reference/authors-049.mp4" ]]; then
    curl -fL --retry 2 -o "$reference/authors-049.mp4.part" https://raw.githubusercontent.com/yunzhiy/project_page_assets/64b5d1aab57ff8f613225d80b808ac3b1f29ef45/street_crafter/waymo_result/049_visualization_caption.mp4
    echo "557f43112ea90d82f1502316ed60c37f1d164c560e6eafb07f87cf0236d0497f  $reference/authors-049.mp4.part" | sha256sum -c -
    mv "$reference/authors-049.mp4.part" "$reference/authors-049.mp4"
fi
python -m experiments.compare_author_waymo --gaussian experiments/outputs/scene-fitted-gaussian_waymo-049_author-3m-left_576x320/video.mp4
