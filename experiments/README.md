# StreetCrafter: Street View Synthesis with Controllable Video Diffusion Models

## Reproduced inference experiments

Open `experiments/outputs/` and choose a folder. Each folder contains one experiment's `video.mp4`. The folder name gives the checkpoint, dataset, camera experiment and resolution.

| Folder prefix | Meaning |
| --- | --- |
| `original-pretrained_` | Original high-resolution checkpoint, `vista_condition_high_res_mix_v2.safetensors` |
| `waymo-multicamera_` | Checkpoint trained with multiple Waymo cameras, `vista_condition_multi_cameras.safetensors` |
| `lidar-only_` | Rendered LiDAR conditions without a diffusion checkpoint |
| `scene-fitted-gaussian_` | Dynamic Gaussians fitted to one recorded scene using the original diffusion checkpoint for novel-view supervision |
| `checkpoint-comparison_` | Both checkpoints side by side, original on the left and Waymo multi-camera on the right |

| Experiment folder under `experiments/outputs/` | Frames | Preview |
| --- | ---: | --- |
| `original-pretrained_waymo-049_left-lane-pilot_448x256` | 18 | [Both checkpoints](previews/waymo-checkpoint-comparison.gif) |
| `waymo-multicamera_waymo-049_left-lane-pilot_448x256` | 18 | |
| `original-pretrained_waymo-049_left-lane-pilot_640x384` | 18 | [Both checkpoints](previews/waymo-checkpoint-comparison-640.gif) |
| `waymo-multicamera_waymo-049_left-lane-pilot_640x384` | 18 | |
| `checkpoint-comparison_waymo-049_left-lane-pilot_640x384-per-view` | 18 | [Side by side](previews/waymo-checkpoint-comparison-640.gif) |
| `original-pretrained_waymo-049_author-3m-left_576x320` | 24 | [Website reproduction, local Ours-V](previews/waymo-049-author-reproduction.gif) |
| `original-pretrained_waymo-049_author-3m-left_1024x576` | 24 | [Native-resolution diffusion](previews/waymo-049-native-diffusion.gif) |
| `scene-fitted-gaussian_waymo-049_author-3m-left_576x320` | 24 | [Fitted Gaussians](previews/waymo-049-gaussian-reproduction.gif) |
| `scene-fitted-gaussian_waymo-049_3m-right_576x320` | 101 | [3 m right](previews/waymo-049-gaussian-3m-right.gif) |
| `scene-fitted-gaussian_waymo-049_raised-1m-front_576x320` | 101 | [1 m higher in the same lane](previews/waymo-049-gaussian-raised-1m-front.gif) |
| `original-pretrained_waymo-049_fixed-left-lane_448x256` | 198 | |
| `original-pretrained_waymo-049_gradual-left-lane-change_448x256` | 198 | [Lane change](previews/waymo-left-lane-change.gif) |
| `lidar-only_waymo-049_fixed-drone-oblique-follow_512x288` | 178 | |
| `original-pretrained_waymo-049_fixed-drone-oblique-follow_512x320` | 178 | [Fixed drone](previews/waymo-five-camera-fixed-drone.gif) |
| `original-pretrained_waymo-049_360-orbit_512x320` | 178 | [Orbit](previews/waymo-360-orbit.gif) |
| `original-pretrained_waymo-049_fixed-drone-photo-guide_512x320` | 178 | |
| `original-pretrained_waymo-049_fixed-drone-filled-background_512x320` | 178 | |
| `original-pretrained_waymo-049_fixed-drone-rgbd_512x320` | 178 | |
| `original-pretrained_waymo-049_high-angle-pilot-guide-reference_512x320` | 15 | |
| `original-pretrained_waymo-049_high-angle-pilot-rgb-reference_512x320` | 15 | |
| `original-pretrained_argoverse2_urban-drone-photo-guide_640x384` | 100 | [Photo guide](previews/argoverse2-urban-drone.gif) |
| `original-pretrained_argoverse2_urban-drone-lidar-guide_640x384` | 100 | [LiDAR guide](previews/argoverse2-lidar-drone.gif) |
| `original-pretrained_argoverse2_urban-drone-composite_640x384` | 100 | [Urban composite](previews/argoverse2-urban-composite.gif) |

The fixed drone and orbit use five source cameras with the original checkpoint. Both urban-drone renders used to make the composite also use the original checkpoint.

The commands below write shared guides, downloaded inputs and resumable windows to `experiments/work/`. Diffusion runs under `work/` put the finished video in `experiments/outputs/` automatically. Additional trials include the checkpoint and sampler settings in the folder name so different seeds and step counts stay separate. The original archive is in `experiments/work/archive/`. Full MP4s stay local.

```bash
# Upgrade a laptop that still has the previous numbered output folders.
python -m experiments.organize_outputs --migrate

# Refresh the output folders from already-completed work on this machine.
python -m experiments.organize_outputs
```

## Installation

### Clone this repository
```
git clone --recursive --branch experiment https://github.com/LuThanhThien/street_crafter.git
cd street_crafter
```

### Set up the environment

```bash
conda create -n streetcrafter python=3.9
conda activate streetcrafter

# Install dependencies.
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# On my local
conda install --override-channels \
  -c nvidia/label/cuda-12.1.1 -c conda-forge \
  cuda-nvcc=12.1 cuda-libraries-dev=12.1 gxx_linux-64=12

export CUDA_HOME="$CONDA_PREFIX"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"

python -m pip install ninja

# Install requirements
# NOTE: MAX_JOBS=1 is to lower the peak RAM usage
MAX_JOBS=1 pip install --no-build-isolation -r requirements.txt

# Install gsplat
# NOTE: Only when use 3d gaussian splatting
# pip install "git+https://github.com/dendenxu/gsplat.git" 
# This issue might help when installation fails: https://github.com/nerfstudio-project/gsplat/issues/226

# Install submodules
MAX_JOBS=1 pip install  --no-build-isolation ./submodules/sdata
MAX_JOBS=1 pip install  --no-build-isolation ./submodules/simple-knn
```

## Data

### Model Weights

The pretrained model weights can be downloaded from this [link](https://drive.google.com/file/d/1Qtdkm0wvIUSMWQMVldd-d16rHZsNFFt1/view?usp=drive_link) to `video_diffusion/ckpts` directory. 

### Example scenes

Download example scenes on this [link](https://drive.google.com/drive/folders/1a9RirdkWONZ6DUNXEo_wUk-yefM5ryEd?usp=drive_link) to `data/waymo` directory.

## Inference

```bash
python render.py --config ./configs/waymo_val_049.yaml mode diffusion
```

## Trouble shooting

### sh: 1: colmap: not found

```bash
sudo apt update
sudo apt install colmap -y
colmap -h
```

## Waymo 049 continuous camera shots

Earlier runs live in `experiments/work/archive/` under `initial-waymo049-viewpoint-tests`, `fixed-drone-dense-lidar-original-lens`, and `fixed-drone-dense-lidar-wide-lens`. The original commands below reproduce the earlier directory layout.

Run from the repository root in the `streetcrafter` environment.

```bash
# 198 consecutive front-camera timestamps, frames 0–197, about 19.8 s at 10 fps.
# Build the recorded, left-shift, chase, and rising drone LiDAR guides.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 python -m experiments.render_guides --paths recorded left chase drone
ls experiments/work/049/*/guides.mp4
```

The left, chase, and rising drone paths start at the recorded camera and ease toward their final pose. The left path shifts 2 m left. Chase moves 4 m back and 2 m up with 12° downward pitch. Drone moves 8 m back and 5 m up with 24° downward pitch. Each folder contains its camera matrices and timestamps by frame index. The full videos stay local.

### LiDAR conditions only, fixed drone and 360° orbit

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 10 python -m experiments.render_guides --paths fixed-drone orbit
ls experiments/work/049/{fixed-drone,orbit}/guides.mp4
```

Both cameras start 9 m behind the ego origin and 6 m above it and aim at a point 1 m above that origin. The fixed camera follows the vehicle. The orbit rotates once in its moving coordinate system. Missing LiDAR returns leave holes, including where the sensor vehicle itself would appear.

### Diffusion on the laptop GPU

```bash
conda activate streetcrafter
python -m pip install --no-deps accelerate==0.34.2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Pilot: 12 generated frames. Peak PyTorch allocation on the 4 GB RTX 3050 Laptop: 3.13 GiB.
nice -n 10 python -m experiments.sample_video --paths drone --limit 12

# Two full-length experiments: drone from frame zero, then car-centered orbit.
nice -n 10 python -m experiments.sample_video --paths fixed-drone orbit

# Recorded-view baseline and three smooth transitions.
nice -n 10 python -m experiments.sample_video --paths recorded left chase drone
ls experiments/work/049/*/320x192_w12_o3_s12_seed23/diffusion.mp4
```

The laptop run uses the authors’ pretrained high-resolution checkpoint at 320×192, 12 Euler denoising steps, CFG 2.5, and seed 23. Each window has one recorded RGB reference plus 12 target frames. Three target frames overlap between windows and are blended in RGB. Re-running the command resumes from saved conditions and denoised latents. Each output MP4 contains only generated target frames.


### Fixed drone with a full-scene LiDAR guide

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Control: compare dense and windowed LiDAR at the same frames and focal length.
nice -n 10 python -m experiments.render_guides --paths fixed-drone --scene-background --start 20 --end 197 --out experiments/work/049-scene
# Same fixed camera pose, wider virtual lens.
nice -n 10 python -m experiments.render_guides --paths fixed-drone --scene-background --hfov 92 --start 20 --end 197 --out experiments/work/049-fixed-v2
nice -n 10 python -m experiments.sample_video --root experiments/work/049-fixed-v2 --paths fixed-drone --guide-init 0.5
ls experiments/work/049-fixed-v2/fixed-drone/{guides.mp4,320x192_w12_o3_s12_seed23_guide0.5/diffusion.mp4}
```

Frames 20–197 give 17.8 seconds at 10 fps. The two-second lead-in supplies earlier observations of the road behind the vehicle. The guide uses `lidar/background/full.ply`, 10 cm world-space splats, and actors placed at the target timestamp. Each diffusion window uses a target-pose guide as its reference and starts from noisy guide latents for the last 6 of 12 Euler steps. The recording vehicle has no exterior model in this experiment.


### Front camera in the adjacent lane

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=experiments/work
pilot=01-front-camera-left-lane-pilot
fixed=02-front-camera-fixed-left-lane
change=03-front-camera-lane-change
nice -n 10 python -m experiments.render_guides --paths left-lane --scene-background --out "$root" --folder "$pilot"
nice -n 10 python -m experiments.render_guides --paths change-left --scene-background --out "$root/$change" --folder lidar-only
# Recorded front RGB reference with rendered LiDAR.
nice -n 10 python -m experiments.sample_video --root "$root" --paths "$pilot" --width 448 --height 256 --window 9 --steps 16 --limit 18
# Reproject front-camera photos into the target views.
nice -n 15 python -m experiments.reproject_photos --input "$root/$pilot" --out "$root" --folder "$fixed" --cameras 0
nice -n 15 python -m experiments.reproject_photos --input "$root/$change/lidar-only" --out "$root" --folder "$change" --cameras 0
nice -n 10 python -m experiments.sample_video --root "$root" --paths "$fixed" "$change" --width 448 --height 256 --window 9 --steps 16 --guide-init 0.5 --rgb-reference
```

`left-lane` stays 3.5 m left from frame zero. `change-left` begins in the recorded lane, crosses left, and holds. Both retain the recorded camera orientation and height. Calibrated front photos provide image detail; the processed Waymo LiDAR colors can include observations from all five cameras.

![Recorded front camera and generated adjacent left lane over the first 1.8 seconds](previews/left-lane-pilot.gif)

### Optional checkpoint trained on multiple Waymo cameras

[Authors’ Waymo multi-camera checkpoint](https://drive.google.com/file/d/1GUZw4s2-B9KmUWYNduHa-ur5kVciOyTI/view) · Use **Download** and **Download anyway** in Drive and save the file beside the original checkpoint.

```bash
ls -lh video_diffusion/ckpts/vista_condition_{high_res_mix_v2,multi_cameras}.safetensors
```

Pass `--checkpoint video_diffusion/ckpts/vista_condition_multi_cameras.safetensors` to `experiments.sample_video` to use these weights. Each checkpoint has its own output directory.

The [pinned Hugging Face mirror](https://huggingface.co/datasets/zfkuang/temp_ckpts/blob/d7bcbc1778c5c3ea9c4c8c0008bc5e809b2693de/vista_condition_multi_cameras.safetensors) supports resuming. Run from the repository root.

```bash
(
  set -e
  cd video_diffusion/ckpts
  name=vista_condition_multi_cameras.safetensors
  revision=d7bcbc1778c5c3ea9c4c8c0008bc5e809b2693de
  if [ ! -f "$name" ]; then
    curl -fL --retry 4 -C - -o "$name.part" "https://huggingface.co/datasets/zfkuang/temp_ckpts/resolve/$revision/$name?download=true"
    echo "491c86d4868d323f719854c047d904a0fcd9fa14b918bd832c568ea7d7d51148  $name.part" | sha256sum -c -
    mv -- "$name.part" "$name"
  else
    echo "491c86d4868d323f719854c047d904a0fcd9fa14b918bd832c568ea7d7d51148  $name" | sha256sum -c -
  fi
)
```

### Full lane change and five-camera fixed drone

The lane-change video contains 198 generated frames, 19.8 seconds at 10 fps. This preview samples the full shot and plays it faster.

![Waymo 049 generated left lane change, from the recorded lane to the adjacent lane](previews/waymo-left-lane-change.gif)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=experiments/work
fixed_drone=04-five-camera-fixed-drone

nice -n 12 python -m experiments.render_guides --paths fixed-drone --scene-background --look-ahead 5 --hfov 82 --start 20 --end 197 --out "$root/$fixed_drone" --folder lidar-only
nice -n 12 python -m experiments.reproject_photos --input "$root/$fixed_drone/lidar-only" --out "$root" --folder "$fixed_drone" --cameras 0 1 2 3 4
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$fixed_drone" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.45
```

The virtual camera follows 9 m behind and 6 m above the ego origin. Its aim point is 5 m forward and 1 m above the origin. The five calibrated Waymo cameras supply RGB to a single target-view guide for each timestamp. The video model receives that guide sequence and a reference in the target view.

### Fixed drone with completed distant scenery

```bash
root=experiments/work
fixed_drone=04-five-camera-fixed-drone
filled="$fixed_drone/filled-camera-guides"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 12 python -m experiments.fill_waymo_guides --input "$root/$fixed_drone" --out "$root/$filled"
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$filled" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.6
```

The calibrated photos fill holes at the horizon using a distant shell and a local road plane. Generated 512×320 frames are decoded two at a time with one frame of temporal overlap to fit the laptop GPU.

### Fixed drone with RGB-D reprojection

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=experiments/work
fixed_drone=04-five-camera-fixed-drone
rgbd="$fixed_drone/rgbd-guides"
nice -n 12 python -m experiments.reproject_depth --input "$root/$fixed_drone" --out "$root/$rgbd"
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$rgbd" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.78
```

This variant completes sparse LiDAR depth in each source camera image and projects colored pixels into the virtual camera. The nearest surface determines which colors can contribute to each output pixel. Only observations at the target timestamp supply moving objects.

### Downward-looking Waymo follow camera

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=experiments/work
drone=04-five-camera-fixed-drone
pilot="$drone/high-angle/intersection-pilot"
nice -n 12 python -m experiments.render_guides --paths fixed-drone --scene-background --radius 7 --height 10 --hfov 76 --start 145 --end 159 --out "$root/$pilot" --folder lidar-only
nice -n 12 python -m experiments.reproject_photos --input "$root/$pilot/lidar-only" --out "$root/$drone/high-angle" --folder intersection-pilot --cameras 0 1 2 3 4 --frame-offsets 0 -8 -16 8 -40
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$pilot" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.6 --rgb-reference
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$pilot" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.6

follow="$drone/oblique-follow"
nice -n 12 python -m experiments.render_guides --paths fixed-drone --scene-background --radius 8 --height 8.5 --look-ahead 2 --hfov 80 --start 20 --end 197 --out "$root/$follow" --folder lidar-only
nice -n 12 python -m experiments.reproject_photos --input "$root/$follow/lidar-only" --out "$root/$drone" --folder oblique-follow --cameras 0 1 2 3 4 --frame-offsets 0 -8 -16 8 -40
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$follow" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.6 --rgb-reference
```

The 15-frame pilot compares the two reference images at the same camera poses and seed. The recorded RGB reference kept the oblique view and produced clearer lane markings. The full-length follow camera uses a shallower downward angle of about 37° so more of the street ahead stays in frame.

[Accelerated preview of the 17.8-second Waymo fixed-drone shot](previews/waymo-five-camera-fixed-drone.gif)

The downward view keeps the lane boundaries and sidewalks visible throughout. Vehicle shapes near the intersection can stretch. The ego vehicle exterior is unobserved.

### One revolution around the moving Waymo ego vehicle

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=experiments/work
orbit=05-five-camera-360-orbit
nice -n 12 python -m experiments.render_guides --paths orbit --scene-background --radius 8 --height 8.5 --hfov 90 --start 20 --end 197 --out "$root/$orbit" --folder lidar-only
nice -n 12 python -m experiments.reproject_photos --input "$root/$orbit/lidar-only" --out "$root" --folder "$orbit" --cameras 0 1 2 3 4 --frame-offsets 0 -8 -16 8 -40 -75
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$orbit" --width 512 --height 320 --window 7 --overlap 2 --steps 16 --guide-init 0.6 --view-reference
```

The virtual camera follows an 8 m circle in moving ego coordinates. The lens points toward the ego center, 1 m above the origin. Each diffusion window uses the recorded camera facing closest to its target direction as a reference. Historical frames provide additional road coverage around the back.

![Accelerated preview of one revolution around the moving Waymo ego vehicle](previews/waymo-360-orbit.gif)

### Argoverse 2 urban fixed drone at higher resolution

[Argoverse 2 Sensor Dataset and camera specifications](https://www.argoverse.org/av2.html) · [Wilson et al., Argoverse 2](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/4734ba6f3de83d861c3176a6273cac6d-Abstract-round2.html)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install --no-deps pyarrow==17.0.0
root=experiments/work
av=06-argoverse-high-resolution-drone
nice -n 12 python -m experiments.argoverse_drone --log 04994d08-156c-3018-9717-ba0e29be8153 --start 22 --count 100 --width 960 --height-m 8.5 --radius-m 8 --look-ahead-m 2 --out "$root/$av"
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$av" --width 640 --height 384 --window 4 --overlap 1 --steps 16 --guide-init 0.6 --view-reference
```

The first command downloads synchronized observations, calibration, vehicle poses and object tracks from the public validation log. The seven ring cameras supply RGB with source images of 2048×1550 or 1550×2048. Guidance is 960×540. The target diffusion resolution is 640×384.

Argoverse 2 source data are credited to the Argoverse team and Wilson et al. The generated preview adapts those observations through camera reprojection and diffusion and is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

![Argoverse 2 urban drone, 100 frames at native 640×384](previews/argoverse2-urban-drone.gif)

The road and crosswalks are recognizable. Some vehicles have flat roofs and stretched sides where the guides project photographs onto annotated cuboids.

### Waymo checkpoint comparison on the same left-lane pilot

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pilot=01-front-camera-left-lane-pilot
weights=video_diffusion/ckpts
for checkpoint in vista_condition_high_res_mix_v2 vista_condition_multi_cameras; do
  nice -n 12 python -m experiments.sample_video --root experiments/work --paths "$pilot" --width 448 --height 256 --window 9 --overlap 3 --steps 16 --seed 23 --limit 18 --checkpoint "$weights/$checkpoint.safetensors"
  nice -n 12 python -m experiments.sample_video --root experiments/work --paths "$pilot" --width 640 --height 384 --window 4 --overlap 1 --steps 16 --seed 23 --limit 18 --checkpoint "$weights/$checkpoint.safetensors"
done
```

Both models see identical raw LiDAR guides, reference photos and random seed at each resolution. At 448×256 both produce a plausible adjacent lane. The Waymo multi-camera weights change the appearance of oncoming cars, while fine vehicle detail remains soft in both.

![Original and Waymo multi-camera checkpoints, 448×256](previews/waymo-checkpoint-comparison.gif)

At 640×384, both preserve the road layout. The multi-camera checkpoint distorts the nearest oncoming car toward the end of this 1.8-second pilot. The original checkpoint gives that car a more recognizable shape. These observations apply to this shot and seed.

[Side-by-side preview at 640×384](previews/waymo-checkpoint-comparison-640.gif)

```bash
pilot=experiments/work/01-front-camera-left-lane-pilot
ffmpeg_bin=$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
"$ffmpeg_bin" -n -i "$pilot/640x384_w4_o1_s16_seed23_first18/diffusion.mp4" -i "$pilot/640x384_w4_o1_s16_seed23_vista_condition_multi_cameras_first18/diffusion.mp4" -filter_complex_threads 1 -filter_complex hstack -threads 1 -c:v libx264 -crf 17 "$pilot/checkpoint-comparison-640.mp4"
python -m experiments.organize_outputs
```

The local side-by-side MP4 shows the original weights on the left and Waymo multi-camera weights on the right.

### Argoverse 2 drone with measured LiDAR surfaces

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=experiments/work
av=06-argoverse-high-resolution-drone
nice -n 12 python -m experiments.argoverse_lidar --input "$root/$av" --out "$root/$av/lidar-surfaces"
nice -n 12 python -m experiments.sample_video --root "$root" --paths "$av/lidar-surfaces" --width 640 --height 384 --window 4 --overlap 1 --steps 16 --seed 23 --view-reference
```

The first command saves 100 target-view LiDAR images, a `guides.mp4` and a matching guide for each recorded reference photo. The seven cameras color the LiDAR returns. Track poses align the returns from each vehicle across sweeps. The second command generates the drone video from noise with the colored returns as spatial guidance.

![Argoverse 2 measured-LiDAR drone render](previews/argoverse2-lidar-drone.gif)

Measured returns give several parked cars recognizable roofs and rear windows. The diffusion model also turns gaps between LiDAR scan lines into curved road markings.

### Argoverse 2 urban drone for the presentation

```bash
av=experiments/work/06-argoverse-high-resolution-drone
python -m experiments.argoverse_composite --input "$av" \
    --background "$av/640x384_w4_o1_s16_seed23_guide0.6_viewref/diffusion.mp4" \
    --actors "$av/lidar-surfaces/640x384_w4_o1_s16_seed23_viewref/diffusion.mp4" \
    --out "$av/urban-drone-composite.mp4"
```

The two diffusion runs share timestamps and camera poses. A CPU compositing step projects the annotated 3D boxes into the target view and blends the LiDAR-guided render over road users in the photo-guided render. The crosswalks retain recognizable stripes and several parked cars retain recognizable roofs. At the edges, façades, vehicles and markings still stretch. This 100-frame clip plays for 10.0 seconds at 9.98 fps.

![Argoverse 2 urban drone, combining the two generated views](previews/argoverse2-urban-composite.gif)

### Author reproduction: Waymo 049, 3 m left

[Published Waymo 049 clip](https://raw.githubusercontent.com/yunzhiy/project_page_assets/64b5d1aab57ff8f613225d80b808ac3b1f29ef45/street_crafter/waymo_result/049_visualization_caption.mp4) · [Upstream diffusion entry point](https://github.com/zju3dv/street_crafter/blob/9937775ba12f069d363c61ad00ff977900660f9c/render.py#L78) · [Paper, Ours-V and Ours-G](https://openaccess.thecvf.com/content/CVPR2025/papers/Yan_StreetCrafter_Street_View_Synthesis_with_Controllable_Video_Diffusion_Models_CVPR_2025_paper.pdf)

The first 24 recorded frames in the website clip match scene 049 front-camera frames 100–123. The shifted view is consistent with the authors’ 3 m left trajectory. The website labels this panel **Ours-G** (per-scene distilled Gaussian rendering). This experiment runs **Ours-V** (the released controllable video diffusion checkpoint) using the same segment.

```bash
conda activate streetcrafter
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nice -n 10 python -m experiments.author_waymo_guides --config configs/waymo_val_049.yaml mode diffusion
nice -n 10 python -m experiments.author_waymo_window --width 576 --height 320

work=experiments/work/waymo-049-author-website
curl -fL --retry 2 -o "$work/authors-049.mp4" https://raw.githubusercontent.com/yunzhiy/project_page_assets/64b5d1aab57ff8f613225d80b808ac3b1f29ef45/street_crafter/waymo_result/049_visualization_caption.mp4
echo "557f43112ea90d82f1502316ed60c37f1d164c560e6eafb07f87cf0236d0497f  $work/authors-049.mp4" | sha256sum -c -
python -m experiments.compare_author_waymo "$work/576x320_w24_s50_seed23/diffusion.mp4"
```

The inputs are the Waymo RGB reference at frame 100 and the authors’ rasterized colored LiDAR conditions. The sampler uses 1 reference plus 24 target frames, 50 Euler steps, classifier-free guidance 2.5, seed 23 and noise initialization. The initial 1024×576 implementation exhausted VRAM during denoising on the 4 GiB RTX 3050 Laptop. The native-resolution experiment below uses the original temporal context with layer-wise processing. The smaller run streams weights, places selected U-Net blocks in host RAM between uses, computes the two guidance predictions sequentially and decodes with overlapping two-frame VAE batches. The downloaded website video is read only by the comparison command.

![Local diffusion run on frames 100–123 of Waymo 049](previews/waymo-049-author-reproduction.gif)

**Result.** The local video reproduces the lateral view and forward motion for the first 2.4 seconds. The palm-tree island passes on the left and the lead vehicle remains in the same lane in both videos. Around 1.5 seconds the generated arrow on the median sign differs from the website, and the lead vehicle’s rear and the lane paint look different. The local diffusion run took 13 min 14 s including weight loading and decoding, with 2.86 GiB peak PyTorch allocation. Both MP4s decoded to 24 frames at 10 fps.

- Local generated video: `experiments/outputs/original-pretrained_waymo-049_author-3m-left_576x320/video.mp4`
- Synchronized comparison: `experiments/work/waymo-049-author-website/website-vs-local.mp4`. Website Ours-G is on the left. Local Ours-V is on the right.

### Gaussian reproduction on a 4 GiB RTX 3050 Laptop

From the repository root with the Waymo `049` example scene, the original diffusion checkpoint and COLMAP 3.9 installed:

```bash
conda activate streetcrafter
export CUDA_HOME="$CONDA_PREFIX"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=8.6
# Use a Linux filesystem for the CUDA build; gsplat 1.4 matches StreetCrafter's renderer API.
gsplat_src=$(mktemp -d)
git clone --quiet https://github.com/dendenxu/gsplat.git "$gsplat_src"
git -C "$gsplat_src" checkout --quiet ddf88c6ac3e1890146f3dc0bcfae4b7d36b0e34a
git -C "$gsplat_src" submodule update --init --recursive
python experiments/gsplat_build_headers.py "$gsplat_src"
python -m pip install --no-build-isolation "$gsplat_src"
nice -n 10 bash experiments/run_gaussian_049.sh
```

The local run uses the authors’ dynamic Gaussian model, tracked objects, sky cubemap and training loop. COLMAP uses 51 real front-camera training views from frames 93–193. The four diffusion refreshes supervise one 3 m left trajectory on frames 100–123. Gaussian fitting and video diffusion run in separate processes. The website clip enters only the final comparison.

After 30,000 fitting updates, the reloaded checkpoint reproduced the lead car, median sign and lane layout across all 24 frames. The local road surface is smoother and distant foliage differs. The laptop run used a 576×384 raster with a 576×320 crop, a 256-pixel sky cubemap, 51 observed camera views and one 24-frame novel trajectory. Densification was limited for laptop memory. On the RTX 3050 Laptop the renderer averaged 37.6 ms per frame (26.6 FPS, p95 134.3 ms) over 24 synchronized frames after three warm-ups. This measures rendering an already fitted scene and excludes encoding. The MP4 plays at the source cadence of 10 FPS.

![Local Gaussian render of the 3 m left lane shift](previews/waymo-049-gaussian-reproduction.gif)

```bash
# Render the final checkpoint again.
python -m experiments.gaussian_049 render
# Compare website Ours-G on the left with local Gaussians on the right.
python -m experiments.compare_author_waymo --gaussian experiments/outputs/scene-fitted-gaussian_waymo-049_author-3m-left_576x320/video.mp4
# Open the side-by-side from WSL.
explorer.exe "$(wslpath -w "$PWD/experiments/work/gaussian-waymo-049/website-vs-local-gaussian.mp4")"
```

To render the same fitted checkpoint along two other trajectories, use the following commands. Both cover frames 93–193 at 10 FPS. The higher camera follows the original lane at an extra metre of height and retains the recorded orientation.

```bash
python -m experiments.gaussian_049 render --view 3m-right
python -m experiments.gaussian_049 render --view raised-1m-front
```

Both MP4s contain 101 frames at 576×320 and run for 10.1 s. In the 3 m right view the near curb smears at the beginning and road markings stretch near the intersection. The 1 m raised view keeps the lane markings and lead car clearer across the shot.

### Diffusion only at the authors’ 1024×576 resolution

```bash
conda activate streetcrafter
nice -n 10 bash experiments/run_native_waymo_049.sh

# Compare the native video with the published Ours-G clip downloaded above.
python -m experiments.compare_author_waymo \
    experiments/outputs/original-pretrained_waymo-049_author-3m-left_1024x576/video.mp4 \
    --output experiments/work/waymo-049-native-diffusion/website-gaussian-vs-native-diffusion.mp4
```

The target is the 3 m left lane shift on Waymo 049, frames 100–123. The high-resolution mixed checkpoint uses one front-camera reference and 24 target frames. Input guides use the upstream camera resize, LiDAR renderer and bottom crop. The video latent is 25×4×72×128, with 50 Euler steps, classifier-free guidance 2.5, seed 23 and 10 FPS. The two 14-frame VAE decode windows share three frames. Per-step latents in `experiments/work/waymo-049-native-diffusion` allow interrupted inference to resume.

The output contains 24 PNGs and a 2.4 s MP4 at 1024×576. Across frames 100–123 the lead car, palm-tree island and lateral motion stay recognizable. The close median sign at frame 116 has a deformed arrow compared with the published Gaussian clip. This clip works as a presentation example of diffusion-only lane synthesis.

On the 4 GiB RTX 3050 Laptop, 50 denoising steps took 64 min 34 s (77.5 s per step). The successful full-resolution decoding and export took about 59 min. Wall time from LiDAR preparation to MP4 was 2 h 22 min, including the decoder restart and time spent rendering the two Gaussian views. That is 0.0028 output frames/s for this run, including host and disk transfers. The MP4 plays at 10 FPS.

![Diffusion-only 3 m left shift at native resolution](previews/waymo-049-native-diffusion.gif)
