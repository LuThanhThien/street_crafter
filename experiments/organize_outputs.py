"""Put each completed, documented experiment in its own checkpoint-labeled output folder."""
import argparse
import errno
import filecmp
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


EXPERIMENTS = Path(__file__).resolve().parent
WORK = EXPERIMENTS / "work"
OUTPUTS = EXPERIMENTS / "outputs"


def catalog():
    pilot = Path("01-front-camera-left-lane-pilot")
    drone = Path("04-five-camera-fixed-drone")
    intersection = drone / "high-angle/intersection-pilot"
    city = Path("06-argoverse-high-resolution-drone")
    results = {}

    for size, settings in (("448x256", "w9_o3"), ("640x384", "w4_o1")):
        for label, suffix in (("original-pretrained", ""), ("waymo-multicamera", "_vista_condition_multi_cameras")):
            run = f"{size}_{settings}_s16_seed23{suffix}_first18"
            results[pilot / run / "diffusion.mp4"] = f"{label}_waymo-049_left-lane-pilot_{size}"

    for group, run, shot in (
        ("02-front-camera-fixed-left-lane", "448x256_w9_o3_s16_seed23_guide0.5_rgb", "waymo-049_fixed-left-lane"),
        ("03-front-camera-lane-change", "448x256_w9_o3_s16_seed23_guide0.5_rgb", "waymo-049_gradual-left-lane-change"),
        (drone, "512x320_w7_o2_s16_seed23_guide0.45", "waymo-049_fixed-drone-photo-guide"),
        (drone / "filled-camera-guides", "512x320_w7_o2_s16_seed23_guide0.6", "waymo-049_fixed-drone-filled-background"),
        (drone / "rgbd-guides", "512x320_w7_o2_s16_seed23_guide0.78", "waymo-049_fixed-drone-rgbd"),
        (intersection, "512x320_w7_o2_s16_seed23_guide0.6", "waymo-049_high-angle-pilot-guide-reference"),
        (intersection, "512x320_w7_o2_s16_seed23_guide0.6_rgb", "waymo-049_high-angle-pilot-rgb-reference"),
        (drone / "oblique-follow", "512x320_w7_o2_s16_seed23_guide0.6_rgb", "waymo-049_fixed-drone-oblique-follow"),
        ("05-five-camera-360-orbit", "512x320_w7_o2_s16_seed23_guide0.6_viewref", "waymo-049_360-orbit"),
        (city, "640x384_w4_o1_s16_seed23_guide0.6_viewref", "argoverse2_urban-drone-photo-guide"),
        (city / "lidar-surfaces", "640x384_w4_o1_s16_seed23_viewref", "argoverse2_urban-drone-lidar-guide"),
    ):
        size = run.split("_", 1)[0]
        results[Path(group) / run / "diffusion.mp4"] = f"original-pretrained_{shot}_{size}"

    results[city / "urban-drone-composite.mp4"] = "original-pretrained_argoverse2_urban-drone-composite_640x384"
    results[drone / "oblique-follow/lidar-only/guides.mp4"] = "lidar-only_waymo-049_fixed-drone-oblique-follow_512x288"
    results[pilot / "checkpoint-comparison-640.mp4"] = "checkpoint-comparison_waymo-049_left-lane-pilot_640x384-per-view"
    results[Path("waymo-049-author-website/576x320_w24_s50_seed23/diffusion.mp4")] = (
        "original-pretrained_waymo-049_author-3m-left_576x320"
    )
    return results


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (source.samefile(destination) or filecmp.cmp(source, destination, shallow=False)):
        return
    # A hard link also works in Windows Explorer. Replace it atomically when a run is repeated.
    with TemporaryDirectory(dir=destination.parent) as staging:
        temp = Path(staging) / "video.mp4"
        try:
            os.link(source, temp)
        except OSError as error:
            if error.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
                raise
            shutil.copy2(source, temp)
        os.replace(temp, destination)


def publish_result(source, checkpoint=None):
    source = source.resolve()
    if not source.is_relative_to(WORK):
        return
    relative = source.relative_to(WORK)
    if relative.parts[0] == "archive":
        return
    name = catalog().get(relative)
    if not name and checkpoint is not None:
        label = {
            "vista_condition_high_res_mix_v2": "original-pretrained",
            "vista_condition_multi_cameras": "waymo-multicamera",
        }.get(checkpoint.stem, checkpoint.stem)
        # Keep sampler settings on additional trials so different seeds and step counts stay separate.
        view = "--".join(relative.parts[:-2])
        settings = relative.parent.name.replace("_" + checkpoint.stem, "")
        name = f"{label}_{view}_{settings}"
    if name:
        publish(source, OUTPUTS / name / "video.mp4")


def migrate():
    # Keep the legacy tree intact so the inference cache can still be resumed.
    old_pilot = OUTPUTS / "01-front-camera-left-lane-pilot"
    if old_pilot.exists():
        if WORK.exists():
            raise FileExistsError(f"Both the old output tree and {WORK} exist. Keep both and inspect before merging.")
        OUTPUTS.rename(WORK)
    if not WORK.is_dir():
        raise FileNotFoundError("Could not find the previous experiment tree")

    city = WORK / "06-argoverse-high-resolution-drone"
    for path in (city / "camera.json", city / "lidar-surfaces/camera.json"):
        if path.is_file():
            metadata = json.loads(path.read_text())
            old_prefix = "experiments/outputs/"
            if metadata["scene"].startswith(old_prefix):
                metadata["scene"] = "experiments/work/" + metadata["scene"][len(old_prefix):]
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(metadata))
                tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migrate", action="store_true", help="move the previous numbered output folders to work first")
    args = parser.parse_args()
    if args.migrate:
        migrate()
    count = 0
    for source, name in catalog().items():
        if (WORK / source).is_file():
            publish(WORK / source, OUTPUTS / name / "video.mp4")
            count += 1
    print(f"{count} completed experiments in {OUTPUTS}")


if __name__ == "__main__":
    main()
