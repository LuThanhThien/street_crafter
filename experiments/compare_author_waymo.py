"""Align the local diffusion window with the Ours-G panel of the authors' 049 video."""
import argparse
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("--gaussian", action="store_true", help="compare a locally fitted Gaussian checkpoint")
    parser.add_argument("--output", type=Path, help="save just the side-by-side MP4 to this path")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    work = Path("experiments/work/waymo-049-author-website")
    website = cv2.VideoCapture(str(work / "authors-049.mp4"))
    local = cv2.VideoCapture(str(args.local))
    w, h = int(local.get(3)), int(local.get(4))
    assert int(website.get(3)) == 3408 and int(website.get(4)) == 1072
    assert int(local.get(7)) == 24 and website.get(5) == local.get(5) == 10
    preview = []
    out = (Path("experiments/work/gaussian-waymo-049/website-vs-local-gaussian.mp4")
           if args.gaussian else work / "website-vs-local.mp4")
    if args.output:
        out = args.output
        out.parent.mkdir(parents=True, exist_ok=True)
    right_label = "Laptop | fitted Gaussians" if args.gaussian else "Laptop | Ours-V"
    with imageio.get_writer(str(out), fps=10, macro_block_size=1, ffmpeg_params=["-threads","1","-crf","17"]) as writer:
        for index in range(24):
            ok_a, published = website.read()
            ok_b, generated = local.read()
            if not (ok_a and ok_b):
                raise IOError(f"truncated video at frame {index}")
            # Right panel begins at column 1804. Match the bottom crop used for diffusion.
            panel = published[:, 1804:]
            crop_h = round(panel.shape[1] * h / w)
            panel = cv2.resize(panel[-crop_h:], (w, h), interpolation=cv2.INTER_AREA)
            header = np.full((38, 2*w, 3), 24, np.uint8)
            for x, label in ((8, "Website | Ours-G"), (w+8, right_label)):
                cv2.putText(header, label, (x, 26), cv2.FONT_HERSHEY_SIMPLEX, .72, (245,245,245), 1, cv2.LINE_AA)
            pair = np.vstack([header, np.hstack([panel, generated])])
            writer.append_data(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB))
            if not args.output:
                rgb = cv2.cvtColor(cv2.resize(generated, (320, round(h*320/w)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                preview.append(Image.fromarray(rgb))
    website.release()
    local.release()
    if preview:
        gif = "waymo-049-gaussian-reproduction.gif" if args.gaussian else "waymo-049-author-reproduction.gif"
        preview[0].save(Path("experiments/previews") / gif, save_all=True,
                        append_images=preview[1:], duration=100, loop=0, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
