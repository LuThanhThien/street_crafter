"""Complete distant scenery and small LiDAR holes with calibrated Waymo photographs."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from data_processor.waymo_processor.waymo_helpers import load_calibration, load_ego_poses
from experiments.reproject_photos import project


@lru_cache(maxsize=12)
def read_photo(scene, frame, camera):
    image = cv2.imread(str(scene / 'images' / f'{frame:06d}_{camera}.png'), cv2.IMREAD_REDUCED_COLOR_2)
    if image is None:
        raise FileNotFoundError(f'Missing Waymo camera {camera}, frame {frame}')
    return image


def complete(image, rays, pose, ego, frame, cameras, calibration, scene):
    camera_egos, extrinsics, intrinsics, distortions = calibration
    normal = ego[:3, 2]
    vertical = rays @ normal
    horizontal = np.sqrt(np.maximum((rays*rays).sum(-1) - vertical**2, 1e-5))
    depression = -vertical / horizontal
    # Distant buildings use a virtual shell. Downward rays intersect the local road plane.
    height = (pose[:3, 3] - ego[:3, 3]) @ normal
    depth = np.minimum(height / np.maximum(-vertical, 0.001), 160.)
    world = pose[:3, 3] + rays * depth[..., None]
    accum = np.zeros_like(image, dtype='f')
    weights = np.zeros(image.shape[:2], 'f')
    for dt in (0, -12, -24):
        t = max(0, frame + dt)
        for camera in cameras:
            source = (camera_egos[camera, t] @ extrinsics[camera]).astype('f')
            xyz = (world - source[:3, 3]) @ source[:3, :3]
            x, y, z = project(xyz, intrinsics[camera] * .5, distortions[camera])
            height_px = 640 if camera < 3 else 443
            margin = np.minimum(np.minimum(x, 959-x), np.minimum(y, height_px-1-y))
            visible = (z > .5) & (margin > 1)
            if not visible.any():
                continue
            rgb = cv2.remap(read_photo(scene, t, camera), x, y, cv2.INTER_LINEAR)
            center = (z/np.maximum(np.linalg.norm(xyz, axis=-1), 1)).clip(0, 1)
            weight = visible * np.clip(margin/24, 0, 1) * center**6
            if dt:
                weight *= np.where(depression < .15, .015, .25)
            accum += rgb * weight[..., None]
            weights += weight
    panorama = accum / np.maximum(weights[..., None], 1e-8)
    # Where sightlines meet the road beyond about 40 m, direct photos preserve the skyline.
    far = np.clip((.16-depression) / .09, 0, 1)
    missing = (image.max(-1) < 19).astype('B')
    missing = cv2.dilate(missing, np.ones((3, 3), 'B'))
    alpha = np.maximum(far, cv2.GaussianBlur(missing.astype('f'), (3,3), .7))
    alpha *= np.clip(weights/.002, 0, 1)
    output = np.clip(panorama*alpha[..., None]+image*(1-alpha[..., None]),0,255).astype('B')
    residual = (output.max(-1) < 14).astype('B')
    if residual.any():
        output = cv2.inpaint(output, residual, 3, cv2.INPAINT_TELEA)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    meta = json.loads((args.input/'camera.json').read_text())
    scene = Path(meta['scene'])
    egos, camera_egos = load_ego_poses(scene)
    extrinsics, intrinsics = load_calibration(scene)
    distortions = [np.loadtxt(scene/f'intrinsics/{c}.txt')[4:9] for c in range(5)]
    calibration = camera_egos, extrinsics, intrinsics, distortions
    w,h = meta['size']
    k = np.array(meta['K'], 'f')
    yy,xx = np.indices((h,w), dtype='f')
    local = np.stack(((xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1], np.ones_like(xx)), axis=-1)
    dst = args.out/'guides'
    dst.mkdir(exist_ok=True,parents=True)
    with imageio.get_writer(str(args.out/'guides.mp4'), fps=meta['fps'],codec='libx264',
                            macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
        for index,frame in enumerate(meta['frames']):
            source = cv2.imread(str(args.input/'guides'/f'{frame:06d}.png'))
            pose = np.array(meta['c2w'][index], 'f')
            image = complete(source,local@pose[:3,:3].T,pose,egos[frame].astype('f'),frame,
                             meta['source_cameras'],calibration,scene)
            if not cv2.imwrite(str(dst/f'{frame:06d}.png'),image):
                raise IOError('Could not save corrected guide')
            writer.append_data(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            if index%20==0:
                print(f'Filled distant scene {index+1}/{len(meta["frames"])}',flush=True)
    meta['far_field']='Calibrated photos projected onto a 160 m shell and local road plane'
    (args.out/'camera.json').write_text(json.dumps(meta))


if __name__=='__main__':
    main()
