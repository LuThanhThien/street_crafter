"""Reproject Waymo photos into StreetCrafter target cameras using static LiDAR geometry."""
import argparse
import itertools
import json
from functools import lru_cache, partial
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from plyfile import PlyData

from data_processor.waymo_processor.waymo_helpers import load_calibration, load_ego_poses, load_track


def project(points, K, distortion=None):
    z = points[..., 2]
    x = (points[..., 0] / z.clip(0.1)).clip(-2, 2)
    y = (points[..., 1] / z.clip(0.1)).clip(-2, 2)
    if distortion is not None:
        k1, k2, p1, p2, k3 = distortion
        r = (x*x + y*y).clip(0, 2)
        radial = 1 + r * (k1 + r * (k2 + r * k3))
        x, y = (x*radial + 2*p1*x*y + p2*(r+2*x*x),
                y*radial + p1*(r+2*y*y) + 2*p2*x*y)
    return (x*K[0, 0] + K[0, 2]).astype('f'), (y*K[1, 1] + K[1, 2]).astype('f'), z


def scene_depth(cloud, pose, K, size):
    # Z-buffer at half resolution makes small gaps between scanned points less influential.
    w, h = size
    near = (abs(cloud[:, 0] - pose[0, 3]) < 90) & (abs(cloud[:, 1] - pose[1, 3]) < 90)
    cam = (cloud[near] - pose[:3, 3]) @ pose[:3, :3]
    x, y, z = project(cam, K)
    xi, yi = np.rint(x/2).astype(int), np.rint(y/2).astype(int)
    keep = (z > 1) & (xi >= 0) & (yi >= 0) & (xi < w//2) & (yi < h//2)
    buf = np.zeros((h//2, w//2), 'f')
    np.maximum.at(buf, (yi[keep], xi[keep]), 1/z[keep])
    buf = np.where(buf > 0, buf, cv2.dilate(buf, np.ones((3, 3), 'B')))
    return cv2.resize(buf, size, interpolation=cv2.INTER_NEAREST)


def actor_depth(boxes, ego, pose, K, rays):
    # Intersect camera rays with tracked boxes at this timestamp. Nearby cameras can then
    # supply textures for the vehicle surfaces missing from the static scene cloud.
    h, w = rays.shape[:2]
    depth = np.full((h, w), np.inf, 'f')
    signs = np.array(list(itertools.product([-0.5, 0.5], repeat=3)))
    for track in boxes.values():
        box = track["lidar_box"]
        dims = np.array([box["length"], box["width"], box["height"]], 'f')
        c, s = np.cos(box['heading']), np.sin(box['heading'])
        axes = ego[:3, :3] @ np.array([[c,-s,0],[s,c,0],[0,0,1]], 'f')
        center = ego[:3,:3] @ np.array([box['center_x'],box['center_y'],box['center_z']]) + ego[:3,3]
        corners = (signs * dims) @ axes.T + center
        x,y,z = project((corners-pose[:3,3]) @ pose[:3,:3], K)
        if z.max() <= 0.5:
            continue
        x0,x1 = max(0,int(np.floor(x.min()))), min(w,int(np.ceil(x.max()))+1)
        y0,y1 = max(0,int(np.floor(y.min()))), min(h,int(np.ceil(y.max()))+1)
        if x0 >= x1 or y0 >= y1:
            continue
        origin = (pose[:3,3]-center) @ axes
        direction = rays[y0:y1,x0:x1] @ axes
        direction = np.where(abs(direction)<1e-7,1e-7,direction)
        t1, t2 = (-dims/2-origin)/direction, (dims/2-origin)/direction
        entry = np.minimum(t1,t2).max(-1)
        exit_ = np.maximum(t1,t2).min(-1)
        hit = np.where((entry>0.5) & (exit_>entry), entry, np.inf)
        patch = depth[y0:y1,x0:x1]
        np.minimum(patch, hit, out=patch)
    return depth


@lru_cache(maxsize=20)
def source_image(scene, frame, camera):
    filename = f'{frame:06d}_{camera}'
    image = cv2.imread(str(scene / 'images' / (filename+'.png')), cv2.IMREAD_REDUCED_COLOR_2)
    size = (image.shape[1], image.shape[0])
    def mask(folder):
        return cv2.resize(cv2.imread(str(scene / folder / (filename+'.png')), 0), size,
                          interpolation=cv2.INTER_NEAREST)
    with np.load(scene / 'lidar/depth' / (filename+'.npz')) as source:
        y, x = np.nonzero(source['mask'])
        depth = np.full(((size[1]*2+15)//16, (size[0]*2+15)//16), 200, 'f')
        np.minimum.at(depth, (y//16, x//16), source['value'])
    return image, mask('sky_mask'), mask('dynamic_mask'), depth


def photograph(read_source, size, pose, K, dist, world, rays, target, original, moving, distant, dt):
    src = (world - pose[:3, 3]) @ pose[:3, :3]
    # Distant/sky pixels use pure rotation.
    src[distant] = rays[distant] @ pose[:3, :3]
    x, y, z = project(src, K, dist)
    visible = (z > .05) & (x > 1) & (x < size[0]-2) & (y > 1) & (y < size[1]-2)
    if not visible.any():
        return None
    image, sky, dynamic, depth = read_source()
    sample = cv2.remap(image, x, y, cv2.INTER_LINEAR)
    is_sky = np.zeros_like(visible) if sky is None else cv2.remap(sky, x, y, cv2.INTER_NEAREST) > 127
    is_moving = np.zeros_like(visible) if dynamic is None else cv2.remap(dynamic, x, y, cv2.INTER_NEAREST) > 127
    src_depth = cv2.remap(depth, x/8, y/8, cv2.INTER_NEAREST)
    visible &= distant | ((~is_sky) & (z < src_depth * 1.05 + 1.0))
    visible &= ~is_moving if dt else ~(is_moving & ~moving)
    if dt:
        visible &= ~moving
    # Prefer centrally observed surfaces and nearby viewpoints. Penalize color discontinuities
    # where the static depth buffer spans an occlusion boundary.
    central = np.minimum(np.minimum(x, image.shape[1]-1-x), np.minimum(y, image.shape[0]-1-y))
    edge = np.clip(central / 40, 0, 1)
    direction = src[..., 2] / np.maximum(np.linalg.norm(src, axis=-1), .1)
    diff = np.linalg.norm(original.astype('f') - sample.astype('f'), axis=-1)
    confidence = np.where((original.max(-1) > 30) & ~distant, 1/(1+(diff/85)**2), 1)
    baseline = np.linalg.norm(pose[:3, 3] - target[:3, 3])
    weight = visible * edge * direction.clip(0, 1)**4 * confidence / (2 + baseline)
    weight[distant] /= 1 + abs(dt)
    return sample, weight.astype('f')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='folder with guides/ and camera.json')
    parser.add_argument('--out', type=Path, required=True, help='new output root')
    parser.add_argument('--folder', help='output folder name (defaults to the input folder name)')
    parser.add_argument('--cameras', nargs='+', type=int, default=[0, 1, 2, 3, 4], choices=range(5))
    parser.add_argument('--frame-offsets', nargs='+', type=int, default=[0, -8, -16, 8],
                        help='source frame offsets; earlier views can reveal the road behind the ego')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    meta = json.loads((args.input / 'camera.json').read_text())
    scene = Path(meta['scene'])
    egos, cam_egos = load_ego_poses(scene)
    extrinsics, intrinsics = load_calibration(scene)
    distortion = [np.loadtxt(scene/f'intrinsics/{c}.txt')[4:9] for c in range(5)]
    tracks, _, _ = load_track(scene)
    p = PlyData.read(scene/'lidar/background/full.ply')['vertex']
    cloud = np.column_stack([p[k] for k in 'xyz']).astype('f')
    size = (args.width, 2 * round(args.width * meta['size'][1] / meta['size'][0] / 2))
    K = np.asarray(meta['K'], 'f')
    K[0] *= size[0]/meta['size'][0]
    K[1] *= size[1]/meta['size'][1]
    yy, xx = np.indices(size[::-1], dtype='f')
    local = np.stack(((xx-K[0, 2])/K[0, 0], (yy-K[1, 2])/K[1, 1], np.ones_like(xx)), axis=-1)
    out = args.out / (args.folder or args.input.name)
    (out/'guides').mkdir(parents=True, exist_ok=True)
    frames = meta['frames'][:args.limit]
    references = {}
    with imageio.get_writer(str(out/'guides.mp4'), fps=meta['fps'], codec='libx264',
                            macro_block_size=1, ffmpeg_params=['-threads','1']) as writer:
        for index, frame in enumerate(frames):
            pose = np.asarray(meta['c2w'][index], 'f')
            ego = egos[frame].astype('f')
            # Pick an observed RGB reference facing the virtual camera's viewing direction.
            ref_cam = max(args.cameras, key=lambda c: pose[:3,2] @ (cam_egos[c,frame] @ extrinsics[c])[:3,2])
            ref_stem = f'{frame:06d}_{ref_cam}.png'
            references[str(frame)] = {'image': 'images/' + ref_stem, 'camera': int(ref_cam)}
            ref_guide = 'lidar/color_render/' + ref_stem
            if (scene/ref_guide).is_file():
                references[str(frame)]['guide'] = ref_guide
            rays = local @ pose[:3, :3].T
            invdepth = scene_depth(cloud, pose, K, size)
            depth = 1 / np.maximum(invdepth, 1/180)
            normal = ego[:3, 2]
            denom = rays @ normal
            ground = ((ego[:3, 3] - pose[:3, 3]) @ normal + .025) / np.minimum(denom, -.001)
            world = pose[:3, 3] + rays * depth[..., None]
            height = (world-ego[:3, 3]) @ normal
            lateral = (world-ego[:3, 3]) @ ego[:3, 1]
            ground_ok = (denom < -.08) & (abs(height) < .25) & (abs(lateral) < 7) & (ground < 40)
            depth[ground_ok] = ground[ground_ok]
            world = pose[:3, 3] + rays * depth[..., None]
            actors = actor_depth(tracks[f'{frame:06d}'], ego, pose, K, rays)
            moving = actors < depth + 1
            world[moving] = pose[:3,3] + rays[moving] * actors[moving,None]
            original = cv2.resize(cv2.imread(str(args.input/'guides'/f'{frame:06d}.png')), size)
            distant = (invdepth < .006) & (denom > -.04) & ~moving
            accum = np.zeros_like(original, 'f')
            total = np.zeros(size[::-1], 'f')
            # Offsets are in capture frames. Older observations see the road beneath the ego car.
            for t in sorted({max(0,min(len(egos)-1,frame+dt)) for dt in args.frame_offsets}):
                for cam in args.cameras:
                    P = (cam_egos[cam,t] @ extrinsics[cam]).astype('f')
                    k = (intrinsics[cam]*.5).astype('f')
                    result = photograph(partial(source_image, scene, t, cam), (960, 640 if cam < 3 else 443),
                                        P,k,distortion[cam],world,rays,pose,
                                        original,moving,distant,t-frame)
                    if result is not None:
                        sample, weights = result
                        accum += sample * weights[...,None]
                        total += weights
            # Keep native LiDAR color where no camera sees the reconstructed surface.
            mix = (total/.018).clip(0,1)[...,None]
            image = (accum / np.maximum(total[...,None], 1e-7) * mix + original * (1-mix)).clip(0,255).astype('B')
            if not cv2.imwrite(str(out/'guides'/f'{frame:06d}.png'), image):
                raise IOError('could not save photographic guide')
            writer.append_data(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            if index % 20 == 0:
                print(f'{args.input.name} {index+1}/{len(frames)} frames',flush=True)
    meta.update(frames=frames, c2w=meta['c2w'][:len(frames)], size=size, K=K.tolist(),
                source_cameras=args.cameras, source_frame_offsets=args.frame_offsets, recorded_references=references)
    if 'timestamps' in meta:
        meta['timestamps'] = meta['timestamps'][:len(frames)]
    (out/'camera.json').write_text(json.dumps(meta))


if __name__ == '__main__':
    main()
