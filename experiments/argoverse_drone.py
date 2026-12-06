"""Build high-resolution fixed-drone guidance from one public AV2 Sensor validation clip."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from itertools import product
import json
from pathlib import Path
import time
from threading import local
from xml.etree import ElementTree

import cv2
import imageio.v2 as imageio
import numpy as np
import pyarrow.feather as feather
import requests
from scipy.spatial.transform import Rotation

from experiments.reproject_photos import actor_depth, photograph, project, scene_depth

BUCKET = "https://argoverse.s3.amazonaws.com"
CAMERAS = ("ring_front_center", "ring_front_left", "ring_front_right", "ring_side_left",
           "ring_side_right", "ring_rear_left", "ring_rear_right")
DEFAULT_LOG = "04994d08-156c-3018-9717-ba0e29be8153"
DOWNLOAD_WORKER = local()


def list_timestamps(prefix, extension):
    # One AV2 sensor log has fewer than 1000 timestamps per sensor.
    response = requests.get(BUCKET, params={"list-type": 2, "prefix": prefix + "/"}, timeout=30)
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    if root.findtext("{*}IsTruncated") == "true":
        raise ValueError(f"unexpected truncated sensor listing: {prefix}")
    return np.array(sorted(int(Path(k.text).stem) for k in root.findall(".//{*}Key")
                           if k.text.endswith(extension)), dtype=np.int64)


def nearest(times, query):
    pos = np.searchsorted(times, query).clip(1, len(times)-1)
    return np.where(query-times[pos-1] < times[pos]-query, times[pos-1], times[pos])


def download(dest, prefix, name):
    path = dest / name
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(DOWNLOAD_WORKER, "session"):
        DOWNLOAD_WORKER.session = requests.Session()
    for attempt in range(4):
        try:
            with DOWNLOAD_WORKER.session.get(f"{BUCKET}/{prefix}/{name}", stream=True, timeout=(15, 60)) as reply:
                reply.raise_for_status()
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as f:
                    for block in reply.iter_content(256*1024):
                        f.write(block)
                if int(reply.headers.get("Content-Length", tmp.stat().st_size)) != tmp.stat().st_size:
                    raise IOError(f"incomplete download: {name}")
                tmp.replace(path)
            return
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def fetch(args):
    folder = args.out / "input" / args.log
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f"datasets/av2/sensor/val/{args.log}"
    timeline = list_timestamps(prefix+"/sensors/lidar", ".feather")
    if args.start < 0 or args.count < 2 or args.start+args.count > len(timeline):
        raise ValueError("requested clip exceeds the log timeline")
    start = max(0, args.start-18)
    stop = min(len(timeline), args.start+args.count+8)
    stamps = timeline[start:stop]
    files = ["calibration/intrinsics.feather", "calibration/egovehicle_SE3_sensor.feather",
             "city_SE3_egovehicle.feather", "annotations.feather"]
    files += [f"sensors/lidar/{t}.feather" for t in stamps]
    images = {}
    for cam in CAMERAS:
        times = list_timestamps(f"{prefix}/sensors/cameras/{cam}", ".jpg")
        chosen = nearest(times, stamps)
        if np.max(abs(chosen-stamps)) > 60_000_000:
            raise ValueError(f"camera timestamp mismatch: {cam}")
        images[cam] = chosen.tolist()
        files += [f"sensors/cameras/{cam}/{t}.jpg" for t in sorted(set(chosen))]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for index, _ in enumerate(workers.map(partial(download, folder, prefix), files)):
            if index % 100 == 0:
                print(f"Fetched {index+1}/{len(files)} files",flush=True)
    return folder, stamps, np.arange(args.start-start, args.start-start+args.count), images


def matrix(row):
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_quat([row[k] for k in ("qx","qy","qz","qw")]).as_matrix()
    pose[:3,3] = [row[k] for k in ("tx_m","ty_m","tz_m")]
    return pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=DEFAULT_LOG)
    parser.add_argument("--start", type=int, default=22, help="index of the first 10 Hz LiDAR sweep")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height-m", type=float, default=6., help="height above the local road in meters")
    parser.add_argument("--radius-m", type=float, default=9., help="horizontal distance behind ego")
    parser.add_argument("--look-ahead-m", type=float, default=5., help="aim point ahead of ego")
    parser.add_argument("--out", type=Path, default=Path("experiments/work/06-argoverse-high-resolution-drone"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder, stamps, output_indices, images = fetch(args)
    rows = feather.read_table(folder/"city_SE3_egovehicle.feather").to_pylist()
    poses = {r["timestamp_ns"]:matrix(r) for r in rows}
    times = np.array(sorted(poses), dtype=np.int64)
    center = poses[int(nearest(times, stamps[0]))][:3,3].copy()
    for pose in poses.values():
        pose[:3,3] -= center
    def ego(t):
        return poses[int(nearest(times,t))].astype('f')
    calib = {r["sensor_name"]:r for r in feather.read_table(folder/"calibration/intrinsics.feather").to_pylist()}
    extr = {r["sensor_name"]:matrix(r) for r in feather.read_table(folder/"calibration/egovehicle_SE3_sensor.feather").to_pylist()}
    Kcam, sizes, Pcam = {}, {}, {}
    for cam in CAMERAS:
        r = calib[cam]
        width, height = (r["width_px"]+1)//2, (r["height_px"]+1)//2
        # These fixed strips contain the source vehicle's hood or trunk in this log.
        # Keep those pixels out of the virtual road, retaining the full input calibration.
        usable = .86 if cam == "ring_front_center" else .80 if cam.startswith("ring_rear") else 1.
        sizes[cam] = width, round(height*usable)
        Kcam[cam] = np.array([[r["fx_px"]/2,0,r["cx_px"]/2],[0,r["fy_px"]/2,r["cy_px"]/2],[0,0,1]],'f')
        Pcam[cam] = [(ego(ts)@extr[cam]).astype('f') for ts in images[cam]]
    boxes = {int(t):{} for t in stamps}
    for a in feather.read_table(folder/"annotations.feather").to_pylist():
        t=a["timestamp_ns"]
        if t in boxes:
            pose=matrix(a)
            boxes[t][a["track_uuid"]]={"lidar_box":dict(center_x=a["tx_m"], center_y=a["ty_m"],
                center_z=a["tz_m"], heading=np.arctan2(pose[1,0],pose[0,0]), length=a["length_m"],
                width=a["width_m"], height=a["height_m"])}

    @lru_cache(maxsize=8)
    def scan(index):
        tab=feather.read_table(folder/f"sensors/lidar/{stamps[index]}.feather",columns=list("xyz"))
        return np.column_stack([tab[k].to_numpy() for k in "xyz"]).astype('f')

    def exclude_boxes(points, tracks):
        static = np.ones(len(points), bool)
        for track in tracks.values():
            box=track["lidar_box"]
            delta=points-np.array([box[k] for k in ("center_x","center_y","center_z")],'f')
            c,s=np.cos(box['heading']), np.sin(box['heading'])
            hit=(abs(delta[:,0]*c+delta[:,1]*s)<box['length']/2+.1)
            hit &= (abs(-delta[:,0]*s+delta[:,1]*c)<box['width']/2+.1) & (abs(delta[:,2])<box['height']/2+.1)
            static[hit]=False
        return static

    # A bounded set of static sweeps covers disoccluded road behind the recording vehicle.
    cloud=[]
    for index in range(0,len(stamps),3):
        pts=scan(index)[::2]
        pts=pts[exclude_boxes(pts,boxes[stamps[index]])]
        p=ego(stamps[index])
        cloud.append(pts@p[:3,:3].T+p[:3,3])
    cloud=np.concatenate(cloud)
    size=(args.width, 2*round(args.width*9/16/2))
    fx=size[0]/(2*np.tan(np.deg2rad(82/2)))
    K=np.array([[fx,0,size[0]/2],[0,fx,size[1]/2],[0,0,1]],'f')
    yy,xx=np.indices(size[::-1],dtype='f')
    rays_cam=np.stack(((xx-K[0,2])/fx,(yy-K[1,2])/fx,np.ones_like(xx)),axis=-1)

    box_signs=np.array(list(product([-.5,.5], repeat=3)),dtype="f")

    @lru_cache(maxsize=18)
    def read_source(i,cam):
        img=cv2.imread(str(folder/f"sensors/cameras/{cam}/{images[cam][i]}.jpg"),cv2.IMREAD_REDUCED_COLOR_2)
        if img is None:
            raise IOError("cannot decode "+cam)
        pp=ego(stamps[i]); cp=Pcam[cam][i]
        points=(scan(i)@pp[:3,:3].T+pp[:3,3]-cp[:3,3])@cp[:3,:3]
        x,y,z=project(points,Kcam[cam])
        h,w=img.shape[:2]; a=(x/8).astype(int); b=(y/8).astype(int)
        dep=np.full(((h+7)//8,(w+7)//8),200,'f')
        valid=(z>0.5)&(x>=0)&(x<w)&(y>=0)&(y<h)
        np.minimum.at(dep,(b[valid],a[valid]),z[valid])
        dynamic=np.zeros((h,w),dtype="B")
        for track in boxes[stamps[i]].values():
            box=track["lidar_box"]
            c,s=np.cos(box["heading"]),np.sin(box["heading"])
            rot=np.array([[c,-s,0],[s,c,0],[0,0,1]],dtype="f")
            dims=np.array([box[k] for k in ("length","width","height")],dtype="f")
            center=np.array([box[k] for k in ("center_x","center_y","center_z")],dtype="f")
            corners=((box_signs*dims)@rot.T+center)@pp[:3,:3].T+pp[:3,3]
            x,y,z=project((corners-cp[:3,3])@cp[:3,:3],Kcam[cam])
            if np.all(z>.3):
                hull=cv2.convexHull(np.rint(np.column_stack((x,y))).astype("i"))
                cv2.fillConvexPoly(dynamic,hull,255)
        return img,None,dynamic,dep

    # Estimate the road height below the moving rig. A short median suppresses
    # isolated measurements from traffic passing through the forward strip.
    road_heights=[]
    for i in range(len(stamps)):
        points=scan(i)
        road=(points[:,0]>4)&(points[:,0]<24)&(abs(points[:,1])<3.5)
        road_heights.append(float(np.quantile(points[road,2],.25)) if road.any() else -1.)

    guides=args.out/"guides"; guides.mkdir(exist_ok=True,parents=True)
    result_poses=[]
    recorded_references={}
    fps=round(1e9/np.median(np.diff(stamps)),2)
    with imageio.get_writer(str(args.out/"guides.mp4"),fps=fps,codec="libx264",macro_block_size=1,
                            ffmpeg_params=["-threads","1"]) as writer:
        for frame,i in enumerate(output_indices):
            pe=ego(stamps[i])
            ground=float(np.median(road_heights[max(0,i-4):i+5]))
            # Chase camera looks slightly ahead so the surrounding street remains visible.
            cp=np.eye(4,dtype='f'); cp[:3,3]=[-args.radius_m,0,ground+args.height_m]
            fwd=np.array([args.radius_m+args.look_ahead_m,0.,1.-args.height_m],'f'); fwd/=np.linalg.norm(fwd)
            right=np.cross(fwd,[0,0,1]); right/=np.linalg.norm(right)
            cp[:3,:3]=np.column_stack((right,np.cross(fwd,right),fwd))
            cp=pe@cp; result_poses.append(cp.tolist()); rays=rays_cam@cp[:3,:3].T
            ref=max(CAMERAS,key=lambda cam:cp[:3,2]@Pcam[cam][i][:3,2])
            recorded_references[str(frame)]={"image":f"sensors/cameras/{ref}/{images[ref][i]}.jpg","camera":ref}
            inv=scene_depth(cloud,cp,K,size)
            depth=1/np.maximum(inv,1/180)
            dz=rays@pe[:3,2]
            plane=((pe[:3,3]-cp[:3,3])@pe[:3,2]+ground)/np.minimum(dz,-.001)
            world=cp[:3,3]+rays*depth[...,None]
            h=(world-pe[:3,3])@pe[:3,2]-ground
            use_ground=(dz<-.12)&(plane<38)&((abs(h)<.3)|(inv==0))
            depth[use_ground]=plane[use_ground]
            actor=actor_depth(boxes[stamps[i]],pe,cp,K,rays)
            moving=actor<depth+.5; depth[moving]=actor[moving]
            distant=(inv<.006)&~use_ground&~moving
            world=cp[:3,3]+rays*depth[...,None]
            zero=np.zeros((*size[::-1],3),'B')
            accum=np.zeros_like(zero,'f'); weights=np.zeros(size[::-1],'f')
            for j in sorted({int(np.clip(i+dt,0,len(stamps)-1)) for dt in (0,-8,-16,8)}):
                for cam in CAMERAS:
                    result=photograph(partial(read_source,j,cam),sizes[cam],Pcam[cam][j],Kcam[cam],None,
                                      world,rays,cp,zero,moving,distant,j-i)
                    if result is not None:
                        sample,wt=result
                        accum+=sample*wt[...,None]; weights+=wt
            image=(accum/np.maximum(weights[...,None],1e-8)).clip(0,255).astype('B')
            empty=(weights==0).astype('B')
            if empty.any():
                image=cv2.inpaint(image,empty,3,cv2.INPAINT_TELEA)
            if not cv2.imwrite(str(guides/f"{frame:06d}.png"),image):
                raise IOError("could not save AV2 guide")
            writer.append_data(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            if frame%10==0:
                print(f"Rendered high-resolution guide {frame+1}/{len(output_indices)}",flush=True)
    (args.out/"camera.json").write_text(json.dumps(dict(scene=str(folder),dataset="Argoverse 2 Sensor",
        log=args.log,frames=list(range(len(output_indices))),timestamp_ns=stamps[output_indices].tolist(),
        fps=fps,K=K.tolist(),c2w=result_poses,source_cameras=CAMERAS,size=size,
        height_m=args.height_m,radius_m=args.radius_m,look_ahead_m=args.look_ahead_m,
        recorded_references=recorded_references,reference_crop="center")))


if __name__=="__main__":
    main()
