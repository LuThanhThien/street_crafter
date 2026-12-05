"""Build target-view RGB guides by projecting camera pixels with LiDAR-derived depth."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from data_processor.waymo_processor.waymo_helpers import load_calibration, load_ego_poses
from experiments.reproject_photos import project


def nearest_pixel(mask):
    distance, labels = cv2.distanceTransformWithLabels(
        (~mask).astype('B'), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    return distance, labels-1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Waymo target guides and camera metadata')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--frame-offsets',nargs='+',type=int,default=[0,-12,-24,8])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    meta=json.loads((args.input/'camera.json').read_text())
    scene=Path(meta['scene'])
    egos,cam_egos=load_ego_poses(scene)
    extr,intr=load_calibration(scene)
    cams=meta['source_cameras']
    K=np.asarray(meta['K'],'f')
    w,h=meta['size']
    dist={c:np.loadtxt(scene/f'intrinsics/{c}.txt')[4:9].astype('f') for c in cams}
    ks={c:(intr[c]/4).astype('f') for c in cams}
    for k in ks.values():
        k[2,2]=1
    directions={}
    for c in cams:
        height=320 if c<3 else 222
        yy,xx=np.indices((height,480),dtype='f')
        uv=np.stack([xx,yy],-1).reshape(-1,1,2)
        normalized=cv2.undistortPoints(uv,ks[c],dist[c]).reshape(height,480,2)
        directions[c]=np.dstack((normalized,np.ones_like(xx)))
    yy,xx=np.indices((h,w),dtype='f')
    target_rays=np.stack(((xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)),axis=-1)

    @lru_cache(maxsize=12)
    def source(t,c):
        stem=f'{t:06d}_{c}'
        rgb=cv2.imread(str(scene/'images'/(stem+'.png')),cv2.IMREAD_REDUCED_COLOR_4)
        sh=rgb.shape[:2]
        def mask(name):
            img=cv2.imread(str(scene/name/(stem+'.png')),cv2.IMREAD_GRAYSCALE)
            return cv2.resize(img,sh[::-1],interpolation=cv2.INTER_NEAREST)>127
        sky=mask('sky_mask')
        dynamic=mask('dynamic_mask')
        with np.load(scene/'lidar/depth'/(stem+'.npz')) as f:
            y,x=np.where(f['mask'])
            depth=np.full(sh,np.inf,'f')
            np.minimum.at(depth,(y//4,x//4),f['value'])
        valid=np.isfinite(depth)
        distance,labels=nearest_pixel(valid)
        dense=depth[valid][labels]
        inverse=cv2.bilateralFilter(1/np.maximum(dense,.1),5,.012,2)
        dense=1/np.maximum(inverse,1/200)
        cp=(cam_egos[c,t]@extr[c]).astype('f')
        rays=directions[c]@cp[:3,:3].T
        normal=egos[t,:3,2].astype('f')
        plane=((egos[t,:3,3]-cp[:3,3])@normal+.025)/np.minimum(rays@normal,-.001)
        road=(rays@normal<-.07)&~dynamic&((abs(plane-dense)<.45)|((distance>5)&(plane<10)))
        dense[road]=plane[road]
        keep=~sky & (dense>1)&(dense<130)&((distance<13)|road)
        xyz=cp[:3,3]+rays[keep]*dense[keep,None]
        confidence=(1/(1+(distance[keep]/6)**2)).astype('f')
        y,x=np.nonzero(keep)
        margin=np.minimum(np.minimum(x,sh[1]-1-x),np.minimum(y,sh[0]-1-y))
        confidence*=np.clip(margin/12,.03,1)
        return rgb,cp,xyz,rgb[keep],dynamic[keep],confidence,sky,dense

    (args.out/'guides').mkdir(parents=True,exist_ok=True)
    frames=meta['frames'][:args.limit]
    with imageio.get_writer(str(args.out/'guides.mp4'),fps=meta['fps'],codec='libx264',
                            macro_block_size=1,ffmpeg_params=['-threads','1']) as writer:
        for i,fr in enumerate(frames):
            pose=np.array(meta['c2w'][i],'f')
            rays=target_rays@pose[:3,:3].T
            nearest=np.full(w*h,np.inf,'f')
            samples=[]
            sky_sum=np.zeros((h,w,3),'f'); sky_weight=np.zeros((h,w),'f')
            sky_colors=[]
            for t in sorted({int(np.clip(fr+dt,0,len(egos)-1)) for dt in args.frame_offsets}):
                for c in cams:
                    rgb,cp,xyz,color,dynamic,confidence,sky,source_depth=source(t,c)
                    if t==fr:
                        local=rays@cp[:3,:3]
                        x,y,z=project(local,ks[c],dist[c])
                        margin=np.minimum(np.minimum(x,rgb.shape[1]-1-x),np.minimum(y,rgb.shape[0]-1-y))
                        wt=(z>.06)*np.clip(margin/15,0,1)*np.maximum(z/np.linalg.norm(local,axis=-1),0)**6
                        # Nearby trees, signs and cars cannot be scenery at infinity.
                        distant_source=sky | (source_depth>50)
                        wt*=cv2.remap(distant_source.astype('f'),x,y,cv2.INTER_LINEAR)
                        sky_samples=rgb[sky][::64]
                        if len(sky_samples):
                            sky_colors.append(sky_samples)
                        sky_sum+=cv2.remap(rgb,x,y,cv2.INTER_LINEAR)*wt[...,None]
                        sky_weight+=wt
                    local=(xyz-pose[:3,3])@pose[:3,:3]
                    x,y,z=project(local,K)
                    xi=np.rint(x).astype('i'); yi=np.rint(y).astype('i')
                    ok=(z>.5)&(xi>=0)&(xi<w)&(yi>=0)&(yi<h)
                    if t!=fr:
                        ok &= ~dynamic
                    idx=(yi[ok]*w+xi[ok])
                    zz=z[ok]
                    np.minimum.at(nearest,idx,zz)
                    weight=confidence[ok]/(1+abs(t-fr)/10)
                    samples.append((idx,zz,color[ok],weight))
            acc=np.zeros((w*h,3),'f'); weights=np.zeros(w*h,'f')
            for idx,z,color,wt in samples:
                ok=z < nearest[idx]*1.035+.3
                ids=idx[ok]; weight=wt[ok]
                weights+=np.bincount(ids,weights=weight,minlength=w*h).astype('f')
                for channel in range(3):
                    acc[:,channel]+=np.bincount(ids,weights=color[ok,channel]*weight,minlength=w*h).astype('f')
            splat=(acc/np.maximum(weights[:,None],1.e-8)).reshape(h,w,3)
            occupied=weights.reshape(h,w)>.02
            distance,labels=nearest_pixel(occupied)
            filled=splat[occupied][labels]
            # Only small gaps borrow a neighboring projected pixel. Larger holes use the
            # existing guide or the rotational panorama for distant scenery.
            alpha=np.clip(1-distance/8,0,1)
            base=cv2.imread(str(args.input/'guides'/f'{fr:06d}.png')).astype('f')
            depression=-(rays@egos[fr,:3,2].astype('f'))
            far=np.clip((.18-depression)/.11,0,1)
            panorama=sky_sum/np.maximum(sky_weight[...,None],1.e-8)
            if sky_colors:
                sky_color=np.median(np.concatenate(sky_colors),axis=0)
                # Extend nearby measured sky colors behind silhouettes.
                blurred=cv2.GaussianBlur(sky_sum,(0,0),12)
                blurred_weight=cv2.GaussianBlur(sky_weight,(0,0),12)
                background=np.where(blurred_weight[...,None]>.002,
                                    blurred/np.maximum(blurred_weight[...,None],1e-8),sky_color)
                known=np.clip(sky_weight/.002,0,1)[...,None]
                panorama=panorama*known+background*(1-known)
            else:
                far*=np.clip(sky_weight/.002,0,1)
            base=base*(1-far[...,None])+panorama*far[...,None]
            image=(filled*alpha[...,None]+base*(1-alpha[...,None])).clip(0,255).astype('B')
            empty=(image.max(-1)<10).astype('B')
            if empty.any():
                image=cv2.inpaint(image,empty,3,cv2.INPAINT_TELEA)
            if not cv2.imwrite(str(args.out/'guides'/f'{fr:06d}.png'),image):
                raise IOError('Could not save guide')
            writer.append_data(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            if i%20==0:
                print(f'Projected RGB-D guide {i+1}/{len(frames)}',flush=True)
    for key in ('frames','c2w','timestamps'):
        if key in meta:
            meta[key]=meta[key][:len(frames)]
    meta['source_frame_offsets']=args.frame_offsets
    meta['guidance']='Forward-projected calibrated photos with image-space LiDAR depth completion'
    (args.out/'camera.json').write_text(json.dumps(meta))


if __name__=='__main__':
    main()
