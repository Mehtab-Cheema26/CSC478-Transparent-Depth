"""Render calibrated point-cloud previews from previously exported, hashed PLYs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_cloud(root, record):
    path = (root / record['glass_file']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Cloud path escapes source folder')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['glass_sha256']:
        raise ValueError('Saved cloud hash differs')
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    header = raw[:end].decode('ascii')
    count = int(next(line.split()[-1] for line in header.splitlines() if line.startswith('element vertex ')))
    if 'format binary_little_endian 1.0' not in header:
        raise ValueError('Expected the archived binary PLY layout')
    dtype = np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    if len(raw)-end != count*dtype.itemsize or count != record['glass_vertices']:
        raise ValueError('Cloud record count differs')
    values = np.frombuffer(raw, dtype=dtype, offset=end, count=count)
    xyz = np.column_stack([values[name] for name in ('x','y','z')])
    rgb = np.column_stack([values[name] for name in ('red','green','blue')])
    if not np.isfinite(xyz).all():
        raise ValueError('Cloud contains nonfinite coordinates')
    return xyz, rgb


def render(source, out):
    source = source.resolve()
    identity = json.loads((source/'identity.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    records = {(r['frame_key'],r['method']):r for r in identity['clouds']}
    names = {'Raw_sensor':'Raw sensor','Reference':'Reference','D_pred':'Global D, predicted mask',
             'F':'AnchorD F','G_pred':'AnchorD G, predicted mask','G_ref':'AnchorD G, reference mask'}
    receipt = []
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})
    for key in ('41_216_1','41_216_2'):
        clouds = {name:read_cloud(source, records[key,name]) for name in names}
        bounds = np.percentile(clouds['Reference'][0], [1,99], axis=0)
        pad = np.maximum((bounds[1]-bounds[0])*.04,.01)
        pad[2] = max(pad[2],.10)
        fig = plt.figure(figsize=(7.16,6.0))
        fig.subplots_adjust(left=.035,right=.975,bottom=.065,top=.89,wspace=.32,hspace=.55)
        for i,(name,(xyz,rgb)) in enumerate(clouds.items(),1):
            ax=fig.add_subplot(2,3,i,projection='3d')
            visible=((xyz>=bounds[0]-pad)&(xyz<=bounds[1]+pad)).all(axis=1)
            ax.scatter(*xyz[visible].T,c=rgb[visible]/255.,s=1.1,depthshade=False,rasterized=True)
            for axis,lower,upper in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),bounds[0]-pad,bounds[1]+pad):axis(lower,upper)
            ax.set_box_aspect(bounds[1]-bounds[0]+2*pad)
            ax.view_init(elev=20,azim=-65)
            ax.set_xlabel('X (m)',fontsize=6,labelpad=0)
            ax.set_ylabel('Y (m)',fontsize=6,labelpad=0)
            ax.set_zlabel('Z (m)',fontsize=6,labelpad=0)
            ax.tick_params(labelsize=5,pad=0)
            from matplotlib.ticker import MaxNLocator
            for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_major_locator(MaxNLocator(3))
            title=names[name].replace(', ','\n')
            ax.set_title(title+f'\nShown {visible.sum():,}/{len(xyz):,} points',fontsize=6.8,pad=7)
            receipt.append(dict(frame=key,method=name,shown=int(visible.sum()),total=len(xyz),source_sha256=records[key,name]['glass_sha256']))
        camera='D435' if key.endswith('_1') else 'L515'
        fig.suptitle(f'{camera}, {key}, seed 0: calibrated glass-region clouds\nShared reference-derived view bounds; four-pixel sampling stride',fontsize=9,y=.98)
        for ext in ('pdf','png'):
            destination=out/f'{key}_point_clouds.{ext}'
            if destination.exists():raise FileExistsError(destination)
            fig.savefig(destination,dpi=220)
        plt.close(fig)
    (out/'cloud_preview_review.json').write_text(json.dumps({'units':'metres','camera_axes':'X right, Y down, Z forward',
        'display':'Reference-mask region after inference. Preview clips points outside shared reference-derived bounds. Full PLYs retain all exported sampled points.',
        'scope':'Two fixed seed-zero illustrations; no robot/world-frame calibration, independent background evaluation, or manipulation benchmark.',
        'clouds':receipt},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path,help='Reviewed export directory containing identity.json and point_clouds/')
    parser.add_argument('--out',required=True,type=Path,help='New preview directory')
    args=parser.parse_args()
    render(args.source,args.out)
