"""Offline verification of the preserved background tables, without images or GPU."""
from pathlib import Path
import sys,json,hashlib
import argparse
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=ROOT/'results/background_analysis_v1')
parser.add_argument('--out',type=Path,help='Optional new receipt path; archived records are never overwritten')
args=parser.parse_args()
HERE=args.results.resolve()
if (HERE.parents[1]/'.project-audit/jax_packages').exists():sys.path.insert(0,str(HERE.parents[1]/'.project-audit/jax_packages'))
import numpy as np,pandas as pd
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ann=pd.read_csv(HERE/'annotations.csv',keep_default_na=False)
freeze=json.loads((HERE/'annotation_freeze.json').read_text())
assert sha(HERE/'annotations.csv')==freeze['annotation_sha256']
assert sha(HERE/'protocol.json')==freeze['protocol_sha256']
assert len(ann)==152 and ann.key.nunique()==152 and ann.scene.nunique()==13
assert ann.groupby('cam').size().to_dict()=={1:76,2:76}
assert ann.groupby('category').size().to_dict()=={'mixed_uncertain':24,'patterned':44,'textured':84}
assert (ann.transparent_background=='unknown').all()
data=pd.read_csv(HERE/'methods_long.csv')
assert len(data)==152*14 and not data.duplicated(['key','method']).any()
assert (data.groupby('method').key.nunique()==152).all()
assert np.isfinite(data.mae_cm).all() and np.allclose(data.mae_cm,100*data.mae,atol=1e-12,rtol=0)
assert data['cov'].between(0,1).all()
assert data.groupby('key').category.nunique().max()==1
assert data[['key','category','opaque_clutter']].drop_duplicates().merge(ann[['key','category','opaque_clutter']],on=['key','category','opaque_clutter'],validate='one_to_one').shape[0]==152
summary=pd.read_csv(HERE/'group_summary.csv')
for r in summary.itertuples(index=False):
    q=data[(data.camera==r.camera)&(data[r.axis]==r.group)&(data.method==r.method)]
    assert len(q)==r.frames and q.scene.nunique()==r.scenes
    assert np.allclose([q.mae_cm.mean(),q['cov'].mean(),q['cov'].min()],[r.mae_cm,r.mean_coverage,r.min_coverage],atol=1e-10,rtol=0)
wide=data.pivot(index='key',columns='method',values='mae_cm')
index=ann.set_index('key')
contrast=pd.read_csv(HERE/'contrasts.csv')
for r in contrast.itertuples(index=False):
    keys=index.index[(index.cam=={'D435':1,'L515':2}[r.camera])&(index[r.axis]==r.group)]
    a,b=r.contrast.split('-');q=wide.reindex(keys);x=(q[a]-q[b]).to_numpy();scene=index.reindex(keys).scene.to_numpy();labels=sorted(set(scene))
    assert len(x)==r.frames and len(labels)==r.scenes and np.isclose(x.mean(),r.difference_cm,atol=1e-10,rtol=0)
    if len(labels)<3:assert np.isnan(r.ci_low_cm) and np.isnan(r.ci_high_cm)
    else:
        sums=np.array([sum(x[scene==s]) for s in labels]);sizes=np.array([sum(scene==s) for s in labels])
        draws=np.random.default_rng(0).integers(0,len(labels),size=(10000,len(labels)))
        lo,hi=np.percentile(sums[draws].sum(1)/sizes[draws].sum(1),[2.5,97.5])
        assert np.allclose([lo,hi],[r.ci_low_cm,r.ci_high_cm],rtol=0,atol=1e-10)
expected={('D435','C'):1.0444260429051264,('D435','D'):1.6738580245720198,('D435','F'):2.3941387889408747,('D435','G'):3.83177508604782,('D435','DP_D'):2.3793891421519167,('L515','C'):5.154950029559821,('L515','D'):3.8171530995321854,('L515','F'):3.659867080753532,('L515','G'):3.462431872932506,('L515','DP_D'):4.207519841331397}
for (camera,method),value in expected.items():assert np.isclose(data[(data.camera==camera)&(data.method==method)].mae_cm.mean(),value,atol=1e-9,rtol=0)
result={'status':'PASS','frames':152,'scenes':13,'methods':14,'normalized_records':len(data),'group_summary_rows':len(summary),'paired_strata_contrasts':len(contrast),'published_parent_means_reproduced':len(expected),'scope':'Preserved scalar data, frozen annotation identities, group means, coverage and paired scene-bootstrap statistics only; no independent raw-array pixel rescore or optical-material verification.'}
if args.out:
    if args.out.exists():raise FileExistsError('Choose a new receipt path')
    args.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
