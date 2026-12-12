"""Join frozen RGB-only annotations to preserved metrics; no model inference."""
from pathlib import Path
import sys,json,hashlib,html,base64
BASE=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;REPO=BASE/'CSC478-ClearGrasp'
sys.path[:0]=[str(BASE/'.project-audit/jax_packages'),str(BASE/'.report-build/packages')]
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
freeze=json.loads((OUT/'annotation_freeze.json').read_text())
assert sha(OUT/'annotations.csv')==freeze['annotation_sha256']
ann=pd.read_csv(OUT/'annotations.csv',keep_default_na=False)
assert len(ann)==152 and ann.key.nunique()==152
assert set(ann.transparent_background)=={'unknown'}
figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
selected=(ann[ann.cam==1].sort_values(['scene','idx']).groupby('background_family',sort=False).first().reset_index())
selection_path=OUT/'qualitative_selection.json'
selection={'rule':'One lowest-scene/lowest-view D435 image per visually coded background family. This extends the initial pure-category illustration rule to show all four observed families; fixed before outcome join.','keys':selected.key.tolist(),'annotation_sha256':freeze['annotation_sha256']}
if selection_path.exists():assert json.loads(selection_path.read_text())==selection
else:selection_path.write_text(json.dumps(selection,indent=2))

source_files=[]
def read_csv(relative):
    p=REPO/relative;source_files.append(p);return pd.read_csv(p)
old=read_csv('results/lab_predicted/all_gdino_sam2_glass_dilate3.csv')
new=read_csv('results/transcg_metric_l515_v1/deterministic.csv')
old=old[(old.cam==1)&old.method.isin(['A','B','C','C2','D','E0','E'])].copy()
new=new[new.mask_name=='gdino_sam2_glass_dilate3'].copy()
simple=pd.concat([old,new],ignore_index=True)
assert len(simple)==152*7
simple['key']=simple.scene.astype(str)+'_'+simple.idx.astype(str)+'_'+simple.cam.astype(str)
long=simple[['key','method','mae','cov','n']].copy();long['source']='DA3 simple'
for cam,relative in [(1,'results/anchord_pilot_v1/rows.jsonl'),(2,'results/transcg_metric_l515_v1/rows.jsonl')]:
    p=REPO/relative;source_files.append(p);r=pd.read_json(p,lines=True)
    r=r[(r.cam==cam)&r.condition.isin(['F','G:gdino_sam2_glass_dilate3'])].copy()
    assert len(r)==76*5*2
    r['key']=r.scene.astype(str)+'_'+r.idx.astype(str)+'_'+r.cam.astype(str)
    r['method']=np.where(r.condition=='F','F','G')
    grouped=r.groupby(['key','method'],sort=False).agg(mae=('mae','mean'),cov=('cov','mean'),n=('n','min'),seeds=('seed','nunique')).reset_index()
    assert (grouped.seeds==5).all()
    grouped['source']='AnchorD seed average';long=pd.concat([long,grouped[['key','method','mae','cov','n','source']]],ignore_index=True)
dp_path=BASE/'work/depthpro-review/results/depthpro/transcg.csv';source_files.append(dp_path)
dp=pd.read_csv(dp_path)
for m in ['C','C2','D']:
    current=dp[(dp.prior=='DA3')&(dp['mask']=='pred')&(dp.method==m)].set_index('key')
    prior=long[long.method==m].set_index('key').reindex(current.index)
    assert np.allclose(current.mae,prior.mae,rtol=0,atol=1e-9),(m,'DA3 continuity')
for method,label,mask in [('prior_raw','DP_raw','none'),('C','DP_C','pred'),('C2','DP_C2','pred'),('D','DP_D','pred'),('E','DP_E','pred')]:
    q=dp[(dp.prior=='DepthPro')&(dp.method==method)&(dp['mask']==mask)].copy();assert len(q)==152
    q['method']=label;q['source']='Depth Pro simple'
    long=pd.concat([long,q[['key','method','mae','cov','n','source']]],ignore_index=True)
assert not long.duplicated(['key','method']).any()
assert len(long)==152*14
long['mae_cm']=100*long.mae
long=long.merge(ann,on='key',validate='many_to_one')
long['camera']=long.cam.map({1:'D435',2:'L515'})
long.to_csv(OUT/'methods_long.csv',index=False)
wide=long.pivot(index='key',columns='method',values='mae_cm')
cover=long.pivot(index='key',columns='method',values='cov').add_suffix('_cov')
wide=ann.set_index('key').join(wide).join(cover).reset_index();wide.to_csv(OUT/'per_frame.csv',index=False)
methods=['A','B','C','C2','D','E0','E','F','G','DP_raw','DP_C','DP_C2','DP_D','DP_E']
group_rows=[]
for axis in ['category','opaque_clutter','background_family']:
    for (cam,label,method),q in long.groupby(['camera',axis,'method']):
        group_rows.append(dict(axis=axis,camera=cam,group=label,method=method,frames=len(q),scenes=q.scene.nunique(),mae_cm=q.mae_cm.mean(),mean_coverage=q['cov'].mean(),min_coverage=q['cov'].min()))
summary=pd.DataFrame(group_rows);summary.to_csv(OUT/'group_summary.csv',index=False)
scenes=long.groupby(['scene','camera','category','background_family','method']).agg(frames=('key','nunique'),mae_cm=('mae_cm','mean'),coverage=('cov','mean')).reset_index()
scenes.to_csv(OUT/'scene_summary.csv',index=False)
contrasts=[]
for axis in ['category','opaque_clutter']:
    for (cam,label),q in wide.groupby(['cam',axis],sort=True):
        for a,b in [('D','C'),('C2','C'),('D','C2'),('G','F'),('DP_D','D')]:
            diff=q[a].to_numpy()-q[b].to_numpy();scene=q.scene.to_numpy();uniq=sorted(set(scene))
            assert np.isfinite(diff).all()
            lo=hi=np.nan
            if len(uniq)>=3:
                rng=np.random.default_rng(0);draws=rng.integers(0,len(uniq),size=(10000,len(uniq)))
                sums=np.array([diff[scene==s].sum() for s in uniq]);n=np.array([(scene==s).sum() for s in uniq])
                boot=sums[draws].sum(1)/n[draws].sum(1);lo,hi=np.percentile(boot,[2.5,97.5])
            contrasts.append(dict(axis=axis,camera={1:'D435',2:'L515'}[cam],group=label,contrast=a+'-'+b,frames=len(q),scenes=len(uniq),difference_cm=diff.mean(),ci_low_cm=lo,ci_high_cm=hi,all_pairs_full_coverage=bool((q[a+'_cov']==1).all() and (q[b+'_cov']==1).all())))
contrasts=pd.DataFrame(contrasts);contrasts.to_csv(OUT/'contrasts.csv',index=False)
seg=read_csv('results/predicted_masks/gdino_sam2_glass_dilate3/per_frame.csv')
seg['key']=seg.scene.astype(str)+'_'+seg.idx.astype(str)+'_'+seg.cam.astype(str)
seg=seg.merge(ann[['key','category','opaque_clutter']],on='key',validate='one_to_one');seg['empty']=seg.predicted_pixels==0
seg.groupby(['camera','category']).agg(frames=('key','size'),scenes=('scene','nunique'),iou=('iou','mean'),precision=('precision','mean'),recall=('recall','mean'),empty=('empty','sum')).to_csv(OUT/'segmentation_summary.csv')

# Camera/category table for the paper; all methods and coverage remain in the supplement.
labels={'mixed_uncertain':'Mixed','patterned':'Patterned','textured':'Textured'}
display=['A','B','C','C2','D','E0','E','F','G','DP_D']
lines=[r'\begin{table*}[t]',r'\centering',r'\caption{Exploratory background-appearance groups on the 152 TransCG development frames. Glass MAE in cm; N is frames/scenes. DP-D uses Depth Pro with method D. A, B, E0 and E may have incomplete scoring coverage; these means are conditional on their available predictions and should not be ranked as identical-support accuracy. Textured scenes all contain nearby opaque clutter; appearance and scene composition are confounded.}',r'\label{tab:background_baselines}',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}llrrrrrrrrrrr@{}}',r'\toprule',r'Camera & Background & N & A & B & C & C2 & D & E0 & E & F & G & DP-D \\',r'\midrule']
for (cam,cat),q in wide.groupby(['cam','category'],sort=True):
    vals=[{1:'D435',2:'L515'}[cam],labels[cat],f'{len(q)}/{q.scene.nunique()}']+[f'{q[m].mean():.2f}' for m in display]
    lines.append(' & '.join(vals)+r' \\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
(OUT/'background_baselines.tex').write_text('\n'.join(lines)+'\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,'ps.fonttype':42})
fig,ax=plt.subplots(2,4,figsize=(7.16,3.15),layout='constrained')
names={'marble_text_design':'Mixed marble/text','scenic_graphic':'Scenic graphic','green_marble_clutter':'Stone-like + clutter','wood_grain_clutter':'Wood-like + clutter'}
inputs=json.loads((REPO/'results/anchord_pilot_v1/inputs.json').read_text())
for col,(_,r) in enumerate(selected.iterrows()):
    rgb=np.asarray(Image.open(OUT/'inputs/rgb'/(r.key+'.png')).convert('RGB'))
    ref=np.asarray(Image.open(OUT/'inputs/reference_mask'/(r.key+'.png')))>0
    p=REPO/'masks/gdino_sam2_glass_dilate3'/(r.key+'.png');assert sha(p)==inputs[r.key]['mask:gdino_sam2_glass_dilate3']
    pred=np.asarray(Image.open(p))>0;overlay=rgb.astype(float)
    for sel,color in [(ref&~pred,[0,255,0]),(pred&~ref,[255,0,0]),(pred&ref,[255,255,0])]:overlay[sel]=.4*overlay[sel]+.6*np.array(color)
    ax[0,col].imshow(rgb);ax[0,col].set_title(names[r.background_family]+'\n'+r.key,fontsize=7)
    ax[1,col].imshow(overlay.astype(np.uint8));ax[1,col].set_title('Reference/prediction overlap',fontsize=6.5)
for a in ax.flat:a.axis('off')
for ext in ['pdf','png']:fig.savefig(figdir/f'background_examples.{ext}',dpi=240)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(7.16,2.7),layout='constrained',sharey=True)
order=[(cam,cat) for cam in ['D435','L515'] for cat in ['mixed_uncertain','patterned','textured']]
for ax,contrast,title in zip(axes,['D-C','G-F'],['Global grounding: D - C','AnchorD: G - F']):
    for y,(cam,cat) in enumerate(order):
        r=contrasts[(contrasts.axis=='category')&(contrasts.camera==cam)&(contrasts.group==cat)&(contrasts.contrast==contrast)].iloc[0]
        color='#1d647c' if cam=='D435' else '#b04b29'
        if np.isfinite(r.ci_low_cm):ax.errorbar(r.difference_cm,y,xerr=[[r.difference_cm-r.ci_low_cm],[r.ci_high_cm-r.difference_cm]],fmt='o',color=color,ms=3,capsize=2)
        else:ax.plot(r.difference_cm,y,'o',mfc='white',mec=color,ms=4)
    ax.axvline(0,color='gray',ls='--',lw=.7);ax.set_title(title,fontsize=8);ax.set_xlabel('Paired glass MAE difference (cm)');ax.grid(axis='x',alpha=.15)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(range(6),[cam+' / '+labels[cat] for cam,cat in order]);axes[0].invert_yaxis()
for ext in ['pdf','png']:fig.savefig(figdir/f'background_contrasts.{ext}',dpi=240)
plt.close(fig)

def img(p):return '<img style="max-width:100%;height:auto" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
body=['<!doctype html><html><meta charset="utf-8"><title>Background evaluation</title><style>body{font:15px Arial;max-width:1400px;margin:32px auto;padding:0 18px;color:#183044}table{border-collapse:collapse;font-size:12px;width:100%;margin:18px 0}td,th{border:1px solid #ccd5dc;padding:5px;text-align:right}th{background:#eef4f6}p{line-height:1.5}a{color:#175f83}</style><h1>Exploratory background evaluation</h1>',
 '<p>All 152 original development frames; corrected L515 units. Labels were recorded from clean RGB before the outcome join. They are single-pass, post-hoc appearance annotations, not verified optical material labels. No plain cases were identified; transparent background is unknown for all frames. Textured backgrounds coincide with opaque clutter, preventing causal attribution.</p>',img(figdir/'background_examples.png'),'<p>Examples are selected by lowest scene/view key per visually coded family, not by model performance. Top: clean RGB. Bottom: green reference-only, red prediction-only, yellow overlap. TransCG images/annotations, Fang et al. 2022, CC BY-NC-SA 4.0.</p>',img(figdir/'background_contrasts.png'),'<p>Negative differences favour the first method. Whiskers: 95% whole-scene bootstrap; open markers have only two scenes and no interval is reported. Comparisons are exploratory and unadjusted for multiplicity.</p>']
for cam in ['D435','L515']:
    sub=summary[(summary.axis=='category')&(summary.camera==cam)]
    body += [f'<h2>{cam}: mean glass MAE (cm)</h2>',sub.pivot(index='group',columns='method',values='mae_cm').reindex(columns=methods).round(3).to_html(),'<h3>Mean prediction coverage</h3>',sub.pivot(index='group',columns='method',values='mean_coverage').reindex(columns=methods).round(4).to_html()]
body += ['<h2>Paired comparisons</h2>',contrasts.round(4).to_html(index=False),'<h2>Scene-level records</h2>',scenes.pivot(index=['scene','camera','background_family'],columns='method',values='mae_cm').reindex(columns=methods).round(3).to_html(),'<h2>Annotation and review limits</h2><pre>'+html.escape(json.dumps(freeze,indent=2))+'</pre></html>']
(OUT/'BACKGROUND_REVIEW.html').write_text(''.join(body),encoding='utf-8')
receipt={'frames':len(wide),'methods':methods,'records':len(long),'annotation_sha256':freeze['annotation_sha256'],'protocol_sha256':freeze['protocol_sha256'],'sources':{str(p.relative_to(BASE)):sha(p) for p in source_files},'primary_pairs_full_coverage':bool(contrasts.all_pairs_full_coverage.all()),'transparent_background_verified_frames':0,'neural_inference':'none','publication':'Private local only','coding_limitations':freeze['limitations']}
(OUT/'analysis_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(summary[(summary.axis=='category')&(summary.method.isin(['C','D','F','G','DP_D']))].to_string(index=False))
print('\nPAIRED CATEGORY COMPARISONS\n',contrasts[contrasts.axis=='category'].round(4).to_string(index=False))
print('Saved',OUT/'BACKGROUND_REVIEW.html')
