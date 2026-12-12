"""Acquire only clean RGB and reference masks for an outcome-blind background review."""
from pathlib import Path
import sys,json,hashlib,importlib.util,zipfile,shutil,zlib
BASE=Path(__file__).resolve().parents[2]
REPO=BASE/'CSC478-ClearGrasp'
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('frozen_acquire',REPO/'code/12_acquire_transcg.py')
acq=importlib.util.module_from_spec(spec);spec.loader.exec_module(acq)
rows,manifest_sha=acq.load_manifest(REPO/'manifest.json')
protocol=OUT/'protocol.json';assert protocol.exists()
inputs=json.loads((REPO/'results/anchord_pilot_v1/inputs.json').read_text())
corrected=json.loads((REPO/'results/transcg_metric_l515_v1/inputs.json').read_text())
records=[]
for arc in sorted({(r['scene']-1)//10+1 for r in rows}):
    wanted={}
    for r in rows:
        if (r['scene']-1)//10+1 != arc:continue
        key=f"{r['scene']}_{r['idx']}_{r['cam']}"
        for kind,name in [('rgb',f"rgb{r['cam']}.png"),('reference_mask',f"depth{r['cam']}-gt-mask.png")]:
            wanted[f"transcg/scene{r['scene']}/{r['idx']}/{name}"]={'key':key,'kind':kind,'name':name,**r}
    reader=acq.RangeReader(acq.archive_url(arc,'huggingface'))
    assert reader.size==acq.OFFICIAL_SIZES[arc]
    with zipfile.ZipFile(reader) as archive:
        selected=acq.select_entries(archive,wanted)
        assert sum(i.file_size for i in selected.values())<500_000_000
        for j,(relative,info) in enumerate(sorted(selected.items(),key=lambda pair:pair[1].header_offset),1):
            meta=wanted[relative];dest=OUT/'inputs'/meta['kind']/(meta['key']+'.png')
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not acq.crc_matches(dest,info):
                if dest.exists():raise ValueError(f'Existing image differs: {dest}')
                temp=dest.with_suffix('.part')
                with archive.open(info) as stream,temp.open('wb') as target:shutil.copyfileobj(stream,target,1024*1024)
                assert acq.crc_matches(temp,info)
                acq.png_header(temp);temp.replace(dest)
            digest=hashlib.sha256(dest.read_bytes()).hexdigest()
            expected=inputs[meta['key']].get(meta['name'])
            if meta['kind']=='rgb' and meta['cam']==2:expected=corrected[meta['key']]['rgb_sha256']
            if expected:assert digest==expected,(meta['key'],meta['kind'])
            records.append({**meta,'relative_source':relative,'sha256':digest,'zip_crc32':info.CRC,'size':info.file_size,'prior_input_hash_verified':bool(expected)})
            if j%20==0:print(f'Archive {arc}: {j}/{len(selected)} RGB/reference files verified',flush=True)
    print(f'Archive {arc}: {reader.transferred/1e6:.1f} MB transferred',flush=True)
assert len(records)==304
(OUT/'acquisition.json').write_text(json.dumps({'manifest_sha256':manifest_sha,'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),'source':acq.MIRROR_REPO,'revision':acq.MIRROR_REVISION,'files':records},indent=2))
print('COMPLETE: clean RGB and released reference masks for all 152 pilot frames',flush=True)
