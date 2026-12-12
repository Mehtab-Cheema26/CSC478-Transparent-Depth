"""Save appearance coding after RGB-only visual review, before merging outcomes."""
from pathlib import Path
import csv,json,hashlib
BASE=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
scene_labels={
41:('mixed_uncertain','absent','marble_text_design','White marble-like veining, pink area and text/graphics share the target support; no single pure category assigned.'),
42:('mixed_uncertain','absent','marble_text_design','Same mixed marble-like/text/pink support appearance across the reviewed views.'),
45:('patterned','absent','scenic_graphic','Blue/orange scenic graphic is the dominant target backdrop; peripheral room content is not coded as nearby target clutter.'),
47:('patterned','absent','scenic_graphic','Scenic graphic backdrop with prominent colours and silhouettes.'),
48:('patterned','absent','scenic_graphic','Scenic graphic backdrop; people/room edges outside the target support are not target clutter.'),
49:('patterned','absent','scenic_graphic','Scenic graphic backdrop with transparent vessels in front.'),
91:('textured','present','green_marble_clutter','Green marble-like support appearance with plush toys and other opaque objects adjacent to the target objects.'),
94:('textured','present','green_marble_clutter','Green irregular stone-like support with multiple nearby opaque toys/objects.'),
95:('textured','present','green_marble_clutter','Green irregular stone-like support and nearby plush toys/tools.'),
96:('textured','present','wood_grain_clutter','Wood-grain-like support appearance, opaque toys/tools/chains adjacent to glass.'),
97:('textured','present','wood_grain_clutter','Wood-grain-like support and substantial opaque object clutter.'),
98:('textured','present','wood_grain_clutter','Wood-grain-like support and substantial opaque object clutter across views.'),
99:('textured','present','wood_grain_clutter','Wood-grain-like support and substantial opaque object clutter across views.')}
rows=json.loads((BASE/'CSC478-ClearGrasp/manifest.json').read_text())
acquisition=json.loads((OUT/'acquisition.json').read_text())
assert len(acquisition['files'])==304
assert acquisition['protocol_sha256']==hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()
hashes={r['key']:r['sha256'] for r in acquisition['files'] if r['kind']=='rgb'}
records=[]
for r in sorted(rows,key=lambda r:(r['scene'],r['idx'],r['cam'])):
    key=f"{r['scene']}_{r['idx']}_{r['cam']}";cat,clutter,family,note=scene_labels[r['scene']]
    assert (OUT/'blind_contacts'/f"scene_{r['scene']}.png").exists()
    records.append(dict(key=key,**r,category=cat,opaque_clutter=clutter,background_family=family,transparent_background='unknown',rgb_sha256=hashes[key],annotation_note=note))
dest=OUT/'annotations.csv'
with dest.open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
receipt={'frames':len(records),'scenes':len(scene_labels),'annotation_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'protocol_sha256':acquisition['protocol_sha256'],'reviewed_scene_sheets':list(sorted(scene_labels)),'scope':'Single-pass visual coding from RGB-only scene sheets, with no per-frame outcomes displayed. Scene-wide labels were consistent across reviewed views. Existing aggregate findings and four control examples were already known; this is exploratory post-hoc coding, not a prospectively blinded experiment.','limitations':'No independent second-rater check. No verified optical material labels for backgrounds; all transparent-background values remain unknown. No plain-background cases were identified. Clutter is perfectly associated with the textured support group in this pilot.','frozen_before_outcome_join':True}
(OUT/'annotation_freeze.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
