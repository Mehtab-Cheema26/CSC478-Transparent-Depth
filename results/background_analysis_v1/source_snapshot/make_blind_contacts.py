"""Create RGB-only review sheets; this script never opens outcome records."""
from pathlib import Path
import json,hashlib,sys
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE/'.report-build/packages'))
from PIL import Image,ImageDraw,ImageFont
import numpy as np
OUT=Path(__file__).resolve().parent
rows=json.loads((BASE/'CSC478-ClearGrasp/manifest.json').read_text())
folder=OUT/'blind_contacts';folder.mkdir(exist_ok=True)
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
head=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',23)
overview=[]
for scene in sorted({r['scene'] for r in rows}):
    selected=sorted([r for r in rows if r['scene']==scene],key=lambda r:(r['idx'],r['cam']))
    if any(not (OUT/'inputs/rgb'/f"{r['scene']}_{r['idx']}_{r['cam']}.png").exists() for r in selected):continue
    sheet=Image.new('RGB',(4*400,60+((len(selected)+3)//4)*260),'white')
    draw=ImageDraw.Draw(sheet);draw.text((12,10),f'Scene {scene}: clean RGB only, no model outcomes',fill='black',font=head)
    for i,r in enumerate(selected):
        key=f"{r['scene']}_{r['idx']}_{r['cam']}";im=Image.open(OUT/'inputs/rgb'/(key+'.png')).convert('RGB')
        im.thumbnail((396,224));x=(i%4)*400;y=60+(i//4)*260
        draw.text((x+4,y),key+(' / D435' if r['cam']==1 else ' / L515'),fill='black',font=font)
        sheet.paste(im,(x+(400-im.width)//2,y+27))
    sheet.save(folder/f'scene_{scene}.png')
    first=selected[0];key=f"{first['scene']}_{first['idx']}_{first['cam']}"
    im=Image.open(OUT/'inputs/rgb'/(key+'.png')).convert('RGB');im.thumbnail((396,224))
    overview.append((scene,im))
if overview:
    sheet=Image.new('RGB',(4*400,50+((len(overview)+3)//4)*260),'white');draw=ImageDraw.Draw(sheet)
    draw.text((10,8),'Scene overview; lowest-index available camera frame; no outcomes',fill='black',font=head)
    for i,(scene,im) in enumerate(overview):
        x=(i%4)*400;y=50+(i//4)*260;draw.text((x+4,y),f'Scene {scene}',fill='black',font=font);sheet.paste(im,(x+(400-im.width)//2,y+27))
    sheet.save(folder/'scene_overview.png')
print('RGB-only contact sheets for',len(overview),'complete scenes')
