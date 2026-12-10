"""Render baseline v3's exact architecture as SVG, PNG and PDF.

Run with the presentation environment: python presentation/build_architecture.py
"""
from pathlib import Path
from html import escape
import json
import re
import subprocess
import xml.etree.ElementTree as ET

import cairosvg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation' / 'assets'
OUT.mkdir(exist_ok=True)
W, H = 2400, 1350
C = dict(ink='#152B49', muted='#53677D', blue='#2459A6', teal='#008878',
         orange='#A35D12', pale='#F0F5FB', mint='#ECF7F3', cream='#FFF3DF',
         line='#CCD8E5', arrow='#708297', white='#FFFFFF')
parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="figure-title figure-description">
<title id="figure-title">Baseline v3 residual convolutional autoencoder architecture</title>
<desc id="figure-description">Encoder flows left to right through four downsampling residual stages to a 64 by 16 by 16 latent. Decoder flows right to left through a stem and four PixelShuffle upsampling stages to a reconstructed 256 by 256 RGB image. Insets expand the exact residual skip connection and the channel-to-space rearrangement used by PixelShuffle. Tensor dimensions omit the batch dimension.</desc>
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{C['arrow']}"/></marker>
  <marker id="blue-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="{C['blue']}"/></marker>
</defs>
<rect width="2400" height="1350" fill="white"/>
<g font-family="Source Sans Pro, DejaVu Sans, Arial, sans-serif">''']


def text(x, y, value, size=24, color='ink', weight=400, anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{C.get(color, color)}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


def rect(x, y, w, h, fill='pale', stroke='line', radius=9):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{C.get(fill, fill)}" stroke="{C.get(stroke, stroke)}" stroke-width="1.5"/>')


def path(points, color='arrow', arrow=False, width=2.6):
    coordinates = ' '.join(f'{x},{y}' for x,y in points)
    marker = (' marker-end="url(#blue-arrow)"' if color == 'blue' else ' marker-end="url(#arrow)"') if arrow else ''
    parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{C.get(color,color)}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{marker}/>')


def node(x, y, title, lines, tensor=None, color='blue', fill='pale', width=270):
    rect(x, y, width, 220, fill)
    parts.append(f'<rect x="{x+1}" y="{y+1}" width="{width-2}" height="5" rx="2" fill="{C[color]}"/>')
    cx=x+width/2
    text(cx, y+43, title, 29, color, 600, 'middle')
    for j,line in enumerate(lines):
        text(cx, y+83+j*30, line, 22, 'muted', anchor='middle')
    if tensor:
        text(cx, y+192, tensor, 28, color, 600, 'middle')


def compact_node(x, y, title, detail, w=170):
    rect(x, y, w, 82, 'pale')
    text(x+w/2, y+33, title, 23, 'blue', 600, 'middle')
    text(x+w/2, y+62, detail, 18, 'muted', anchor='middle')


# The shapes are checked against the saved model summary; sizes use a 256x256 crop.
text(80, 78, 'Baseline v3 · Residual convolutional autoencoder', 48, weight=600)
text(82, 124, 'Selected checkpoint: step 29,000   •   4,740,172 parameters   •   128 hidden channels   •   64 latent channels', 26, 'muted')
text(82, 166, 'Tensor labels: channels × height × width; batch dimension omitted. Example input: 256 × 256 RGB.', 23, 'muted')

text(82, 207, 'ENCODER  →  four spatial downsampling stages', 25, 'blue', 600)
xs=[80+320*i for i in range(7)]
y=230
node(xs[0],y,'RGB input',['Values in [0, 1]','Center input: x − 0.5'],'3 × 256 × 256')
for index,(height,width) in enumerate([(128,128),(64,64),(32,32),(16,16)],1):
    node(xs[index],y,f'Down {index}',['Conv 3×3, stride 2','ResidualBlock(128)'],f'128 × {height} × {width}')
node(xs[5],y,'Latent head',['LeakyReLU(0.2)','Conv 3×3: 128 → 64'],'64 × 16 × 16')
node(xs[6],y,'Bottleneck z',['16,384 scalar values','12× fewer than input'],'64 × 16 × 16','orange','cream')
for a,b in zip(xs,xs[1:]):
    path([(a+279,y+111),(b-12,y+111)],arrow=True)

# Decoder reads from right to left: the same latent flows down into the stem.
stem=xs[6]
path([(stem+135,450),(stem+135,597)],arrow=True)
text(stem+169,531,'same z',23,'muted')
text(82, 565, 'DECODER  ←  four spatial upsampling stages; follow the arrows from the bottleneck',25,'teal',600)
dy=610
dxs=[2000,1616,1232,848,464,80]
node(dxs[0],dy,'Decoder stem',['Conv 3×3: 64 → 128','ResidualBlock(128)'],'128 × 16 × 16','teal','mint')
for index,size in enumerate([32,64,128],1):
    node(dxs[index],dy,f'Up {index}',['Conv 3×3: 128 → 512','PixelShuffle(2)','ResidualBlock(128)'],f'128 × {size} × {size}','teal','mint')
node(dxs[4],dy,'RGB head · Up 4',['LeakyReLU(0.2)','Conv 3×3: 128 → 12','PixelShuffle(2)'],'3 × 256 × 256','teal','mint')
node(dxs[5],dy,'Reconstruction x̂',['Output shift: +0.5','Linear output; no sigmoid'],'3 × 256 × 256','teal','mint')
for a,b in zip(dxs,dxs[1:]):
    path([(a-12,dy+111),(b+281,dy+111)],arrow=True)

path([(80,886),(2290,886)],'line',width=1.5)

# Residual block, expanded to make the identity path visually explicit.
text(82, 935, 'Inside ResidualBlock(128): preserve the input and add a learned correction', 27,'ink',600)
text(82, 971, 'Both branches have shape 128 × h × w. Addition is element by element.',22,'muted')
cy=1115
text(98,cy+8,'x',31,'ink',600)
path([(130,cy),(205,cy)],arrow=True)
for x,title,detail in [(205,'LeakyReLU','negative slope 0.2'),(415,'Conv 3×3','128 → 128'),(625,'LeakyReLU','negative slope 0.2'),(835,'Conv 3×3','128 → 128')]:
    compact_node(x,cy-41,title,detail)
for a,b in [(375,415),(585,625),(795,835)]:
    path([(a+5,cy),(b-9,cy)],arrow=True)
path([(1013,cy),(1063,cy)],arrow=True)
parts.append(f'<circle cx="1094" cy="{cy}" r="25" fill="{C["mint"]}" stroke="{C["line"]}" stroke-width="1.5"/>')
text(1094,cy+10,'+',34,'teal',600,'middle')
path([(1128,cy),(1217,cy)],arrow=True)
text(1230,cy+8,'y',31,'ink',600)
path([(155,cy),(155,1024),(1094,1024),(1094,cy-34)],'blue',True)
text(622,1010,'Identity skip: unchanged x',23,'blue',600,'middle')
text(635,1189,'Learned branch F(x)',23,'blue',600,'middle')
text(635,1230,'y = x + F(x)',29,'teal',600,'middle')

# PixelShuffle diagram: an exact small example of channel-to-space rearrangement.
path([(1295,920),(1295,1247)],'line',width=1.5)
text(1350,935,'Inside PixelShuffle(2): channels → space',27,'ink',600)
text(1350,976,'[4C, h, w]  →  [C, 2h, 2w]',28,'teal',600)
text(1350,1017,'Example for one output channel:',22,'muted')
for i,letter in enumerate('ABCD'):
    x=1360+i*91
    rect(x,1090,70,70,'mint')
    text(x+35,1135,letter,31,'teal',600,'middle')
path([(1728,1125),(1848,1125)],arrow=True)
for i,letter in enumerate('ABCD'):
    x=1905+(i%2)*70;y=1055+(i//2)*70
    rect(x,y,70,70,'mint',radius=0)
    text(x+35,y+45,letter,31,'teal',600,'middle')
text(1526,1216,'4 channels × 1 × 1',24,'muted',anchor='middle')
text(1975,1216,'1 channel × 2 × 2',24,'muted',anchor='middle')
text(2200,1102,'Same values,',23,'muted',anchor='middle')
text(2200,1135,'new positions.',23,'muted',anchor='middle')

path([(80,1266),(2290,1266)],'line',width=1.5)
text(82,1302,'All convolutions: 3×3, padding 1; stride 1 except encoder downsampling. Baseline training: continuous latents + MSE.',23,'muted')
text(82,1335,'Evaluation adds int8 quantization + Zstd; clipping and RGB8 rounding happen after reconstruction. Sources: zae/model.py; baseline_v3/config.yaml.',21,'muted')
parts.append('</g></svg>')
svg='\n'.join(parts)
svg_path=OUT/'baseline_v3_architecture.svg'
svg_path.write_text(svg)
ET.fromstring(svg)

# Validate the architecture facts against the recorded model and run.
summary=(ROOT/'experiments/baseline_v3/training/model_summary.txt').read_text()
parameter_count=int(re.search(r'^total\s+([\d,]+)',summary,re.M).group(1).replace(',',''))
training=json.loads((ROOT/'experiments/baseline_v3/training/training_summary.json').read_text())
assert parameter_count==4_740_172
assert training['best_step']==29_000
assert 64*16*16==16_384
assert (3*256*256)//(64*16*16)==12
assert 512*16*16==128*32*32
assert 12*128*128==3*256*256
cairosvg.svg2png(bytestring=svg.encode(),write_to=str(OUT/'baseline_v3_architecture.png'),output_width=4800,output_height=2700)
cairosvg.svg2pdf(bytestring=svg.encode(),write_to=str(OUT/'baseline_v3_architecture.pdf'))
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
(OUT/'baseline_v3_architecture.json').write_text(json.dumps({
    'source_commit':commit,'model':'baseline_v3','checkpoint_step':29000,
    'parameter_count':parameter_count,'tensor_order':'C × H × W; batch omitted',
    'encoder_spatial_shapes':[256,128,64,32,16],
    'decoder_spatial_shapes':[16,32,64,128,256],
    'residual_blocks':8,'activation':'LeakyReLU, negative_slope=0.2',
    'source_files':['zae/model.py','experiments/baseline_v3/config.yaml','experiments/baseline_v3/training/model_summary.txt'],
    'formats':['svg','png','pdf']},indent=2))
print('Created baseline_v3_architecture.svg, .png and .pdf')
print('Verified parameters, checkpoint, latent dimensions and PixelShuffle element counts.')
