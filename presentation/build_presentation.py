"""Build the ENISo defense with an editorial style and data-backed figures.

Run: python presentation/build_presentation.py
Dependencies are isolated in requirements-presentation.txt.
"""
from pathlib import Path
import json
import re
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
from PIL import Image
import cairosvg
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation'
ASSETS = OUT / 'assets'
COMMIT = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
SNAPSHOT = f'https://github.com/OussemaBenAmeur/Zstd-Optimized-Autoencoder/blob/{COMMIT}/'
PAPER='FFFFFF'; INK='202B27'; RED='B54439'; GREEN='27705B'; MUTED='65736B'
RULE='D8D3C8'; BLUSH='F1E2DA'; SAGE='E7EEE6'; DARK='1C2925'; WHITE='FFFFFF'
FONT='Source Sans Pro'; SERIF='Source Serif Pro'
PAPERS = {
    'JPEG': 'https://jpeg.org/jpeg/',
    'Balle2017': 'https://arxiv.org/abs/1611.01704',
    'Balle2018': 'https://arxiv.org/abs/1802.01436',
    'Minnen2018': 'https://arxiv.org/abs/1809.02736',
}


def load(path): return json.loads((ROOT/path).read_text())


BASE={key:load(f'experiments/{folder}/evaluation/summary.json')['int8']
      for key,folder in [('v1','baseline_5k'),('v2','baseline_v2'),('v3','baseline_v3')]}
AB={key:load(f'experiments/zstd_ab_finetune/{folder}/test_summary.json')
    for key,folder in [('A','ft_A_lambda0'),('B03','ft_B_lambda0.0003'),
                       ('B1','ft_B_lambda0.001'),('B3','ft_B_lambda0.003')]}
CURVES=load('experiments/zstd_ab_finetune/ab_curves.json')
JPEG=load('experiments/references/jpeg/evaluation/jpeg_summary.json')['curve']
JPEG_COMPARISON=load('experiments/zstd_ab_finetune/jpeg_comparison.json')
SELECTED=next(p for p in CURVES['comparisons']['B_lambda0.001'] if p['branch']=='int8')
ACTUAL=load('experiments/zstd_actual_size/results.json')
ACTUAL_POINT=next(p for p in ACTUAL['comparisons']['test'] if p['branch']=='int8')
VISUALS=load('presentation/assets/visual_results/metrics.json')



plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,
    'figure.facecolor':'#'+PAPER,'axes.facecolor':'#'+PAPER,
    'text.color':'#'+INK,'axes.labelcolor':'#'+INK,
    'axes.edgecolor':'#'+RULE,'xtick.color':'#'+MUTED,'ytick.color':'#'+MUTED,
    'axes.spines.top':False,'axes.spines.right':False,
    'grid.color':'#E0DBD1','legend.frameon':False,
    'lines.linewidth':2.5,'savefig.facecolor':'#'+PAPER,
})


def save_chart(fig,name):
    path=ASSETS/(name+'.png')
    fig.savefig(path,dpi=230,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    return path


def baseline_chart():
    fig,ax=plt.subplots(figsize=(8.7,4.7))
    for key,folder,color in [('v1','baseline_5k','969C91'),('v2','baseline_v2','A2804A'),('v3','baseline_v3',GREEN)]:
        hist=[p for p in load(f'experiments/{folder}/training/history.json') if 'val_psnr' in p]
        xx=[p['step']/1000 for p in hist]; yy=[p['val_psnr'] for p in hist]
        ax.plot(xx,yy,color='#'+color,marker='o',markersize=3.2,linewidth=2.8 if key=='v3' else 1.9)
        ax.text(xx[-1]+.55,yy[-1]-.05,key,color='#'+color,fontsize=14,weight='bold')
    ax.scatter([29],[31.823001289367674],s=85,color='#'+GREEN,zorder=6)
    ax.annotate('Selected checkpoint: 29k',xy=(29,31.823),xytext=(15,33.05),fontsize=12,
                arrowprops={'arrowstyle':'-','color':'#'+MUTED,'lw':1})
    ax.annotate('v2 instability',xy=(4,22.4),xytext=(8,23.0),fontsize=12,color='#876638',
                arrowprops={'arrowstyle':'-','color':'#A2804A','lw':1})
    ax.set(xlabel='Training updates (thousands)',ylabel='Validation PSNR (dB)',xlim=(0,33),ylim=(19.5,34))
    ax.grid(axis='y',linewidth=.7);ax.set_axisbelow(True)
    return save_chart(fig,'editorial_baseline_history')


def comparison_chart():
    fig,ax=plt.subplots(figsize=(9.0,5.15))
    a=CURVES['curves']['A_lambda0']
    b=[p for p in CURVES['curves']['B_lambda0.001'] if p['bpp']>=.3]
    j=[p for p in JPEG if .3<=p['bpp']<=1.85]
    ax.plot([p['bpp'] for p in j],[p['psnr_mean'] for p in j],ls='--',color='#91968E',marker='.',label='JPEG reference',lw=2.1)
    ax.plot([p['bpp'] for p in a],[p['psnr'] for p in a],color='#'+INK,marker='o',markersize=5,label='A: fine-tuned MSE control')
    ax.plot([p['bpp'] for p in b],[p['psnr'] for p in b],color='#'+RED,marker='s',markersize=6,label='B: rate-aware, λ = 0.001',lw=3)
    ax.scatter([BASE['v3']['bpp_after_zstd']],[BASE['v3']['psnr_mean']],marker='^',s=110,
               color='#'+GREEN,zorder=8,label='v3: selected starting baseline')
    ax.annotate('v3',xy=(BASE['v3']['bpp_after_zstd'],BASE['v3']['psnr_mean']),
                xytext=(1.28,34.0),fontsize=13,color='#'+GREEN,
                arrowprops={'arrowstyle':'-','color':'#'+GREEN,'lw':1})
    xb=AB['B1']['int8']['bpp_after_zstd']; yb=AB['B1']['int8']['psnr_mean']
    xa=SELECTED['reference_bpp_at_same_psnr']
    ax.annotate('',xy=(xb,yb),xytext=(xa,yb),arrowprops={'arrowstyle':'<->','color':'#'+RED,'lw':1.4})
    ax.annotate('Equal PSNR',xy=((xb+xa)/2,yb),xytext=(.78,30.3),ha='center',fontsize=12,color='#'+RED,
                arrowprops={'arrowstyle':'-','color':'#'+RED,'lw':.8})
    ax.set_xscale('log');ax.set_xticks([.3,.5,.7,1,1.5]);ax.xaxis.set_major_formatter(ScalarFormatter());ax.minorticks_off()
    ax.set(xlabel='Complete file size (bits/pixel) ↓',ylabel='Test PSNR (dB) ↑',xlim=(.29,1.85),ylim=(25,37))
    ax.grid(linewidth=.65);ax.set_axisbelow(True);ax.legend(loc='lower right',fontsize=10.5,labelspacing=.8)
    return save_chart(fig,'editorial_rate_distortion')


def actual_size_chart():
    fig,ax=plt.subplots(figsize=(8.7,4.7))
    for arm,ink,label in [('A',INK,'A: MSE control'),('B',RED,'B: measured Zstd size')]:
        points=sorted((v['bpp_after_zstd'],v['psnr_mean'])
                      for k,v in ACTUAL['arms'][arm]['test'].items() if k.startswith('int8'))
        ax.plot([a for a,b in points],[b for a,b in points],color='#'+ink,
                marker='o',markersize=6,label=label)
    ax.set(xlabel='Measured Zstd file rate (bits/pixel)',ylabel='Mean test PSNR (dB)',
           xlim=(.70,1.62),ylim=(30.7,33.22))
    ax.grid(axis='y',linewidth=.7);ax.set_axisbelow(True)
    ax.legend(loc='lower right',fontsize=12)
    return save_chart(fig,'actual_zstd_rate_distortion')


CHART={'baseline':baseline_chart(),'comparison':comparison_chart(),'measured':actual_size_chart()}
cairosvg.svg2png(url=str(ASSETS/'eniso.svg'),write_to=str(ASSETS/'eniso.png'),output_width=900)

prs=Presentation();prs.slide_width=Inches(13.333333);prs.slide_height=Inches(7.5)
prs.core_properties.title='Zstd-Optimized Autoencoder — Architecture and Experimental Results'
prs.core_properties.author='Oussema Ben Ameur; Yacin Ben Kacem'
prs.core_properties.subject='ENISo • Academic year 2026–2027'
SLIDES=[]


def color(c):return RGBColor.from_string(c)


def no_effect(obj):
    obj._element.spPr.append(OxmlElement('a:effectLst'))
    style=obj._element.find(qn('p:style'))
    if style is not None:
        ref=style.find(qn('a:effectRef'))
        if ref is not None:ref.set('idx','0')


def rect(s,x,y,w,h,fill=PAPER,stroke=None,kind=MSO_SHAPE.RECTANGLE):
    obj=s.shapes.add_shape(kind,Inches(x),Inches(y),Inches(w),Inches(h))
    obj.fill.solid();obj.fill.fore_color.rgb=color(fill)
    if stroke:obj.line.color.rgb=color(stroke);obj.line.width=Pt(.8)
    else:obj.line.fill.background()
    no_effect(obj);return obj


def text(s,value,x,y,w,h,size=20,ink=INK,bold=False,font=FONT,align=PP_ALIGN.LEFT):
    obj=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=obj.text_frame
    tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=Inches(.01)
    tf.margin_top=tf.margin_bottom=Inches(.01)
    for i,v in enumerate(str(value).split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=v;p.alignment=align
        p.font.name=font;p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color(ink)
        p.space_after=Pt(4)
    return obj


def line(s,x1,y1,x2,y2,ink=RULE,width=.9):
    obj=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
    obj.line.color.rgb=color(ink);obj.line.width=Pt(width);no_effect(obj);return obj


def image(s,path,x,y,w,h):
    with Image.open(path) as im:iw,ih=im.size
    scale=min(w/iw,h/ih);ww,hh=iw*scale,ih*scale
    return s.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),Inches(ww),Inches(hh))


def arrow(s,x,y,reverse=False):
    text(s,'←' if reverse else '→',x,y,.45,.5,27,MUTED,align=PP_ALIGN.CENTER)


def tag(s,value,x,y,w=2.7,ink=RED):text(s,value.upper(),x,y,w,.25,10.5,ink,True)


def rule_note(s,value):
    line(s,.67,6.43,12.65,6.43)
    tag(s,'Note',.7,6.61,1.2)
    text(s,value,1.97,6.54,10.65,.48,17)


def stage(s,title,body,x,y,w=2.5,h=1.25,accent=INK,fill=None):
    if fill:rect(s,x,y,w,h,fill)
    line(s,x,y,x+w,y,accent,2)
    text(s,title,x+.1,y+.15,w-.2,.5,21,accent,True)
    text(s,body,x+.1,y+.73,w-.2,h-.74,17,MUTED)


def table(s,headers,rows,x=.7,y=1.95,w=11.95,widths=None,row_h=.75,size=18,highlight=None,links=None):
    widths=widths or [w/len(headers)]*len(headers);xx=x
    for header,cw in zip(headers,widths):
        text(s,header.upper(),xx+.08,y,cw-.16,.44,11.5,MUTED,True);xx+=cw
    line(s,x,y+.49,x+w,y+.49,INK,1.3)
    for i,row in enumerate(rows):
        yy=y+.52+i*row_h
        if i==highlight:rect(s,x,yy,w,row_h,BLUSH)
        xx=x
        for k,(value,cw) in enumerate(zip(row,widths)):
            obj=text(s,value,xx+.08,yy+.12,cw-.16,row_h-.18,size,
                     RED if i==highlight else INK,bold=(k==0 or i==highlight))
            if links and k==0 and i in links:
                run=obj.text_frame.paragraphs[0].runs[0]
                obj.click_action.hyperlink.address=links[i]
                run.font.color.rgb=color(RED);run.font.underline=False
            xx+=cw
        line(s,x,yy+row_h,x+w,yy+row_h)
    return y+.52+len(rows)*row_h


def big_number(s,value,label,x,y,w=3.2,ink=RED,size=43):
    text(s,value,x,y,w,.85,size,ink,True)
    text(s,label,x,y+.94,w,1.0,19)


def slide(title,section,notes,sources=(),dark=False):
    s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid()
    s.background.fill.fore_color.rgb=color(PAPER)
    if not dark:
        tag(s,section,.7,.3,10)
        text(s,title,.67,.79,11.7,.9,32 if len(title)<56 else 29,INK,False,SERIF)
        image(s,ASSETS/'eniso.png',12.02,.2,.63,.7)
    line(s,.7,7.1,12.65,7.1,RULE)
    text(s,'ENISo  /  Oussema Ben Ameur & Yacin Ben Kacem',.7,7.18,9.8,.19,9,MUTED)
    text(s,f'{len(prs.slides):02d}',12.13,7.12,.52,.3,13,RED,True,align=PP_ALIGN.RIGHT)
    source_urls=[p if p.startswith('http') else SNAPSHOT+p for p in sources]
    s.notes_slide.notes_text_frame.text=notes+'\n\nSources:\n'+'\n'.join(source_urls)
    SLIDES.append({'number':len(prs.slides),'title':title,'section':section,'notes':notes,'sources':list(sources)})
    return s


# 01 / A new cover: white background, serif title and an abstract bottleneck illustration.
s=slide('Zstd-Optimized Autoencoder','Academic project',
    'Introduce the two authors and Dr Mehrez Abdellaoui. The study uses an implemented residual autoencoder, selects its best reconstruction checkpoint as the baseline, and retains JPEG as an external reference. Only then do we test compression-aware fine-tuning. Class and academic year follow the project specification.',
    ['Cahier_OussemaBenAmeur_YacinBenKacem.pdf'],True)
tag(s,'ENISo  /  Applied Computer Science 3.1',.72,.65,9,INK)
text(s,'Zstd-Optimized\nAutoencoder',.68,1.57,7.0,1.93,45,INK,False,SERIF)
text(s,'Neural image compression with Zstandard',.72,3.82,7.0,.95,24,MUTED)
tag(s,'Authors',.74,5.2,4,MUTED)
text(s,'Oussema Ben Ameur\nYacin Ben Kacem',.72,5.62,6.3,.93,24,INK)
image(s,ASSETS/'eniso.png',11.12,.46,1.4,1.52)
for i,h in enumerate([2.2,1.6,1.05,.55,1.05,1.6,2.2]):
    x=7.15+i*.77;y=3.3-h/2
    fill=RED if i==3 else ['D6E1D7','B3C6B7','87A58D','B54439','87A58D','B3C6B7','D6E1D7'][i]
    for off in [.10,.05,0]:rect(s,x+off,y-off,.38,h,fill,'8EA394')
text(s,'Encoder  →  latent  →  decoder',7.2,4.66,5.2,.4,18,MUTED,align=PP_ALIGN.CENTER)
tag(s,'Academic supervisor',7.3,5.65,4,MUTED)
text(s,'Dr Mehrez Abdellaoui',7.28,6.03,5.0,.5,24,INK)
text(s,'2026–2027',.75,6.71,4,.25,12,MUTED)

# 02 / The outline mirrors the measured decisions.
s=slide('Presentation outline','Outline',
    'The presentation contains 20 slides. We first position the problem in the literature, then describe our model and shared setup, follow the experimental sequence and baseline selection, and conclude with the controlled A/B evidence. The state-of-the-art material is context, not an additional set of reproduced benchmarks.')
for i,(title,desc) in enumerate([
    ('Problem and related work','Neural preprocessing for Zstd; related rate–distortion methods.'),
    ('Experimental setup and architecture','Dataset, environment, hardware and residual autoencoder.'),
    ('Baseline training and fine-tuning','v1 → v2 → v3; then entropy and Zstd file-size A/B studies.'),
    ('Results and limitations','Quality–size gain, JPEG context and latent statistics.'),
]):
    yy=1.99+i*1.04
    text(s,f'0{i+1}',.74,yy,.75,.6,29,RED,False,SERIF)
    text(s,title,1.8,yy,10.6,.47,25,INK,True)
    text(s,desc,1.82,yy+.55,10.5,.36,18,MUTED)

# 03 / Problem statement and compression pipeline.
s=slide('Zstd-oriented neural image compression','01 / Problem',
    'The objective is more effective image compression using Zstd after a learned neural transform. An encoder maps the input image into latent values; those values are quantized to int8 and compressed by Zstd. We fine-tune the autoencoder so that the latents are easier for the fixed Zstd codec to compress while maintaining reconstruction quality. The decoder reconstructs an approximate image after Zstd decompression and dequantization. The overall codec is lossy; Zstd itself restores the quantized bytes exactly. We compare entropy-based fine-tuning with a follow-up using measured Zstd file sizes and finite-difference gradient estimates. Both are evaluated using measured Zstd files.',
    ['Cahier_OussemaBenAmeur_YacinBenKacem.pdf','zae/model.py','zae/codec.py','zae/losses.py'])
text(s,'Improve compression by learning a representation\nthat Zstd can encode efficiently.',.78,1.95,11.8,1.0,27,INK)
for title,body,x,w in [('Input image','RGB pixels',.75,2.0),('Fine-tuned autoencoder','Encoder produces latent values',3.15,3.55),('Quantization','int8 latent symbols',7.05,2.2),('Zstd','Compressed latent file',9.65,2.9)]:
    stage(s,title,body,x,3.55,w,1.6,accent=RED if title=='Fine-tuned autoencoder' else INK)
for x in [2.73,6.64,9.23]:arrow(s,x,4.15)
text(s,'Fine-tuning balances reconstruction quality and latent compressibility.',.8,5.72,11.8,.56,22)
rule_note(s,'Evaluate file size and reconstruction quality against the selected autoencoder baseline and JPEG.')

# 04 / Closely related learned-compression papers.
s=slide('Related work: learned image compression','01 / Related work',
    'Ballé, Laparra and Simoncelli (ICLR 2017) jointly optimize an autoencoder and a rate estimate, using a continuous quantization relaxation. Ballé et al. (ICLR 2018) introduce a scale hyperprior to improve the probability model of quantized latents. Minnen, Ballé and Toderici (NeurIPS 2018) combine autoregressive and hierarchical priors for entropy coding. These papers develop general learned image codecs and probability models. Our study uses the same rate–distortion principle with a specific deployment constraint: the quantized representation is stored with a fixed Zstd codec. Our entropy term is a training approximation; all reported rates use real Zstd files. These are related works, not reproduced benchmark runs.',
    [PAPERS['Balle2017'],PAPERS['Balle2018'],PAPERS['Minnen2018']])
table(s,['Paper','Title','Method'],[
    ['Ballé et al. / ICLR 2017','End-to-end Optimized\nImage Compression','Autoencoder with a joint\nrate–distortion objective.'],
    ['Ballé et al. / ICLR 2018','Variational Image Compression\nwith a Scale Hyperprior','Learned side information models\nthe latent distribution.'],
    ['Minnen et al. / NeurIPS 2018','Joint Autoregressive and Hierarchical\nPriors for Learned Image Compression','Context and hierarchical priors\nimprove entropy coding.'],
],widths=[3.1,4.6,4.25],row_h=1.13,size=17,
    links={0:PAPERS['Balle2017'],1:PAPERS['Balle2018'],2:PAPERS['Minnen2018']})
rule_note(s,'We test a general entropy penalty and an measured-size objective with a fixed int8 + Zstd codec.')

# 06 / Setup, hardware and experiment tooling remain explicit.
s=slide('Dataset and training environment','02 / Experimental setup',
    'DIV2K uses 780 training, 20 internal validation and 100 held-out test images. Training samples 256-square random crops; in-training validation uses 512-square center crops; final evaluation uses full-resolution images. Earlier runs use batch 16; the new measured-size run uses batch 8. Archived environments supply software and hardware provenance for the earlier experiments; the new run was measured on this RTX 4050 Laptop GPU with 6 GB VRAM and about 16 GB system RAM, Python 3.12.14, PyTorch 2.13 and CUDA 13.0. Its total runtime was 32 minutes 58 seconds. Hydra supplies inherited presets and overrides; MLflow records parameters, metrics, environments, checkpoints and run lineage.',
    ['documentation/usage.md','experiments/baseline_v3/training/environment.json','experiments/zstd_actual_size/B/environment.json','experiments/zstd_actual_size/results.json','zae/tracking.py'])
table(s,['Shared protocol','Setting'],[
    ['DIV2K','780 train / 20 validation / 100 test'],
    ['Training','Adam; batch 16 earlier / 8 new; 256² crops'],
    ['New-run hardware','RTX 4050: 6 GB VRAM; ≈16 GB RAM'],
    ['New-run software','Python 3.12; PyTorch 2.13; CUDA 13.0'],
],x=.72,y=2.0,w=7.05,widths=[2.05,5.0],row_h=.78,size=18)
line(s,8.25,2.02,8.25,5.8,RED,2)
tag(s,'Hydra / configuration',8.6,2.1,4.0)
text(s,'YAML presets + inheritance\nCLI overrides; resolved settings',8.59,2.6,4.0,1.04,19)
tag(s,'MLflow / experiment tracking',8.6,4.05,4.0)
text(s,'Metrics, configs and environment\nCheckpoints, plots and run lineage',8.59,4.55,4.0,1.05,19)
rule_note(s,'Measure complete file bpp plus PSNR / SSIM on the same 100 full-resolution test images.')

# 05 / The main architecture is readable at slide size; full detail remains in the separate figure.
s=slide('Baseline autoencoder architecture','02 / Our model',
    'We implemented a residual convolutional autoencoder and kept its architecture unchanged across v1, v2, v3 and A/B fine-tuning. The encoder uses four 3×3 stride-2 convolutions, each with a residual block at 128 channels, then a LeakyReLU and 128-to-64 latent head. The decoder begins with a 64-to-128 convolution and a residual block, uses three hidden Conv-to-PixelShuffle stages with residual blocks, then a final RGB PixelShuffle stage. LeakyReLU slope is 0.2. Each residual block adds its input to the output of activation, convolution, activation, convolution; there are no normalization layers. For a 256×256 crop the latent is 64×16×16. Baseline training uses continuous latents and MSE; symmetric int8 quantization and Zstd apply during file evaluation.',
    ['zae/model.py','zae/codec.py','experiments/baseline_v3/training/model_summary.txt'])
for title,body,x,w in [('RGB image','3 × 256 × 256',.75,2.05),('Residual encoder','4 downsampling stages',3.25,2.7),('Latent z','64 × 16 × 16',6.4,2.28),('PixelShuffle decoder','4 upsampling stages\n3 × 256 × 256 RGB',9.13,3.42)]:
    stage(s,title,body,x,2.25,w,1.54,RED if title=='Latent z' else INK,BLUSH if title=='Latent z' else None)
for xx in [2.84,5.99,8.72]:arrow(s,xx,2.85)
text(s,'Residual block',.78,4.38,5.5,.4,22,INK,True)
text(s,'y = x + F(x)',.78,4.95,5.6,.6,32,RED,False,SERIF)
text(s,'F: activation → Conv → activation → Conv',.8,5.68,5.7,.45,17,MUTED)
line(s,6.55,4.4,6.55,6.1)
text(s,'PixelShuffle(2)',7.0,4.38,5.5,.4,22,INK,True)
text(s,'[4C, h, w] → [C, 2h, 2w]',7.0,4.99,5.5,.58,25,GREEN,True)
text(s,'LeakyReLU 0.2  /  128 hidden channels  /  4.74 M parameters',7.0,5.68,5.5,.5,16,MUTED)
rule_note(s,'We implemented this autoencoder and selected its v3 checkpoint as the baseline.')

# 07 / Chronology in a table, as requested.
s=slide('Experiment sequence','03 / Experiments',
    'The order is v1, v2 and its calibration ablation, v3 selection, direct-Zstd gradient probing, matched entropy A/B fine-tuning, and a completed Zstd file-size A/B follow-up. Calibration reuse of v1 weights is an evaluation ablation rather than a new training run. V2 exposes a high-learning-rate spike. V3 improves stability and reconstruction and becomes the learned baseline; validation chooses its 29k checkpoint. The random-direction gradient diagnostic then motivates the differentiable entropy method. JPEG remains the external benchmark throughout the recorded comparisons. Calendar dates are not inferred.',
    ['experiments/baseline_5k/README.md','experiments/baseline_v2/README.md','experiments/baseline_v3/README.md','experiments/zstd_finite_difference/review.md','experiments/zstd_ab_finetune/README.md'])
table(s,['Order','Trial','Observation','Decision'],[
    ['01','v1 / 5k updates','Pipeline works; weak reconstruction.','Improve training throughput.'],
    ['02','v2 + calibration','Faster training; LR spike; scales matter.','Lower LR; improve stability.'],
    ['03','v3 / 30k updates','Stronger, stable reconstruction.','Select v3; freeze step-29k weights.'],
    ['04','Direct Zstd probe','File-size gradient is dominated by noise.','Use noise + entropy surrogate.'],
    ['05','Estimated-cost A/B','Estimated storage cost; real Zstd evaluation.','14.8% interpolated saving at 31.82 dB.'],
    ['06','Zstd file-size A/B','Measured Zstd loss; 16 paired probes.','Modest gain; 3.2% estimated saving.'],
],widths=[.7,2.5,4.9,3.85],row_h=.58,size=16,highlight=5)
rule_note(s,'The baseline is established first; compression-aware fine-tuning is the follow-up experiment.')

# 08 / A validation plot explains selection; the table reports test outcomes separately.
s=slide('Baseline training and selection','03 / Baseline selection',
    'The chart shows measured internal-validation PSNR against training updates. V1 has 5k float32 updates and an input-decoding bottleneck. V2 caches images, uses bf16/channels-last/cuDNN tuning and trains 15k updates; peak LR 5e-4 causes a spike near step 4,050. V3 inherits the throughput and whole-image calibration changes, lowers peak LR to 3e-4, adds torch.compile and an extreme-gradient guard, and reaches 30k updates in 47.9 minutes with zero skipped updates. Highest validation PSNR within v3 selects step 29k. The table reports subsequent full-test int8+Zstd outcomes. Test PSNR improves by 5.63 dB over v1 while bpp falls by about 10%. These runs change several settings together, so the graph is not a one-factor attribution. A separate same-v1-weights calibration ablation reduces 1.700 to 1.611 bpp, motivating frozen scales.',
    ['experiments/baseline_5k/training/history.json','experiments/baseline_v2/training/history.json','experiments/baseline_v3/training/history.json','experiments/baseline_v3/training/training_summary.json','experiments/baseline_v3/evaluation/summary.json','experiments/baseline_v2/README.md'])
image(s,CHART['baseline'],.68,1.9,7.65,4.27)
tag(s,'Full-test results',8.68,2.0,3.6)
table(s,['Run','PSNR','bpp'],[
    ['v1','27.42','1.700'],['v2','29.67','1.591'],['v3','33.05','1.531'],
],x=8.61,y=2.48,w=4.02,widths=[1.0,1.65,1.37],row_h=.61,size=18,highlight=2)
text(s,'+5.63 dB',8.69,4.98,3.9,.68,35,RED,True)
text(s,'Test PSNR gain over v1',8.7,5.82,3.9,.42,18)
rule_note(s,'Select v3’s step-29k weights and frozen scales. Keep JPEG as the external codec reference.')

# 09 / Explain exactly what replaces the unavailable compressor derivative.
s=slide('Training when file size has no gradient','03 / Non-differentiable compression',
    'Quantization and Zstd return discrete byte counts. Zstd is not a differentiable PyTorch operation and supplies no ordinary backpropagation gradient. In experiments 4 and 6 we treat the codec as a black box. Starting from a latent, add a small random perturbation and subtract the same perturbation, quantize and compress both variants, then compare the complete file sizes. The size difference together with the perturbation direction estimates a gradient: it favors moving toward the smaller-file variant. Average over pairs, convert from symbol units to latent units, and backpropagate the estimate through the encoder. This targets Gaussian-smoothed size, not an exact derivative of discrete Zstd bytes, and does not guarantee that each optimizer step reduces file size. Experiment 4 used four paired directions and found very noisy estimates; it was a diagnostic, not a completed successful A/B training run. Experiment 6 used sixteen pairs, a smaller rate weight, common trained v3 weights and quantization-aware reconstruction in a matched A/B run. More pairs reduce sampling noise but do not eliminate it. Experiment 5 instead differentiates an approximate storage cost based on entropy and measures Zstd size separately. The reconstruction term uses ordinary backpropagation through the encoder and decoder in both fine-tuning studies; the size term directly supplies an encoder gradient only.',
    ['zae/losses.py','train.py','experiments/zstd_finite_difference/review.md',
     'experiments/zstd_ab_finetune/config.yaml','experiments/zstd_actual_size/PROTOCOL.md'])
text(s,'Zstd returns discrete byte counts: ordinary backpropagation cannot pass through it.',
     .8,1.91,11.8,.72,23,INK)
table(s,['Experiment','How do we obtain a training gradient?','What happened?'],[
    ['4 / Size probe','Compress z + noise and z − noise;\nuse the byte difference to estimate a gradient.',
     '4 paired directions;\nvery noisy estimate.'],
    ['5 / Estimated cost','Differentiate an approximate storage cost\n(entropy); measure Zstd size separately.',
     'Backpropagate through\nthe storage-cost estimate.'],
    ['6 / File-size study','Use the paired-compression estimate again;\nbackpropagate it through the encoder.',
     '16 paired directions;\nfine-tune; smaller weight.'],
],y=2.75,widths=[2.3,6.4,3.25],row_h=.9,size=18,highlight=2)
rule_note(s,'Zstd is never differentiated: experiments 4/6 estimate gradients; experiment 5 differentiates a proxy.')

# 10 / Three distinct references: v3 start, A matched-training control, JPEG codec.
s=slide('First fine-tuning protocol','03 / Controlled A/B experiment',
    'V3 is the selected learned starting baseline. A is the reconstruction-only fine-tuning control, given the same additional training as B. JPEG is the independent external codec curve. Both neural fine-tunes start from the identical v3 step-29k weights with fresh Adam, the same seed, crop stream, batch 16, schedule, quantization noise, scales and codec. Each gets exactly 5,000 updates with early stopping disabled; last.pt is evaluated. The LR warms up for 200 steps and decays from 1e-4 to 1e-5. Only B has a nonzero rate penalty.',
    ['experiments/zstd_ab_finetune/config.yaml','experiments/zstd_ab_finetune/README.md'])
table(s,['Controlled element','A / reconstruction control','B / compression-aware'],[
    ['Starting model','Selected v3, step 29k','Same v3 checkpoint'],
    ['Further training','5,000 updates; batch 16','Same budget and crop stream'],
    ['Quantization simulation','Uniform noise; frozen scales','Identical'],
    ['Training loss','MSE','MSE + λ × estimated coding cost'],
    ['Stored-file evaluation','Fixed int8 + Zstd; last.pt','Identical'],
],widths=[3.0,4.55,4.4],row_h=.72,size=18,highlight=3)
rule_note(s,'The first study uses an entropy estimate for training; evaluation always measures Zstd file sizes.')

# 11 / All fine-tuning trials remain visible as a compact experiment table.
s=slide('First fine-tuning results','04 / Fine-tuning results',
    'These are the four recorded fine-tuning configurations at quantizer multiplier 1, all evaluated after the same 5,000 additional updates. Measured complete int8+Zstd files determine rate; PSNR and SSIM come from the same 100 full-resolution images. Lambda 0.001 is a useful compromise, not the maximum-quality run. Comparing it only to the base-step A point mixes quality and bitrate changes; the following curve comparison gives A its own coarser-quantization sweep.',
    ['experiments/zstd_ab_finetune/ft_A_lambda0/test_summary.json','experiments/zstd_ab_finetune/ft_B_lambda0.0003/test_summary.json','experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json','experiments/zstd_ab_finetune/ft_B_lambda0.003/test_summary.json'])
table(s,['Run','λ','Zstd bpp ↓','PSNR / dB ↑','SSIM ↑'],[
    ['A','0','1.570','33.09','0.918'],['B','0.0003','0.983','32.76','0.911'],
    ['B / selected','0.001','0.735','31.82','0.898'],['B','0.003','0.600','30.04','0.866'],
],widths=[2.65,2.1,2.4,2.6,2.2],row_h=.84,size=23,highlight=2)
text(s,'Lower bitrate comes with a quality tradeoff; equal-quality comparison is the next step.',.8,6.15,11.8,.45,19,MUTED)

# 12 / The strongest result is plotted against both learned and classical references.
s=slide('Rate–distortion comparison','04 / Results',
    'The figure contains measured A and selected-lambda B operating points, the original selected v3 point, and the measured conventional JPEG reference curve. A gets step multipliers 1,2,4,8,16,32; selected B also has a full sweep, while the plot focuses on the useful range. At B lambda 0.001, multiplier 1, measured test PSNR is 31.815383 dB and measured rate is 0.735242 bpp. A needs 0.863085 bpp at the same PSNR by linear interpolation in log bpp: a 14.812% saving. At the same selected PSNR, interpolated JPEG needs 0.705936 bpp, so B still uses 4.151% more bits than this JPEG benchmark. These are matched-quality comparisons at the selected point. The lower B rate relative to the unswept v3 point is not presented as an equal-quality gain, since their PSNR differs. Modern literature methods are not plotted or claimed to be outperformed.',
    ['experiments/zstd_ab_finetune/ab_curves.json','experiments/zstd_ab_finetune/jpeg_comparison.json','experiments/references/jpeg/evaluation/jpeg_summary.json','experiments/baseline_v3/evaluation/summary.json'])
image(s,CHART['comparison'],.67,1.83,8.38,4.47)
line(s,9.21,2.01,9.21,6.06,RED,2)
big_number(s,'14.8%','Fewer bits than A\nat 31.82 dB PSNR',9.5,2.03,3.02,size=42)
text(s,'A: 0.863 → B: 0.735 bpp',9.49,4.13,3.02,.62,19,RED,True)
text(s,'JPEG: 0.706 bpp\nB remains 4.2% larger.',9.49,5.03,3.04,1.05,18)
rule_note(s,'100 test images; real complete file bytes. Matched-quality A / JPEG rates are interpolated.')

# 14 / Measured compressed bytes supply the loss and its paired size probes.
s=slide('Fine-tuning with Zstd file size','05 / Measured-size experiment',
    'This follow-up uses the existing ZstdSizeLoss custom autograd function. Forward returns measured complete int8+Zstd file bpp, including the header. Backward compresses paired Gaussian perturbations and estimates the gradient of Gaussian-smoothed size; it is not an exact derivative through Zstd bytes and uses no entropy proxy. Both arms start from the same v3 step-29k checkpoint, use the same seed, crop stream, quantization noise, frozen scales and Zstd settings. Both train for 2,000 updates with batch 8, float32, fresh Adam, a 100-step warmup and LR 1e-4 to 1e-5. A has zero rate weight; B uses 0.0001, sigma one symbol and 16 paired directions. Final last.pt weights are evaluated. B makes 528,000 compressions across training. This was run in the ml environment on the RTX 4050 6 GB; total runtime was 32 minutes 58 seconds, with zero skipped updates.',
    ['experiments/zstd_actual_size/PROTOCOL.md','experiments/zstd_actual_size/config.yaml','experiments/zstd_actual_size/results.json','zae/losses.py'])
table(s,['Controlled element','A / reconstruction control','B / Zstd file-size penalty'],[
    ['Starting point','v3 step-29k weights','Identical checkpoint'],
    ['Training budget','2,000 updates; batch 8; float32','Identical budget and crop stream'],
    ['Reconstruction path','Uniform noise; frozen scales','Identical'],
    ['Loss','MSE','MSE + 0.0001 × real Zstd bpp'],
    ['Rate gradient','None','16 paired probes; σ = 1 symbol'],
],widths=[3.0,4.55,4.4],row_h=.72,size=18,highlight=3)
rule_note(s,'Measured bytes define the loss; paired size changes estimate the gradient sent to the encoder.')

# 15 / Quantized test measurements and the matched control curve.
s=slide('Zstd file-size experiment: results','05 / Measured-size results',
    'Both final checkpoints were evaluated on all 100 full-resolution test images with step multipliers 1,2,4,8, plus float32 diagnostics. At multiplier one, A uses 1.539971 bpp at 33.056737 dB and SSIM 0.916869. B uses 1.423178 bpp at 33.039142 dB and SSIM 0.916263. Complete files total 54,573,285 bytes for A and 50,434,377 for B: a 7.584% size reduction with a 0.017595 dB PSNR decrease, not an equal-quality saving. Interpolation against the PSNR frontier estimates 3.23% fewer bits at matched PSNR; across comparable B points the estimate is about 3.2%. The equal-size PSNR gain at multiplier one is only 0.0126 dB, and SSIM is slightly below the reference there. With one seed and coarse steps this is preliminary evidence. All 1,200 validation/test latent round-trip checks passed. The curves use measured Zstd bytes; reconstructed-PNG diagnostic encoding is not the compressed rate.',
    ['experiments/zstd_actual_size/results.json','experiments/zstd_actual_size/A/test_summary.json','experiments/zstd_actual_size/B/test_summary.json','experiments/zstd_actual_size/README.md'])
image(s,CHART['measured'],.67,1.91,7.95,4.34)
table(s,['×1','Zstd bpp','PSNR / dB'],[
    ['A','1.5400','33.0567'],['B','1.4232','33.0391'],
],x=8.88,y=2.05,w=3.75,widths=[.65,1.5,1.6],row_h=.65,size=17,highlight=1)
big_number(s,'7.58%','Smaller files at ×1\nPSNR decrease: 0.0176 dB',8.98,4.35,3.5,size=38)
rule_note(s,'About 3.2% fewer bits at matched PSNR by interpolation; one seed and coarse curves limit certainty.')

# Visual results from saved fine-tuned weights, with a shared error-map scale.
def reconstruction_slide(name, title, rows):
    entry=VISUALS['images'][name]
    s=slide(title,'05 / Fine-tuned visual results',
        f'These are measured reconstructions of held-out DIV2K image {name}.png from the Zstd file-size study. '
        'Both models have 2,000 updates from the common v3 checkpoint. The original and reconstruction panels show '
        'identical 384-square center crops from full-resolution encoding and decoding. Reconstructions are produced '
        'by quantizing, serializing, Zstd-compressing, decompressing, dequantizing and decoding, then rounding to RGB8. '
        'The reported PSNR and bpp refer to the whole image, not the crop. Error is the mean absolute RGB difference '
        'in 8-bit intensity units, displayed with the same magma scale from 0 to 32 in every panel; dark means smaller '
        'error, bright means larger error, and values above 32 saturate. No panel is normalized independently. '
        'Rows A and B denote different fine-tuning runs. Rows B ×1 and B ×8 denote the same trained model with '
        'different quantizer steps, not additional training runs. These examples illustrate individual images and '
        'do not replace the 100-image aggregate comparison.',
        ['presentation/assets/visual_results/metrics.json','presentation/build_visual_results.py',
         'experiments/zstd_actual_size/A/test_per_image.csv','experiments/zstd_actual_size/B/test_per_image.csv'])
    for label,x in [('Original',2.6),('Reconstruction',5.95),('Absolute RGB error',9.3)]:
        tag(s,label,x,1.88,2.8,INK)
    image(s,ASSETS/'visual_results/error_scale.png',9.32,2.07,2.65,.23)
    for index,(key,label,setting) in enumerate(rows):
        yy=2.33+index*2.06
        values=entry['trials'][key]
        text(s,label,.78,yy+.13,1.8,.48,21,RED if key.startswith('B') else INK,True)
        text(s,setting,.8,yy+.67,1.8,.38,16,MUTED)
        text(s,f"{values['psnr_db']:.2f} dB\n{values['bpp']:.3f} bpp",.8,yy+1.08,1.8,.66,18,INK)
        for path,x in [(f'{name}_original.png',2.6),
                       (f'{name}_{key}_reconstruction.png',5.95),
                       (f'{name}_{key}_error.png',9.3)]:
            image(s,ASSETS/'visual_results'/path,x,yy,2.8,1.9)
    rule_note(s,f'{name}.png · 384² center crops; scores: full image. Error: mean RGB difference, fixed 0–32.')


reconstruction_slide('0801','Fine-tuned reconstructions: penguin',[
    ('A_x1','Fine-tuned A','λ = 0; step ×1'),
    ('B_x1','Fine-tuned B','λ = 0.0001; ×1'),
])
reconstruction_slide('0803','Fine-tuned reconstructions: flower',[
    ('A_x1','Fine-tuned A','λ = 0; step ×1'),
    ('B_x1','Fine-tuned B','λ = 0.0001; ×1'),
])
reconstruction_slide('0855','Quantization trial: portrait',[
    ('B_x1','Fine-tuned B','λ = 0.0001; ×1'),
    ('B_x8','Same B','λ = 0.0001; ×8'),
])

# 16 / Compare delivered codecs directly, without confusing unequal training budgets.
s=slide('Comparing the two training approaches','05 / Comparing the experiments',
    'The outputs are directly comparable: identical architecture, frozen quantizer, Zstd settings, full-resolution test images and metrics. At a comparable low bitrate, entropy B with lambda 0.001 at multiplier one uses 0.735242 bpp at 31.815383 dB, while measured-size B at multiplier eight uses 0.753726 bpp at 30.912739 dB. The older model produces both a smaller file and better reconstruction at these two measured points. It remains the selected compression result. The Zstd file-size model reaches higher quality at higher rates, so this is not a claim of domination at every quality. Training budgets differ: entropy uses 5,000 updates times batch 16, or 80,000 crops; measured-size uses 2,000 times batch 8, or 16,000 crops, plus the expensive size probes. Training precision and schedules also differ. We can rank the delivered compression outputs, but this does not isolate which loss method is better under equal conditions.',
    ['experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json','experiments/zstd_actual_size/B/test_summary.json','experiments/zstd_actual_size/config.yaml','experiments/zstd_ab_finetune/config.yaml'])
text(s,'Comparable low-bitrate operating points / same 100 test images',.78,1.88,11.8,.45,20,MUTED)
table(s,['Training method','Quantizer','Zstd bpp ↓','PSNR / dB ↑'],[
    ['Estimated cost (entropy) / λ = 0.001','×1','0.7352','31.8154'],
    ['Measured Zstd size / λ = 0.0001','×8','0.7537','30.9127'],
],x=.7,y=2.55,widths=[5.2,1.7,2.45,2.6],row_h=.9,size=21,highlight=0)
text(s,'The previous entropy model remains the selected compression result.',.8,5.25,11.8,.65,24,RED,True)
text(s,'The Zstd file-size study establishes a working measured-byte objective and a modest matched-control gain.',.8,6.0,11.8,.42,17,MUTED)
rule_note(s,'Outputs are comparable; budgets differ: 80,000 crops for entropy versus 16,000 for measured size.')

# 14 / State the answer with its practical limits, without another figure.
s=slide('Conclusions and limitations','06 / Conclusion',
    'V3 is the shared starting checkpoint and JPEG is the external reference. Entropy fine-tuning remains the selected compression result, with a 14.8% interpolated saving at 31.82 dB against its own A control. The new measured-size experiment uses real Zstd bytes in its loss and finite-difference gradients, with a preliminary approximately 3.2% saving at matched PSNR against its own A control. It is a completed training experiment, unlike the earlier four-direction diagnostic. Neither experiment provides an exact derivative through Zstd. One seed, coarse quantizer sweeps, one dataset and unequal budgets across methods limit interpretation. Repeat seeds, use denser curves and match budgets before attributing method superiority.',
    ['experiments/best/README.md','experiments/zstd_ab_finetune/README.md','experiments/zstd_actual_size/README.md','experiments/zstd_actual_size/results.json'])
for i,(title,desc) in enumerate([
    ('First approach: estimated cost','14.8% interpolated saving at 31.82 dB; still the selected compression result.'),
    ('Zstd file-size study','Real Zstd bytes drive training; about 3.2% estimated saving against its matched control.'),
    ('Next validation','Repeat seeds, densify curves and match training budgets before ranking loss methods.'),
]):
    yy=2.05+i*1.28
    text(s,f'0{i+1}',.75,yy,.7,.55,28,RED,False,SERIF)
    text(s,title,1.82,yy,10.7,.48,24,INK,True)
    text(s,desc,1.83,yy+.57,10.6,.62,18,MUTED)
rule_note(s,'A smaller file alone is insufficient: compare quality at matched rate, or rate at matched quality.')

# 15 / Requested formal closing.
s=slide('Thank you','ENISo',
    'Thank the audience, credit both authors and academic supervisor Dr Mehrez Abdellaoui, and invite questions about baseline selection, residual architecture, entropy versus measured-size gradients, and fair curve comparison.',
    ['https://commons.wikimedia.org/wiki/File:Logo_ENISo,_Tunisie.svg'],True)
tag(s,'ENISo  /  Academic project',.74,.66,9,INK)
text(s,'Thank you.',.68,1.75,9.5,1.15,58,INK,False,SERIF)
text(s,'Questions & discussion',.76,3.4,10,.7,28,MUTED)
image(s,ASSETS/'eniso.png',10.62,2.05,1.67,1.82)
text(s,'Oussema Ben Ameur  /  Yacin Ben Kacem',.76,5.08,11.4,.6,24,INK)
text(s,'Academic supervisor: Dr Mehrez Abdellaoui',.76,6.0,11.4,.6,24,MUTED)


# Authoring safeguards: facts and layout, without rerunning model training.
assert len(prs.slides)==20
assert abs(ACTUAL_POINT["bits_saved_at_same_psnr"]-0.03231272183949874)<1e-12
assert ACTUAL["arms"]["B"]["test"]["int8"]["images"]==100
assert abs(SELECTED['bits_saved_at_same_psnr']-.1481234883859871)<1e-12
assert abs(JPEG_COMPARISON['B_lambda0.001']['bits_ratio_vs_jpeg']-1.0415145304233515)<1e-12
slide3_words=sum(len(sh.text.split()) for sh in prs.slides[2].shapes if sh.has_text_frame)
assert slide3_words<=80,slide3_words
for entry in SLIDES:
    for path in entry['sources']:
        if not path.startswith('http'):assert (ROOT/path).is_file(),path
for i,s in enumerate(prs.slides,1):
    for sh in s.shapes:
        assert sh.left>=0 and sh.top>=0,(i,sh.name)
        assert sh.left+sh.width<=prs.slide_width+10,(i,'right overflow',sh.name)
        assert sh.top+sh.height<=prs.slide_height+10,(i,'bottom overflow',sh.name)

pptx=OUT/'Zstd_Optimized_Autoencoder_ENISo.pptx';prs.save(pptx)
notes=['# Speaker notes — Zstd-Optimized Autoencoder','',
       'Authors: Oussema Ben Ameur and Yacin Ben Kacem',
       'Academic supervisor: Dr Mehrez Abdellaoui',f'Source commit: {COMMIT}','',
       '20 slides, approximately 16–20 minutes. Problem and related work → experimental setup → architecture → baseline selection → fine-tuning results. '
       'V3 is the learned starting baseline; A is the matched additional-training control; JPEG is the external codec reference.','']
for e in SLIDES:
    notes += [f'## {e["number"]:02d}. {e["title"]}','',e['notes'],'','Sources:','']
    for p in e['sources']:notes.append(f'- [{p}]({p if p.startswith("http") else SNAPSHOT+p})')
    notes.append('')
(OUT/'speaker_notes.md').write_text('\n'.join(notes))
(OUT/'slide_manifest.json').write_text(json.dumps({
    'source_commit':COMMIT,'slide_count':20,'slide_3_visible_words':slide3_words,
    'design':{'style':'Editorial academic','background':PAPER,'ink':INK,'accent':RED,'heading_font':SERIF,'body_font':FONT},
    'measured_size_hardware':{'gpu':'NVIDIA RTX 4050 Laptop GPU','vram':'6 GB','system_ram':'approximately 16 GB','provenance':'Measured local run; archived environments retain prior-run provenance'},
    'reference_roles':{'v3':'Selected learned baseline and shared initialization','A':'Matched reconstruction-only fine-tuning control','JPEG':'External conventional codec benchmark'},
    'literature_sources':PAPERS,'slides':SLIDES},indent=2))
print(f'Created {pptx.name}: 20 slides; slide 3 contains {slide3_words} visible words.')
print('Verified result values, cited files and all element boundaries.')
