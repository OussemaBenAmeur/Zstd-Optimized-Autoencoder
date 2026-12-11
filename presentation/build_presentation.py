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
FIFTH_RUN=load('experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json')
FIFTH=FIFTH_RUN['int8']
ACTUAL=load('experiments/zstd_actual_size/results.json')
VISUALS=load('presentation/assets/visual_results/metrics.json')
JPEG=load('experiments/references/jpeg/evaluation/jpeg_summary.json')['curve']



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


def trial_comparison_chart():
    fig,ax=plt.subplots(figsize=(11.6,4.5))
    jpeg=JPEG
    assert all(p['images']==100 for p in JPEG)
    ax.plot([p['bpp'] for p in jpeg],[p['psnr_mean'] for p in jpeg],
            color='#828A84',ls='--',marker='o',markersize=4,lw=2,label='JPEG reference')
    for arm,ink,marker,label in [('A',INK,'o','Trial 6 A / reconstruction control'),
                               ('B',RED,'s','Trial 6 B / Zstd file-size penalty')]:
        points=sorted((v['bpp_after_zstd'],v['psnr_mean'])
                      for k,v in ACTUAL['arms'][arm]['test'].items() if k.startswith('int8'))
        ax.plot([x for x,y in points],[y for x,y in points],color='#'+ink,
                marker=marker,markersize=6,lw=2.4,label=label)
    ax.scatter([BASE['v3']['bpp_after_zstd']],[BASE['v3']['psnr_mean']],
               marker='*',s=190,color='#'+GREEN,edgecolor='white',linewidth=.7,
               zorder=8,label='v3 baseline / one operating point')
    ax.annotate('v3',xy=(BASE['v3']['bpp_after_zstd'],BASE['v3']['psnr_mean']),
                xytext=(1.47,34.25),color='#'+GREEN,fontsize=13,
                arrowprops={'arrowstyle':'-','color':'#'+GREEN,'lw':1})
    fifth=sorted((v['bpp_after_zstd'],v['psnr_mean'])
                 for key,v in FIFTH_RUN.items() if key.startswith('int8'))
    assert len(fifth)==6
    ax.plot([x for x,y in fifth],[y for x,y in fifth],marker='D',markersize=5,
            color='#8D7144',lw=2.2,zorder=7,label='Trial 5 B / λ = 0.001')
    all_points=fifth+[(p['bpp'],p['psnr_mean']) for p in jpeg]
    for arm in ['A','B']:
        all_points += [(v['bpp_after_zstd'],v['psnr_mean'])
                       for key,v in ACTUAL['arms'][arm]['test'].items() if key.startswith('int8')]
    ax.set_xscale('log')
    ax.set_xticks([.005,.02,.1,.5,1,3])
    ax.set_xticklabels(['0.005','0.02','0.1','0.5','1','3'])
    ax.set(xlabel='Compressed file rate (bits/pixel, log scale) ↓',ylabel='Mean test PSNR (dB) ↑',
           xlim=(min(x for x,y in all_points)*.8,max(x for x,y in all_points)*1.2),
           ylim=(min(y for x,y in all_points)-1,max(y for x,y in all_points)+1.5))
    ax.grid(linewidth=.65);ax.set_axisbelow(True)
    ax.legend(loc='upper left',fontsize=11,labelspacing=.65)
    return save_chart(fig,'zstd_trials_vs_jpeg')


CHART={'baseline':baseline_chart(),'trials':trial_comparison_chart()}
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
    'The presentation contains 15 slides. We first position the problem in the literature, then describe our model and shared setup, follow the experimental sequence and baseline selection, and conclude with the controlled A/B evidence. The state-of-the-art material is context, not an additional set of reproduced benchmarks.')
for i,(title,desc) in enumerate([
    ('Problem and related work','Neural preprocessing for Zstd; related rate–distortion methods.'),
    ('Experimental setup and architecture','Dataset, environment, hardware and residual autoencoder.'),
    ('Baseline training and fine-tuning','v1 → v2 → v3; then Zstd file-size fine-tuning.'),
    ('Experiments and visual results','Trial summary → zeroth-order optimization → reconstructions and error maps.'),
]):
    yy=1.99+i*1.04
    text(s,f'0{i+1}',.74,yy,.75,.6,29,RED,False,SERIF)
    text(s,title,1.8,yy,10.6,.47,25,INK,True)
    text(s,desc,1.82,yy+.55,10.5,.36,18,MUTED)

# 03 / Problem statement and compression pipeline.
s=slide('Zstd-oriented neural image compression','01 / Problem',
    'The objective is more effective image compression using Zstd after a learned neural transform. An encoder maps the input image into latent values; those values are quantized to int8 and compressed by Zstd. We fine-tune the autoencoder so that the latents are easier for the fixed Zstd codec to compress while maintaining reconstruction quality. The decoder reconstructs an approximate image after Zstd decompression and dequantization. The overall codec is lossy; Zstd itself restores the quantized bytes exactly. We optimize measured Zstd file size using zeroth-order gradient estimates and evaluate both file size and reconstruction quality.',
    ['Cahier_OussemaBenAmeur_YacinBenKacem.pdf','zae/model.py','zae/codec.py','zae/losses.py'])
text(s,'Improve compression by learning a representation\nthat Zstd can encode efficiently.',.78,1.95,11.8,1.0,27,INK)
for title,body,x,w in [('Input image','RGB pixels',.75,2.0),('Fine-tuned autoencoder','Encoder produces latent values',3.15,3.55),('Quantization','int8 latent symbols',7.05,2.2),('Zstd','Compressed latent file',9.65,2.9)]:
    stage(s,title,body,x,3.55,w,1.6,accent=RED if title=='Fine-tuned autoencoder' else INK)
for x in [2.73,6.64,9.23]:arrow(s,x,4.15)
text(s,'Fine-tuning balances reconstruction quality and latent compressibility.',.8,5.72,11.8,.56,22)
rule_note(s,'Evaluate file size and reconstruction quality against the selected autoencoder baseline and JPEG.')

# 04 / Closely related learned-compression papers.
s=slide('Related work: learned image compression','01 / Related work',
    'Ballé, Laparra and Simoncelli (ICLR 2017) jointly optimize an autoencoder and a rate estimate, using a continuous quantization relaxation. Ballé et al. (ICLR 2018) introduce a scale hyperprior to improve the probability model of quantized latents. Minnen, Ballé and Toderici (NeurIPS 2018) combine autoregressive and hierarchical priors for entropy coding. These papers develop general learned image codecs and probability models. Our study uses the same rate–distortion principle with a specific deployment constraint: the quantized representation is stored with a fixed Zstd codec. Our main experiment estimates a gradient from measured Zstd file sizes; all reported rates use real Zstd files. These are related works, not reproduced benchmark runs.',
    [PAPERS['Balle2017'],PAPERS['Balle2018'],PAPERS['Minnen2018']])
table(s,['Paper','Title','Method'],[
    ['Ballé et al. / ICLR 2017','End-to-end Optimized\nImage Compression','Autoencoder with a joint\nrate–distortion objective.'],
    ['Ballé et al. / ICLR 2018','Variational Image Compression\nwith a Scale Hyperprior','Learned side information models\nthe latent distribution.'],
    ['Minnen et al. / NeurIPS 2018','Joint Autoregressive and Hierarchical\nPriors for Learned Image Compression','Context and hierarchical priors\nimprove entropy coding.'],
],widths=[3.1,4.6,4.25],row_h=1.13,size=17,
    links={0:PAPERS['Balle2017'],1:PAPERS['Balle2018'],2:PAPERS['Minnen2018']})
rule_note(s,'Related work motivates rate–distortion training; our deployment uses a fixed int8 + Zstd codec.')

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
    ['04','Direct Zstd probe','File-size gradient is dominated by noise.','Try an estimated storage cost.'],
    ['05','Estimated-cost A/B','Estimated storage cost; real Zstd evaluation.','Record result; return to Zstd size.'],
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

# 09 / Only a compact record of the fine-tuning experiments.
s=slide('Fine-tuning experiments','04 / Experiment summary',
    'Experiment 4 is a diagnostic of estimating a file-size gradient with four paired Gaussian directions. Its estimates were very noisy; it is not a completed successful training sweep. Experiment 5 used an estimated storage cost and is retained only as a table entry: its selected operating point is 0.735242 bpp at 31.815383 dB. The project now focuses on experiment 6, where measured Zstd bytes define the rate penalty and zeroth-order estimates supply its encoder gradient. Both experiment-6 arms start from the common v3 weights and use identical crops, frozen scales, quantization noise and codec; each trains for 2,000 updates with batch 8 and float32. A has zero rate weight and B uses 0.0001. At the base quantizer, A measures 1.539971 bpp and 33.056737 dB; B measures 1.423178 bpp and 33.039142 dB. This is 7.584% smaller with a 0.017595 dB drop, not an equal-quality saving. The run took 32 minutes 58 seconds on the RTX 4050 6 GB. Fine-tuned outcomes use all 100 full-resolution test images. Budgets differ across experiments, so this table does not isolate the better loss method.',
    ['experiments/zstd_finite_difference/review.md','experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json',
     'experiments/zstd_actual_size/PROTOCOL.md','experiments/zstd_actual_size/results.json'])
table(s,['Trial','Method','Setup','Recorded outcome'],[
    ['4','Zstd-size gradient probe','4 paired directions','Very noisy gradient estimates.'],
    ['5','Estimated storage cost','5,000 updates; batch 16',f"{FIFTH['bpp_after_zstd']:.3f} bpp / {FIFTH['psnr_mean']:.2f} dB"],
    ['6','Zstd file-size fine-tuning','2,000 updates; batch 8\n16 paired directions',
     f"A: {ACTUAL['arms']['A']['test']['int8']['bpp_after_zstd']:.3f} bpp / {ACTUAL['arms']['A']['test']['int8']['psnr_mean']:.3f} dB\nB: {ACTUAL['arms']['B']['test']['int8']['bpp_after_zstd']:.3f} bpp / {ACTUAL['arms']['B']['test']['int8']['psnr_mean']:.3f} dB"],
],y=2.1,widths=[.7,3.3,3.5,4.45],row_h=1.0,size=18,highlight=2)
text(s,'Trial 6: 7.58% smaller files, with a 0.0176 dB PSNR decrease.',.8,5.92,11.8,.43,22,RED,True)
rule_note(s,'Fine-tuned models: 100 full-resolution test images. Trial 4 is a gradient diagnostic.')

# 10 / Explain the method used for measured-size optimization without a proxy detour.
s=slide('Zeroth-order optimization','04 / Learning from compressed size',
    'Zstd and quantization return discrete byte counts; the codec supplies no ordinary backpropagation gradient. We therefore use zeroth-order optimization: infer a gradient direction from function values, here measured compressed file sizes. In quantized-symbol units, perturb the latent in opposite directions, quantize and Zstd-compress both variants, and compare complete file byte counts. Combine the size difference with the perturbation direction, average over random pairs, and convert the estimate back to latent units. Send this estimated gradient through the encoder with a custom autograd backward. The gradient targets Gaussian-smoothed file size, not an exact derivative through discrete Zstd bytes. The reconstruction MSE still uses ordinary backpropagation through encoder and decoder. Experiment 4 found that four pairs were too noisy. Experiment 6 uses sixteen pairs per image, a smaller size weight, trained v3 initialization and quantization-aware reconstruction. More pairs reduce sampling variance but do not remove smoothing bias or guarantee improvement at every update. Sigma is one quantized symbol, and the decoder receives uniform quantization-scale noise during fine-tuning.',
    ['zae/losses.py','train.py','experiments/zstd_actual_size/PROTOCOL.md','experiments/zstd_finite_difference/review.md'])
text(s,'Zstd supplies file sizes, not gradients.',.8,1.96,11.8,.58,28,INK)
for title,body,x,w in [
    ('Perturb latent','z + ε and z − ε',.75,2.4),
    ('Quantize + Zstd','Compress both variants',3.65,2.5),
    ('Compare bytes','Estimate a gradient',6.65,2.5),
    ('Update encoder','Backpropagate the estimate',9.65,2.7),
]:
    stage(s,title,body,x,3.05,w,1.55,RED if title=='Compare bytes' else INK)
for x in [3.17,6.18,9.18]:arrow(s,x,3.65)
text(s,'Repeat with random directions and average the estimates.',.8,5.18,11.8,.55,24,RED,True)
text(s,'MSE preserves reconstruction quality; the size penalty encourages smaller files.',.8,5.92,11.8,.42,20,MUTED)
rule_note(s,'The gradient is estimated from file-size measurements; Zstd itself is never differentiated.')

# 11 / A single comparison graph, without another method section.
s=slide('v3, Zstd fine-tuning trials and JPEG','04 / Quality versus file size',
    'All points come from saved measurements on the same 100 full-resolution DIV2K test images. Lower bits per pixel means smaller complete files; higher mean image PSNR means better reconstruction. V3 is shown at its recorded int8+Zstd operating point, 1.530628 bpp and 33.046795 dB. Trial 6 A and B each have measured quantizer multipliers 1,2,4,8, connected as curves. A is the matched reconstruction-only fine-tuning control; B adds the measured Zstd file-size penalty. Their architecture, frozen scales and Zstd settings agree. Trial 5 B at lambda 0.001 now shows its complete measured quantizer sweep: multipliers 1,2,4,8,16,32. All six points are included, including the low-quality coarse settings. Its base operating point remains 0.735242 bpp at 31.815383 dB. No extra method section is introduced. JPEG is the shared measured Pillow/libjpeg benchmark with 4:2:0 subsampling and optimized tables. All twelve measured JPEG quality settings are shown. The horizontal axis is logarithmic to cover the entire measured rate range without clipping the very low-rate trial-5 points. The v3 marker nearly overlaps the highest-rate A point because their recorded rates and PSNR are very close; no points are moved or jittered. Lines connect measured settings, not new measurements. Trial 4 has no completed test curve and is not plotted. Training budgets differ across trials, so the figure compares delivered codecs rather than isolating the effect of each training method. All neural sizes include the Zstd latent-file metadata; shared decoder weights are reported separately.',
    ['experiments/baseline_v3/evaluation/summary.json','experiments/zstd_actual_size/A/test_summary.json',
     'experiments/zstd_actual_size/B/test_summary.json','experiments/zstd_ab_finetune/ft_B_lambda0.001/test_summary.json',
     'experiments/references/jpeg/evaluation/jpeg_summary.json'])
image(s,CHART['trials'],.7,1.82,11.95,4.52)
rule_note(s,'100 test images. All measured settings shown; lower rate and higher PSNR are better. Rate axis: log scale.')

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

# 15 / Requested formal closing.
s=slide('Thank you','ENISo',
    'Thank the audience, credit both authors and academic supervisor Dr Mehrez Abdellaoui, and invite questions about zeroth-order file-size optimization, reconstruction quality and the displayed error maps.',
    ['https://commons.wikimedia.org/wiki/File:Logo_ENISo,_Tunisie.svg'],True)
tag(s,'ENISo  /  Academic project',.74,.66,9,INK)
text(s,'Thank you.',.68,1.75,9.5,1.15,58,INK,False,SERIF)
text(s,'Questions & discussion',.76,3.4,10,.7,28,MUTED)
image(s,ASSETS/'eniso.png',10.62,2.05,1.67,1.82)
text(s,'Oussema Ben Ameur  /  Yacin Ben Kacem',.76,5.08,11.4,.6,24,INK)
text(s,'Academic supervisor: Dr Mehrez Abdellaoui',.76,6.0,11.4,.6,24,MUTED)


# Authoring safeguards: facts and layout, without rerunning model training.
assert len(prs.slides)==15
assert ACTUAL['arms']['B']['test']['int8']['images']==100
assert abs(FIFTH['bpp_after_zstd']-0.7352421111207054)<1e-12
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
       '15 slides, approximately 13–16 minutes. Problem and related work → setup → architecture → baseline selection → trial summary → zeroth-order optimization → codec comparison graph → image comparisons → thank you. '
       'V3 is the learned starting baseline; A is the matched additional-training control; JPEG is the external codec reference.','']
for e in SLIDES:
    notes += [f'## {e["number"]:02d}. {e["title"]}','',e['notes'],'','Sources:','']
    for p in e['sources']:notes.append(f'- [{p}]({p if p.startswith("http") else SNAPSHOT+p})')
    notes.append('')
(OUT/'speaker_notes.md').write_text('\n'.join(notes))
(OUT/'slide_manifest.json').write_text(json.dumps({
    'source_commit':COMMIT,'slide_count':15,'slide_3_visible_words':slide3_words,
    'design':{'style':'Editorial academic','background':PAPER,'ink':INK,'accent':RED,'heading_font':SERIF,'body_font':FONT},
    'measured_size_hardware':{'gpu':'NVIDIA RTX 4050 Laptop GPU','vram':'6 GB','system_ram':'approximately 16 GB','provenance':'Measured local run; archived environments retain prior-run provenance'},
    'reference_roles':{'v3':'Selected learned baseline and shared initialization','A':'Matched reconstruction-only fine-tuning control','JPEG':'External conventional codec benchmark'},
    'literature_sources':PAPERS,'slides':SLIDES},indent=2))
print(f'Created {pptx.name}: 15 slides; slide 3 contains {slide3_words} visible words.')
print('Verified result values, cited files and all element boundaries.')
