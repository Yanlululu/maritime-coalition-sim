#!/usr/bin/env python3
"""Plot recorded dev trajectories only: no simulator imports or new rollouts.

Run this file in the diagnostic directory. All physical samples are retained;
line segments only connect stored control frames. No smoothing, resampling,
extrapolation, or post-terminal data is introduced.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
STYLES=['-','--','-.',':',(0,(5,1,1,1)),(0,(3,1,1,1,1,1))]
EXPECTED_CHECKPOINT='c56314cb4a07595003086ad4b6d7ef6076a2d9049e3eba2c4e8be53c2ba9643d'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    root=args.input_dir.resolve()
    protocol_path=root/'diagnostic_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    assert protocol['selected_scene_seed']==29100002
    assert protocol['checkpoint_sha256']==EXPECTED_CHECKPOINT
    summary_path=root/'four_size_diagnostics.json'
    summary=json.loads(summary_path.read_text())
    cases={item['m']:item for item in summary['cases']}
    deadline=float(cases[3]['target_deadline_s'])
    assert all(cases[m]['target_deadline_s']==deadline for m in (3,4,5,6))
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,
        'axes.titlesize':10.5,'axes.titleweight':'bold','xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
        'grid.alpha':.14,'grid.linewidth':.55,'lines.linewidth':1.45,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,
        'path.simplify':False,'agg.path.chunksize':0,'axes.formatter.useoffset':False,
    })
    fig,axes=plt.subplots(4,4,figsize=(11.8,8.7),sharex=True,sharey='row',
                          gridspec_kw={'height_ratios':[1.45,1.,1.25,1.]})
    fig.subplots_adjust(left=.075,right=.99,bottom=.155,top=.815,wspace=.16,hspace=.22)
    fig.suptitle('One fixed dev scene: four distinct closed-loop outcomes',x=.52,y=.978,fontsize=15,fontweight='bold')
    fig.text(.52,.944,'ARBoids | attempt002 fusion seed 73 | checkpoint 130k | high / sine | scene seed 29100002',
             ha='center',fontsize=10)
    handles=[Line2D([0],[0],color=COLORS[i],linestyle=STYLES[i],label=f'USV {i}') for i in range(6)]
    handles.append(Patch(facecolor='#009E73',alpha=.12,edgecolor='none',label='valid ring: 13–19 m'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.916),ncol=7,frameon=False,
               handlelength=2.1,columnspacing=1.15,fontsize=8.7)
    titles={3:'m = 3\nIn ring; angular gap fails',4:'m = 4\nCoverage forms too late',
            5:'m = 5\nEarly target collision',6:'m = 6\nToo few in the ring'}
    inputs={str(protocol_path.relative_to(root)):sha(protocol_path),str(summary_path.relative_to(root)):sha(summary_path)}
    sample_counts={}
    for col,m in enumerate((3,4,5,6)):
        item=cases[m]
        record_path=root/'episodes'/f'{m}_1'/'ARBoids'/'seed-73'/f"{item['scene_id']}.json"
        record=json.loads(record_path.read_text())
        trajectory=root/record['trajectory']
        inputs[str(record_path.relative_to(root))]=sha(record_path)
        inputs[str(trajectory.relative_to(root))]=sha(trajectory)
        assert record['checkpoint_sha256']==EXPECTED_CHECKPOINT
        with np.load(trajectory,allow_pickle=False) as z:
            t=z['time'].copy();hold=z['hold'][:,0].copy();gap=np.degrees(z['gaps'][:,0]).copy()
            count=z['valid_counts'][:,0].copy()
            distance=np.linalg.norm(z['state'][:,:,:2]-z['target_pos'][:,0,None,:],axis=-1)
            rmin,rmax,rsafe=float(z['r_min']),float(z['r_max']),float(z['r_safe'])
            gap_limit=np.degrees(float(z['phi_gap_max']));hold_required=float(z['T_hold'])
        assert t[-1]==record['elapsed_s']
        sample_counts[str(m)]=dict(frames=len(t),last_time_s=float(t[-1]),reason=record['reason'])
        first,counts_ax,gaps_ax,holds_ax=axes[:,col]
        first.set_title(titles[m],pad=10)
        first.fill_between([0,t[-1]],[rmin,rmin],[rmax,rmax],color='#009E73',alpha=.12,zorder=0)
        for i in range(m):
            first.plot(t,distance[:,i],color=COLORS[i],linestyle=STYLES[i],lw=1.15)
        first.plot([0,t[-1]],[rsafe,rsafe],color='.45',linestyle=':',lw=.9)
        first.set_ylim(0,52);first.set_yticks([0,13,19,35,50])
        counts_ax.step(t,count,where='post',color='#0072B2',lw=1.7)
        counts_ax.plot([0,t[-1]],[3,3],color='.35',ls='--',lw=.95)
        counts_ax.set_ylim(-.25,6.4);counts_ax.set_yticks([0,3,6])
        gaps_ax.plot(t,gap,color='#D55E00',lw=1.7)
        gaps_ax.plot([0,t[-1]],[gap_limit,gap_limit],color='.35',ls='--',lw=.95)
        gaps_ax.set_ylim(0,375);gaps_ax.set_yticks([0,160,270,360])
        holds_ax.plot(t,hold,color='#009E73',lw=1.8)
        holds_ax.plot([0,t[-1]],[hold_required,hold_required],color='.35',ls='--',lw=.95)
        holds_ax.set_ylim(-.3,9.1);holds_ax.set_yticks([0,4,8])
        for ax in axes[:,col]:
            ax.set_xlim(0,deadline+1.2);ax.set_xticks([0,20,40,60])
            ax.axvline(deadline,color='.45',ls=':',lw=1.)
            ax.tick_params(direction='out',length=3,pad=3)
        holds_ax.set_xlabel('Physical time (s)')
        if m==3:
            counts_ax.annotate('All 3 in ring\nfrom 45.2 s',xy=(45.2,3),xytext=(15,5.1),fontsize=8.5,
                               arrowprops=dict(arrowstyle='->',color='.3',lw=.8))
            gaps_ax.text(4,83,'219–250° gap\nwhen all 3 are valid',fontsize=8.5)
            holds_ax.text(7,1.1,'Hold never begins',fontsize=8.5)
        elif m==4:
            holds_ax.scatter([t[-1]],[hold[-1]],color='#009E73',s=22,zorder=5)
            holds_ax.annotate(f'{hold[-1]:.2f} / 8 s',xy=(t[-1],hold[-1]),xytext=(20,4.2),fontsize=9,
                              arrowprops=dict(arrowstyle='->',color='.3',lw=.8))
            gaps_ax.annotate('Gap meets 160°\nat ~56.18 s',xy=(56.1833416593,160),xytext=(6,75),fontsize=8.5,
                             arrowprops=dict(arrowstyle='->',color='.3',lw=.8))
            counts_ax.text(5,5.1,'All 4 in ring at 51.0 s',fontsize=8.5)
        elif m==5:
            for ax in axes[:,col]:
                ax.axvline(t[-1],color='#D55E00',ls='--',lw=1.05)
            closest=int(np.argmin(distance[-1]))
            first.scatter([t[-1]],[distance[-1,closest]],marker='x',s=45,color='#D55E00',zorder=7)
            first.annotate('Collision\n11.75 s',xy=(t[-1],distance[-1,closest]),xytext=(23,25),fontsize=9,
                           arrowprops=dict(arrowstyle='->',color='#D55E00',lw=.8))
            counts_ax.text(38,3.5,'No observations\nafter collision',ha='center',fontsize=8.5,color='.35')
        else:
            counts_ax.text(4,5.1,'≥3 valid for only 5.1%\nof sampled duration',fontsize=8.5)
            gaps_ax.text(5,80,'Gap ≥219°\nwhenever ≥3 are valid',fontsize=8.5)
            holds_ax.text(7,1.1,'Hold never begins',fontsize=8.5)
    for row,label in enumerate(('Distance to\ntarget (m)','Effective\nmembers','Max effective\nangular gap (°)','Continuous\nhold (s)')):
        axes[row,0].set_ylabel(label,labelpad=8)
    fig.text(.075,.064,f'Dotted vertical line: unchanged natural deadline = {deadline:.3f} s. Dashed horizontal lines: count ≥3, gap ≤160°, hold ≥8 s.',fontsize=8.8)
    fig.text(.075,.039,'Raw control-frame samples only; no smoothing or extrapolation. The logged gap convention is 360° for fewer than two effective members.',fontsize=8.8)
    fig.text(.075,.014,'Single dev scene / diagnostic checkpoint only — not formal evaluation or evidence of a final capability gradient.',fontsize=9.3,fontweight='bold')
    stem=root/'fig_fusion130k_four_size_diagnostic'
    pdf,png=stem.with_suffix('.pdf'),stem.with_suffix('.png')
    fig.savefig(pdf,metadata={'Title':'Four-size single-dev-scene diagnostic, fusion73 checkpoint130k',
                            'Author':'Recorded physical evidence','CreationDate':None,'ModDate':None})
    fig.savefig(png,dpi=300)
    plt.close(fig)
    script=Path(__file__).resolve()
    pdf_bytes=pdf.read_bytes()
    font_receipt=dict(embedded_TrueType_FontFile2=b'/FontFile2' in pdf_bytes,
                      contains_Type3_font=b'/Subtype /Type3' in pdf_bytes)
    assert font_receipt['embedded_TrueType_FontFile2'] and not font_receipt['contains_Type3_font']
    receipt=dict(schema='v12-diagnostic-figure-provenance-v1',split='dev',formal_evaluation=False,
                 source_scene_seed=29100002,checkpoint_sha256=EXPECTED_CHECKPOINT,
                 source_npz_and_json_sha256=inputs,script=dict(path=script.name,sha256=sha(script)),
                 outputs={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in (pdf,png)},
                 sample_counts=sample_counts,pdf_font_receipt=font_receipt,renderer=dict(matplotlib=matplotlib.__version__,numpy=np.__version__,
                 pdf_fonttype=42,png_dpi=300,figure_inches=[11.8,8.7],cpu_affinity=sorted(os.sched_getaffinity(0))),
                 transforms='Distances are exact Euclidean differences of stored positions; gaps convert radians to degrees. All samples retained, no smoothing or extrapolation.')
    (root/'fig_fusion130k_four_size_diagnostic.sha256.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt['outputs'],indent=2))

if __name__=='__main__':
    main()
