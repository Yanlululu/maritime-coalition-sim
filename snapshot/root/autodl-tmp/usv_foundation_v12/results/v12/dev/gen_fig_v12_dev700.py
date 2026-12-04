"""Measured common development points; this is not a release training figure."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, time
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12')
SOURCE=ROOT/'main_training_attempt003/common_dev_700000.json'
OUT=ROOT/'dev/figures_common700001'
OUT.mkdir(exist_ok=False)
os.sched_setaffinity(0,{192})
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6
while True:
    a,t=usage(),time.monotonic();time.sleep(2)
    used=(usage()-a)/(time.monotonic()-t)
    available=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
    if available>=4*2**30 and used+1<=18:break
    time.sleep(15)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
source_sha=sha(SOURCE)
assert source_sha=='a8db7bea4b80f19797c19b918dfde65c673cf1c47948cab6cbbe288435f0a5e7'
document=json.loads(SOURCE.read_text());records=document['records']
assert [r['step'] for r in records]==list(range(100000,700001,100000))
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,
    'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'legend.frameon':False,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.dpi':300,'lines.linewidth':1.6,'lines.markersize':4})
fig,axes=plt.subplots(2,2,figsize=(10,7.6))
fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.80,hspace=.43,wspace=.25)
colors=['#0072B2','#D55E00','#009E73'];markers=['o','s','^'];seeds=[41,73,109]
x=[r['step']/1000 for r in records]
def values(kind,key,seed,rate=False):
    result=[]
    for record in records:
        matches=[r for r in record['policies'][kind]['seeds'] if r['seed']==seed]
        assert len(matches)==1
        row=matches[0]
        result.append(row[key]/row['episodes'] if rate else row[key])
    return result
for seed,color,marker in zip(seeds,colors,markers):
    for kind,style in (('validation','--'),('averaged_validation','-')):
        axes[0,0].plot(x,values(kind,'safe_successes',seed,True),style,color=color,marker=marker)
        axes[0,1].plot(x,values(kind,'collisions',seed,True),style,color=color,marker=marker)
    axes[1,0].plot(x,values('multi_validation','collisions',seed,True),color=color,marker=marker)
    axes[1,1].plot(x,values('multi_validation','confirmed_targets',seed),color=color,marker=marker)
for ax,title,ylabel in zip(axes.flat,
    ('a  Single-target safe completion','b  Single-target collisions',
     'c  Multi-target collisions (Actor mean)','d  Multi-target confirmations (Actor mean)'),
    ('Safe episodes / 100','Collision episodes / 100','Collision episodes / 32','Confirmed targets / 32 missions')):
    ax.set(title=title,xlabel='Executed World control steps (thousands)',ylabel=ylabel)
    ax.set_xticks(x);ax.grid(alpha=.18)
axes[0,0].set_ylim(0,1);axes[0,1].set_ylim(0,.20);axes[1,0].set_ylim(0,.65)
axes[1,1].set_ylim(0,45)
for ax in (axes[0,0],axes[0,1],axes[1,0]):ax.yaxis.set_major_formatter(PercentFormatter(1))
legend=[Line2D([0],[0],color=c,marker=m,label=f'Seed {s}') for s,c,m in zip(seeds,colors,markers)]
legend += [Line2D([0],[0],color='#333333',ls='--',label='Raw Actor'),
           Line2D([0],[0],color='#333333',ls='-',label='Fixed 5-Actor parameter mean')]
fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.52,.89),ncol=5)
fig.suptitle('ARBoids: common development checkpoints',y=.975,fontsize=15)
fig.text(.5,.925,'Training unfinished | Separate closed-loop measurements | No formal evaluation',ha='center',fontsize=10)
safe=[r['policies']['multi_validation']['totals']['safe_successes'] for r in records]
assert safe==[0]*7
fig.text(.5,.065,'Multi-target complete safe missions: 0/96 at each displayed checkpoint.\n'
         'These are repeated development populations; no confidence interval or convergence claim is made.',
         ha='center',fontsize=9)
pdf=OUT/'fig_dev_common700.pdf';png=OUT/'fig_dev_common700.png'
assert not pdf.exists() and not png.exists()
fig.savefig(pdf);fig.savefig(png,dpi=300);plt.close(fig)
assert sha(SOURCE)==source_sha
receipt={'at_utc':datetime.now(timezone.utc).isoformat(),'source':str(SOURCE),'source_sha256':source_sha,
    'plot_script_sha256':sha(__file__),'pdf_sha256':sha(pdf),'png_sha256':sha(png),
    'scope':'Development diagnosis only; observed common100k through700k points, not the final training_curves.pdf.',
    'new_World_steps':0,'new_optimizer_updates':0,'CPU_core':192,'used_cores_before':used,
    'font_type':'Embedded TrueType (PDF fonttype42); no external LaTeX dependency'}
with (OUT/'figure_receipt.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps(receipt))
