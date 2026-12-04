"""Plot a deterministic selection of recorded development failures, no rollout."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,time
os.sched_setaffinity(0,{197});os.nice(10)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
SOURCE=ROOT/'results/v12/main_training_attempt003/fusion_seed_41/multi_dev_000500000'
OUT=ROOT/'results/v12/dev/figures_multi500_diagnostic003'
assert not OUT.exists()
usage=lambda:int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1.e6
while True:
    a,t=usage(),time.monotonic();time.sleep(1)
    used=(usage()-a)/(time.monotonic()-t)
    available=int(Path('/sys/fs/cgroup/memory.max').read_text())-int(Path('/sys/fs/cgroup/memory.current').read_text())
    if used+1<=18 and available>4*2**30:break
    time.sleep(15)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=SOURCE/'evaluation_manifest.json'
jobs=json.loads(manifest.read_text())['jobs']
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,
    'axes.titlesize':10,'axes.labelsize':10,'legend.fontsize':8,'legend.frameon':False,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.dpi':300,'path.simplify':False,'lines.linewidth':1.2})
colors=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#332288','#999933','#777777']
selected=[]
for group in ('6_3','9_4'):
    group_jobs=[j for j in jobs if j['group']==group]
    first=min(j['scene']['id'] for j in group_jobs)
    for method in ('Fixed3Parallel','NearestDistance'):
        matches=[j for j in group_jobs if j['scene']['id']==first and j['method']==method]
        assert len(matches)==1;selected.extend(matches)
assert len(selected)==4
OUT.mkdir();pdf=OUT/'fig_observed_multi500_trajectories.pdf';inputs={str(manifest):sha(manifest)};pages=[]
with PdfPages(pdf,metadata={'Title':'Development trajectories at 500k; training incomplete','Author':'USV foundation research'}) as document:
    for index,job in enumerate(selected):
        path=SOURCE/job['record_path'];r=json.loads(path.read_text());trajectory=SOURCE/r['trajectory']
        inputs[str(path)],inputs[str(trajectory)]=sha(path),sha(trajectory)
        with np.load(trajectory,allow_pickle=False) as z:
            t,x,p=z['time'],z['state'],z['target_pos'];assignment=z['assignments'];confirmed=z['confirmed']
            high=min(j for j,s in enumerate(job['scene']['targets']) if s['difficulty']=='high')
            fig=plt.figure(figsize=(10,8.6));grid=fig.add_gridspec(4,2,width_ratios=(1.08,1),hspace=.65,wspace=.30)
            xy=fig.add_subplot(grid[:,0]);right=[fig.add_subplot(grid[k,1]) for k in range(4)]
            fig.subplots_adjust(left=.08,right=.98,top=.84,bottom=.22)
            for i in range(x.shape[1]):
                color=colors[i];xy.plot(x[:,i,0],x[:,i,1],color=color,label=f'USV {i}')
                xy.scatter(*x[0,i,:2],s=14,color=color,marker='o')
                xy.scatter(*x[-1,i,:2],s=25,color=color,marker='^')
                active=assignment[:,i]==high
                distance=np.linalg.norm(x[:,i,:2]-p[:,high],axis=1)
                right[0].plot(t,np.where(active,distance,np.nan),color=color)
            for j in range(p.shape[1]):
                ids=np.flatnonzero(confirmed[:,j]);end=int(ids[0])+1 if len(ids) else len(t)
                xy.plot(p[:end,j,0],p[:end,j,1],color='#222222',ls=('--',':','-.','-')[j],lw=1.7,label=f'Target {j}')
                xy.scatter(*p[0,j],color='#222222',s=20,marker='s')
                xy.text(*p[0,j],f' T{j}',fontsize=9)
                xy.scatter(*p[end-1,j],color='#222222',s=35,marker='x')
            if not confirmed[-1,high]:
                xy.add_patch(Circle(p[-1,high],float(z['r_min']),fill=False,color='#777777',ls=':',lw=.8))
                xy.add_patch(Circle(p[-1,high],float(z['r_max']),fill=False,color='#777777',ls=':',lw=.8))
            collision=r.get('terminal_collision')
            if collision:
                i=collision['first'];xy.scatter(*x[-1,i,:2],s=130,marker='x',lw=2,color='#B2182B',zorder=10)
            xy.set(xlabel='East position (m)',ylabel='North position (m)',title='a  Observed trajectories');xy.set_aspect('equal',adjustable='datalim')
            xy.legend(loc='lower center',bbox_to_anchor=(.5,-.24),ncol=4,columnspacing=1)
            right[0].axhspan(float(z['r_min']),float(z['r_max']),color='#009E73',alpha=.12)
            right[0].axhline(float(z['r_safe']),color='#B2182B',ls='--',lw=.9)
            right[0].set(title=f'b  Assigned-member range to high target {high}',ylabel='Range (m)')
            right[1].step(t,z['valid_counts'][:,high],where='post',color='#0072B2')
            right[1].axhline(3,color='#555555',ls='--',lw=.9)
            right[1].set(title='c  Effective members',ylabel='Count',ylim=(-.15,6.4),yticks=[0,3,6])
            right[2].plot(t,np.rad2deg(z['gaps'][:,high]),color='#D55E00')
            right[2].axhline(np.rad2deg(float(z['phi_gap_max'])),color='#555555',ls='--',lw=.9)
            right[2].set(title='d  Maximum angular gap',ylabel='Gap (deg)',ylim=(0,375),yticks=[0,160,360])
            right[3].plot(t,z['hold'][:,high],color='#009E73')
            right[3].axhline(float(z['T_hold']),color='#555555',ls='--',lw=.9)
            right[3].set(title='e  Uninterrupted hold',ylabel='Hold (s)',ylim=(-.3,8.7),xlabel='Physical time (s)')
            for ax in [xy]+right:ax.grid(alpha=.16)
            for ax in right:
                ax.set_xlim(float(t[0]),float(t[-1]));ax.xaxis.set_major_locator(MaxNLocator(5))
            if not np.any(assignment==high):
                right[0].text(.5,.55,'No member assigned before termination',ha='center',va='center',transform=right[0].transAxes,fontsize=9)
            fig.suptitle(f"{job['group'].replace('_','/')} | {job['method']} | ARBoids seed 41 at 500k",fontsize=14,y=.965)
            fig.text(.5,.92,f"{r['scene_id']} | {r['reason']} at {r['elapsed_s']:.2f} s | {r['confirmed_count']}/{p.shape[1]} targets confirmed",ha='center',fontsize=10)
            fig.text(.5,.875,'Development diagnosis only; first scene by ID in each group, selected without using its outcome.',ha='center',fontsize=9)
            fig.text(.5,.025,'All recorded control frames shown. Confirmed target tracks stop at takeover; no generated prediction is plotted.\n'
                'Circles / triangles: vessel starts / ends; red cross: terminal collision. Right panels use the lowest-ID high target.',ha='center',fontsize=8.5)
            document.savefig(fig)
            png=OUT/f'fig_observed_multi500_page{index+1}.png';fig.savefig(png,dpi=300);plt.close(fig)
            pages.append(dict(page=index+1,scene=r['scene_id'],method=job['method'],high_target_id=high,
                terminal=r['reason'],elapsed_s=r['elapsed_s'],png_sha256=sha(png)))
receipt=dict(at_utc=datetime.now(timezone.utc).isoformat(),plot_script_sha256=sha(__file__),source_sha256=inputs,
    pdf_sha256=sha(pdf),pages=pages,World_steps=0,optimizer_updates=0,formal_evaluation=False,
    selection='Lexically first scene ID per group, Fixed3Parallel and NearestDistance, lowest-ID high target. Not selected by success/failure.',
    font_type='Embedded TrueType (PDF fonttype42)',scope='Diagnostic figure, not final representative_trajectories.pdf')
with (OUT/'figure_receipt.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps(dict(pdf_sha256=sha(pdf),receipt_sha256=sha(OUT/'figure_receipt.json'),pages=pages)))
