"""Plot completed attempt002 logs verbatim; no smoothing or formal-eval claim."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter
import csv,hashlib,json,os,shutil
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
SOURCE=ROOT/'results/v12/main_training_attempt002'
OUT=ROOT/'results/v12/dev/main_training_attempt002_summary001'
SEEDS=(41,73,109)
COLORS=('#0072B2','#D55E00','#009E73')
MARKERS=('o','s','^')
REASONS=('safe_success','intra_collision','inter_collision','target_collision','timeout')
LABELS=('Safe completion','Within-coalition collision','Between-coalition collision','Vessel-target collision','Timeout')
RCOLORS=('#009E73','#E69F00','#CC79A7','#D55E00','#999999')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    OUT.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':9,
        'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'legend.frameon':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,
        'lines.linewidth':1.15,'lines.markersize':3,'pdf.fonttype':42,'ps.fonttype':42})
    sources={};runs={};point_rows=[];terminal_rows=[]
    for mode in ('fusion','sac'):
        for seed in SEEDS:
            d=SOURCE/f'{mode}_seed_{seed}'
            for name in ('config.json','summary.json','initial_validation.json','validation.jsonl','train.jsonl'):
                sources[str((d/name).relative_to(ROOT))]=sha(d/name)
            config,summary,initial=read(d/'config.json'),read(d/'summary.json'),read(d/'initial_validation.json')
            validations=lines(d/'validation.jsonl');training=lines(d/'train.jsonl')
            expected=400000 if mode=='fusion' else 600000
            if summary['step']!=expected or validations[-1]['step']!=expected:raise ValueError('Incomplete registered main budget')
            if summary.get('empirical_plateau',{}).get('met'):raise ValueError('This diagnostic caption requires current nonconvergence')
            if mode=='sac' and summary['bc_updates']!=0:raise ValueError('Pure SAC BC provenance mismatch')
            all_points=[initial,*validations]
            for row in all_points:
                if len(row['records'])!=100:raise ValueError('Not the fixed100-case development check')
                counts=Counter(r['reason'] for r in row['records'])
                if set(counts)-set(REASONS) or sum(counts.values())!=100:raise ValueError('Bad mutually exclusive terminal accounting')
                for r in row['records']:
                    if r['reason']=='safe_success' and r['elapsed_s']<=8:raise ValueError('Invalid holding-time completion')
                point_rows.append({'mode':mode,'seed':seed,'RL_world_steps':row['step'],'RL_updates':row.get('SAC_updates',0),
                    'BC_updates':row.get('BC_updates',summary['bc_updates']),'initialization_phase':row.get('initialization_phase','RL'),
                    'safe_count':counts['safe_success'],'collision_count':sum(counts[k] for k in REASONS if k.endswith('collision')),
                    'timeout_count':counts['timeout'],'mean_return':row['mean_return'],
                    'lambda_mean':row['fusion_weight_mean'],'lambda_temporal_std_mean':row['fusion_weight_temporal_std_mean']})
            final=validations[-1]
            terminal_rows.append({'mode':mode,'seed':seed,**{k:Counter(r['reason'] for r in final['records'])[k] for k in REASONS}})
            runs[(mode,seed)]={'config':config,'summary':summary,'points':all_points,'progress':[r for r in training if r.get('event')=='progress'],
                'training_terminal_counts':dict(Counter(r['reason'] for r in training if r.get('event')=='episode'))}
    for filename,rows in (('validation_points.csv',point_rows),('final_terminal_counts.csv',terminal_rows)):
        with (OUT/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with PdfPages(OUT/'training_curves.pdf') as pdf:
        fig,axes=plt.subplots(3,2,figsize=(10.2,9.2),sharex='col')
        for c,mode in enumerate(('fusion','sac')):
            for seed,color,marker in zip(SEEDS,COLORS,MARKERS):
                points=runs[(mode,seed)]['points'];x=np.array([p['step'] for p in points])/1000
                metrics=([p['successes'] for p in points],[p['collisions'] for p in points],[p['mean_return'] for p in points])
                for r,values in enumerate(metrics):axes[r,c].plot(x,values,color=color,marker=marker,markevery=4,label=f'Seed {seed}')
            axes[0,c].set_title('ARBoids: fusion (400k budget)' if mode=='fusion' else 'Pure SAC: no Boids features, BC = 0 (600k budget)')
            for r in (0,1):axes[r,c].set_ylim(-2,102)
            axes[0,c].legend(ncol=3,loc='upper center')
            axes[2,c].set_xlabel('Actual RL World steps (thousands)')
        for r,label in enumerate(('Safe completion (%)','Any collision (%)','Mean episode return')):axes[r,0].set_ylabel(label)
        fig.suptitle('Completed main attempt002 — development evidence, no convergence claim',fontsize=13,y=.985)
        fig.text(.5,.018,'Every measured point retained; no smoothing. Fixed100 dev cases per seed (25 per size).\n'
            'Fusion at RL step0 is after3,000 teacher World steps /4,000 BC updates; pure SAC starts randomly.\n'
            'BC is not counted on the RL axis. Curves reuse development scenes; they are not independent eval results.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.09,1,.96));pdf.savefig(fig);fig.savefig(OUT/'training_curves_page1.png',dpi=300);plt.close(fig)

        fig,axes=plt.subplots(2,2,figsize=(10.2,7.6))
        for seed,color,marker in zip(SEEDS,COLORS,MARKERS):
            points=runs[('fusion',seed)]['points'];x=np.array([p['step'] for p in points])/1000
            axes[0,0].plot(x,[p['fusion_weight_mean'] for p in points],color=color,marker=marker,markevery=4,label=f'Seed {seed}')
            axes[0,1].plot(x,[p['fusion_weight_temporal_std_mean'] for p in points],color=color,marker=marker,markevery=4)
            for col,mode in enumerate(('fusion','sac')):
                progress=runs[(mode,seed)]['progress'];progress=[r for r in progress if 'critic_loss' in r]
                axes[1,col].plot(np.array([p['step'] for p in progress])/1000,[p['critic_loss'] for p in progress],color=color,alpha=.75)
        axes[0,0].axhline(.15,color='#444',ls='--',lw=.8);axes[0,0].axhline(.85,color='#444',ls='--',lw=.8)
        axes[0,1].axhline(.05,color='#444',ls='--',lw=.8)
        axes[0,0].set_ylim(0,1);axes[0,1].set_ylim(0,.5)
        axes[0,0].set_title('Fusion: mean learning weight');axes[0,0].set_ylabel('Mean episode lambda');axes[0,0].legend(ncol=3)
        axes[0,1].set_title('Fusion: within-member temporal variation');axes[0,1].set_ylabel('Mean within-episode temporal SD')
        axes[1,0].set_title('Fusion: recorded critic loss');axes[1,1].set_title('Pure SAC: recorded critic loss')
        for ax in axes[1]:ax.set_yscale('symlog',linthresh=.1);ax.set_ylabel('Twin-Q MSE (symlog scale)')
        for ax in axes.flat:ax.set_xlabel('Actual RL World steps (thousands)')
        fig.suptitle('Adaptive weights remain variable; task performance is still unstable',fontsize=13,y=.985)
        fig.text(.5,.025,'Dashed lines show requested weight bounds for context only; partial dev curves do not establish release gates.\n'
            'Critic losses use recorded1,000-step progress points without averaging; scales are not a policy-performance metric.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.08,1,.95));pdf.savefig(fig);fig.savefig(OUT/'training_curves_page2.png',dpi=300);plt.close(fig)

        fig,axes=plt.subplots(2,2,figsize=(10.2,8.2))
        for col,mode in enumerate(('fusion','sac')):
            data=np.array([[r[k] for k in REASONS] for r in terminal_rows if r['mode']==mode])
            left=np.zeros(3)
            for index,(label,color) in enumerate(zip(LABELS,RCOLORS)):
                axes[0,col].barh(range(3),data[:,index],left=left,color=color,label=label,height=.63)
                for j,value in enumerate(data[:,index]):
                    if value>=4:axes[0,col].text(left[j]+value/2,j,str(value),ha='center',va='center',fontsize=8,color='white' if index in (0,3) else 'black')
                left+=data[:,index]
            axes[0,col].set_yticks(range(3),[str(s) for s in SEEDS]);axes[0,col].set_xlim(0,100)
            axes[0,col].set_xlabel('Episodes /100 fixed dev cases');axes[0,col].set_ylabel('Training seed')
            axes[0,col].set_title('Fusion final400k' if mode=='fusion' else 'Pure SAC final600k')
            for seed,color,marker in zip(SEEDS,COLORS,MARKERS):
                records=runs[(mode,seed)]['points'][-1]['records'];values=[]
                for m in range(3,7):
                    subset=[r for r in records if r['n_usv']==m and r['difficulty']=='high']
                    if len(subset)!=8:raise ValueError('High-tier development subset changed')
                    values.append(100*sum(r['reason']=='safe_success' for r in subset)/len(subset))
                axes[1,col].plot(range(3,7),values,color=color,marker=marker,label=f'Seed {seed}')
            axes[1,col].set_ylim(-2,102);axes[1,col].set_xticks(range(3,7));axes[1,col].set_xlabel('Coalition size')
            axes[1,col].set_ylabel('High-tier safe completion (%)');axes[1,col].legend(ncol=3,loc='upper center')
        fig.suptitle('Terminal breakdown and high-maneuver capability at the final endpoints',fontsize=13,y=.985)
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,fontsize=8)
        fig.text(.5,.018,'Bottom panels:8paired high-tier dev cases per size and training seed, not100-case final evaluation.\n'
            'No registered plateau was reached in any of the six runs. Counts are mutually exclusive and sum to100.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.14,1,.95));pdf.savefig(fig);fig.savefig(OUT/'training_curves_page3.png',dpi=300);plt.close(fig)
    write(OUT/'source_manifest.json',{'at_utc':datetime.now(timezone.utc).isoformat(),'formal_evaluation':False,
        'completed_main_runs':6,'registered_plateau_reached':0,'source_files':sources,
        'fusion_step0':'postBC3000World/4000updates; no preBC performance measurement was recorded',
        'pure_sac_step0':'random initialization; BC0','no_smoothing':True,'diagnostics_only':True})
    (OUT/'gen_fig_v12_main_development.py').write_bytes(Path(__file__).read_bytes())
    write(OUT/'ARTIFACTS_SHA256.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print(json.dumps({'output':str(OUT),'pdf_sha256':sha(OUT/'training_curves.pdf'),'pages':3,'formal_evaluation':False}))

if __name__=='__main__':main()
