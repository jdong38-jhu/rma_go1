import csv,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
p=Path(sys.argv[1])
def read(file):
    with (p/file).open() as f: return list(csv.DictReader(f))
def save(file,rows):
    with (p/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
rows=read("summary.csv")
episodes=read("episodes.csv")
assert len(rows)==175 and len(episodes)==5600
with open(p/"baseline_summary.csv") as stream: rows.extend(csv.DictReader(stream))
with open(p/"baseline_episodes.csv") as stream: episodes.extend(csv.DictReader(stream))
assert {r["num_envs"] for r in rows}=={"32"} and {r["eval_seed"] for r in rows}=={"0"}
assert len({(r["scenario"],r["group"],r["params"],r["params_after"]) for r in rows})==35
labels={"oracle_gate":"Oracle gate","fixed_z0":"Fixed-z0","ppo":"PPO","rma_stage1":"Oracle","rma":"RMA"}
groups={"in_dist":"In distribution","ood":"Out of distribution","change":"Abrupt changes"}
k=int(rows[0]["num_envs"])
assert len(rows)==875 and len(episodes)==875*k
keys={(r['method'],int(r['seed']),r['scenario'],int(r['trial'])) for r in episodes}
assert len(keys)==875*k
assert len({r['scenario'] for r in episodes})==35
for label in labels:
    for seed in range(1,6):
        assert all((label,seed,sc,j) in keys for sc in set(r['scenario'] for r in rows) for j in range(k))
def avg(rs,key):
    x=[float(r[key]) for r in rs if np.isfinite(float(r[key]))]
    return np.mean(x) if x else np.nan
metrics=['mean_return','fall_rate','mean_discounted_return','vx_err','vx_err_post','recovery_rate','mean_recovery_s']
means=[]; pairs=[];byseed=[]
for group in groups:
    for method in labels:
        for seed in range(1,6):
            sub=[r for r in rows if r['method']==method and r['group']==group and int(r['seed'])==seed]
            assert len(sub)==(27 if group=='in_dist' else 4)
            e=[r for r in episodes if r['method']==method and r['group']==group and int(r['seed'])==seed]
            row=dict(group=group,method=labels[method],seed=seed,episodes=len(e),falls=sum(int(r['fell']) for r in e))
            row.update({m:avg(sub,m) for m in metrics})
            row.update(recovery_rate=avg(e,'recovered'),mean_recovery_s=avg(e,'recovery_s'))
            byseed.append(row)
        sub=byseed[-5:]
        means.append(dict(group=group,method=labels[method],episodes=sum(r['episodes'] for r in sub),falls=sum(r['falls'] for r in sub),**{m:avg(sub,m) for m in metrics}))
    for a,b in [('Oracle gate','RMA'),('Oracle gate','Oracle'),('Oracle gate','PPO'),('Oracle gate','Fixed-z0'),('RMA','Fixed-z0'),('Oracle','Fixed-z0'),('Fixed-z0','PPO'),('RMA','PPO'),('Oracle','PPO'),('RMA','Oracle')]:
        for m in metrics:
            def values(name):return np.array([r[m] for r in byseed if r['group']==group and r['method']==name])
            delta=values(a)-values(b)
            if np.isfinite(delta).all():
                d=delta.mean(); half=t.ppf(.975,4)*delta.std(ddof=1)/np.sqrt(5)
                pairs.append(dict(group=group,contrast=a+' - '+b,metric=m,difference=d,lower95=d-half,upper95=d+half))
save('by_seed.csv',byseed)
save('comparison.csv',means)
save('paired_differences.csv',pairs)
for r in means:print(f"{r['group']:9} {r['method']:7} return {r['mean_return']:.3f}  falls {r['falls']}/{r['episodes']}  post {r['vx_err_post']:.3f}")
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
for ax,m,title,scale in zip(axes,['mean_return','fall_rate'],['Episode return (higher is better)','Falls, % (lower is better)'],[1,100]):
    for i,(name,color) in enumerate(zip(labels.values(),['#C5325C','#8456A5','#44659B','#DB852D','#078275'])):
        x=np.arange(3)+(i-2)*.18
        y=np.array([r[m] for r in means if r['method']==name])*scale
        ax.bar(x,y,width=.16,color=color,label=name)
        for j,g in enumerate(groups):
            vals=[r[m]*scale for r in byseed if r['method']==name and r['group']==g]
            ax.scatter(x[j]+np.linspace(-.065,.065,5),vals,s=12,c='#14273A',edgecolors='white',linewidths=.5,zorder=3)
    ax.set_xticks(range(3),['ID','OOD','Change'])
    ax.set_title(title,loc='left',fontsize=12)
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=5,frameon=False)
fig.text(.5,.035,f"Go1   /   35 scenarios   /   {k} trials per scenario per training seed   /   Dots show the five training seeds",ha='center',fontsize=10)
fig.tight_layout(rect=(0,.085,1,.905))
fig.savefig(p/'comparison.png',dpi=180)
detail=[]
for scenario in dict.fromkeys(r['scenario'] for r in rows):
    for label in labels:
        sub=[r for r in rows if r['scenario']==scenario and r['method']==label]
        detail.append(dict(scenario=scenario,method=labels[label],episodes=k*5,falls=round(sum(float(r['fall_rate'])*k for r in sub)),**{m:avg(sub,m) for m in metrics[:5]}))
save("scenario_comparison.csv",detail)
