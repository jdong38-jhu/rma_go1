import numpy as np,pandas as pd,zipfile,json,io,sys
from pathlib import Path
from scipy.stats import t
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
out=Path(__file__).parent
z=zipfile.ZipFile(sys.argv[1])
assert z.testzip() is None
e=pd.read_csv(z.open('episodes.csv')); b=pd.read_csv(z.open('by_seed.csv'))
m=json.loads(z.read('manifest.json'))
assert len(e)==16800 and len(e.groupby(['method','seed','scenario']))==525
assert e.groupby(['method','seed','scenario']).trial.apply(lambda x:sorted(x)==list(range(32))).all()
for item in m['runs']:
 name=item['trace']; q=e[e.trace==name].sort_values('column')
 a=np.load(io.BytesIO(z.read(name)));r=a['reward'].astype(float);v=a['vx'];alive=a['alive']
 assert r.shape==(500,1120) and not (alive[1:]&~alive[:-1]).any()
 assert np.array_equal(q.scenario,a['scenario']) and np.array_equal(q.fell,~alive[-1])
 np.testing.assert_allclose(np.nansum(r,axis=0),q.episode_return,atol=1e-6)
 np.testing.assert_allclose(np.nansum(r*(.97**np.arange(500))[:,None],axis=0),q.discounted_return,atol=1e-6)
 idx=q.group.values=='change';vc=v[:,idx];baseline=vc[200:250].mean(0,dtype=float)
 hit=np.lib.stride_tricks.sliding_window_view(vc[250:]>=.8*baseline,50,axis=0).all(-1)
 np.testing.assert_allclose(np.where(hit.any(0),hit.argmax(0)*.02,np.nan),q.recovery_s.values[idx],atol=1e-6)
e.method=e.method.map({'ppo':'PPO','rma_stage1':'Oracle','rma':'RMA'})
keys=['group','method','seed']
f=e.groupby(keys).agg(mean_return=('episode_return','mean'),fall_rate=('fell','mean'),mean_discounted_return=('discounted_return','mean'),recovery_rate=('recovered','mean'),mean_recovery_s=('recovery_s','mean'))
np.testing.assert_allclose(f,b.set_index(keys).sort_index()[f.columns],atol=1e-8)
for name in ['by_seed.csv','paired_differences.csv','comparison.csv','scenario_comparison.csv','summary.csv']:
 (out/name).write_bytes(z.read(name))
stats=[]
for (g,h),d in b.groupby(['group','method']):
 for metr in [*f.columns,'vx_err','vx_err_post']:
  x=d[metr].dropna()
  if len(x)==5:
   w=t.ppf(.975,4)*x.std()/np.sqrt(5)
   stats.append([g,h,metr,x.mean(),x.std(),x.mean()-w,x.mean()+w])
s=pd.DataFrame(stats,columns=['group','method','metric','mean','seed_sd','lo95','hi95'])
s.to_csv(out/'seed_statistics.csv',index=False)
print(s[s.metric=='mean_return'].round(3))
sc=e.groupby(['scenario','method','seed']).agg(falls=('fell','sum'),avg_return=('episode_return','mean'),recovered=('recovered','sum'),time_s=('recovery_s','mean'))
sc.to_csv(out/'scenario_seed.csv')
print(sc.loc['ood_all'].falls.unstack())
print(e[e.group=='change'].groupby(['scenario','method']).agg(falls=('fell','sum'),recovered=('recovered','sum'),mean=('recovery_s','mean')).round(3))
plt.rcParams.update({'font.size':11,'text.color':'#173047','axes.labelcolor':'#173047','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#405769','ytick.color':'#405769','pdf.fonttype':42})
methods=['PPO','Oracle','RMA'];colors=['#195FA3','#BC560C','#007968']
def page(n,title,subtitle):
 fig=plt.figure(figsize=(12,7.3))
 fig.text(.055,.935,'GO1    /    POLICY EVALUATION                                         5 TRAINING SEEDS     •     16,800 EPISODES                                       0'+str(n)+'   /   02',fontsize=10,weight='bold',color='#007968')
 fig.text(.055,.845,title,fontsize=22,weight='bold')
 fig.text(.055,.791,subtitle,fontsize=12)
 return fig
def finish(fig,name,lines):
 for i,line in enumerate(lines):fig.text(.055,.20-.046*i,line,fontsize=11 if i<2 else 10,color='#173047' if i<2 else '#486071',weight='bold' if i==0 else 'normal')
 pdf.savefig(fig);fig.savefig(out/(name+'.png'),dpi=200);plt.close(fig)
with PdfPages(out/'Go1_results.pdf') as pdf:
 fig=page(1,'PPO had the highest mean return in all three settings','Each dot represents one training seed. Diamonds mark the five-seed means. Higher return is better.')
 for j,(g,title,lim) in enumerate([('in_dist','In distribution',(12,14.6)),('ood','Out of distribution',(7.9,10.5)),('change','Abrupt changes',(12,14.6))]):
  ax=fig.add_axes([.095+.312*j,.32,.205,.35]);ax.set_title(title,weight='bold',pad=15)
  ax.grid(axis='x',alpha=.23);ax.set_axisbelow(True);ax.set_xlim(*lim);ax.set_ylim(-.5,2.5)
  for i,h in enumerate(methods):
   x=b[(b.group==g)&(b.method==h)].mean_return.to_numpy()
   ax.scatter(x,2-i+np.linspace(-.16,.16,5),color=colors[i],alpha=.62,s=38)
   ax.scatter(x.mean(),2-i,marker='D',color=colors[i],edgecolor='white',s=80)
   ax.text(lim[1],2-i,f'{x.mean():.2f}',ha='left',va='center',weight='bold',color=colors[i])
  ax.set_yticks([2,1,0],methods);ax.tick_params(length=0,pad=6)
 finish(fig,'returns',['RMA minus PPO averaged −0.64 in distribution, −0.33 out of distribution and −0.75 across change trials.','Paired 95% intervals were [−1.11, −0.17], [−1.05, 0.39] and [−1.41, −0.10], respectively. The OOD gap remains uncertain.','Each trial lasted up to 10 s at a target speed of 1 m/s. Returns include the first fall reward. Axis ranges differ by panel.','Intervals use five paired seed differences and a t distribution. These exploratory comparisons use one evaluation seed (0).'])
 fig=page(2,'Combined changes accounted for every fall in change trials','When only friction, payload or motor strength changed at 5 s, all three policies stayed upright in all 480 trials per policy.')
 sub=e[e.scenario=='chg_all_hard']
 for j,(metric,title,lim) in enumerate([('fell','Falls out of 160',34),('recovered','Recoveries out of 160',190),('recovery_s','Time to recovery (s)',.65)]):
  ax=fig.add_axes([.095+.312*j,.32,.205,.35]);ax.set_title(title,weight='bold',pad=15)
  ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.set_xlim(0,lim);ax.set_ylim(-.5,2.5)
  for i,h in enumerate(methods):
   x=sub[sub.method==h][metric];val=x.mean() if j==2 else x.sum()
   ax.barh(2-i,val,height=.43,color=colors[i]);ax.text(val+.025*lim,2-i,f'{val:.3f}' if j==2 else str(int(val)),va='center',weight='bold')
  ax.set_yticks([2,1,0],methods);ax.tick_params(length=0,pad=6)
 finish(fig,'changes',['Under simultaneous changes, PPO recovered in 158 of 160 trials. Oracle recovered in 135 and RMA in 130.','A policy can recover and later fall. The recovery time panel pools successful trials only, so read it with the success counts.','Recovery starts when speed stays at or above 80% of the pre-change one-second mean for a full second.','Friction changed from 0.8 to 0.25, payload from 0 to 4.5 kg and motor strength from 1.0 to 0.7. Oracle uses the true parameters.'])
