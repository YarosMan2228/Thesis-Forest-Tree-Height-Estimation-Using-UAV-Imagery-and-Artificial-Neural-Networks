import pandas as pd,numpy as np,json
W='docs/drone_measured_heights/'
rm=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
A=pd.read_csv(W+'own_all_t5.csv'); A=A[(A.d<=60)&(A.th<=15)].copy()
# positions for dedup
tops=[]
for s,dirp in [('uzvaras','runs/final_drone_test_2026-10-19'),('mezaparks','runs/own_flight_2026-10-18_mezaparks')]:
    import glob,os
    for f in glob.glob(dirp+'/s*_50m/tree_tops.csv'):
        t=pd.read_csv(f); t['series']=os.path.basename(os.path.dirname(f)); t['site']=s; tops.append(t)
tops=pd.concat(tops).rename(columns={'tree_id':'tid'})
A=A.merge(tops[['site','series','tid','x','y']],on=['site','series','tid'])
A['has']=A.FT.notna()
A=A.sort_values('has',ascending=False)
keep=[]
for i,r in A.iterrows():
    if any(k['site']==r.site and np.hypot(k['x']-r.x,k['y']-r.y)<1.5 for k in keep): continue
    keep.append(r)
A=pd.DataFrame(keep)
A.to_csv(W+'own_heights_all.csv',index=False)
o={}
for s in ('uzvaras','mezaparks'):
    S=A[A.site==s]
    o[s]=dict(n=len(S),photos=int(S.frame.nunique()),hmin=S.h_d.min(),hmax=S.h_d.max(),hmean=S.h_d.mean(),als=S.h_als.mean(),diff=float((S.h_d-S.h_als).mean()),diff_sd=float((S.h_d-S.h_als).std()),d_med=S.d.median(),th_med=S.th.median(),Hmin=S.H.min(),Hmax=S.H.max(),n_pred=int(S.has.sum()),n_multi=int((S.n>=2).sum()),spread=float((S.hmax-S.hmin)[S.n>=2].mean()),lt20=int((S.h_d<20).sum()))
S=A; o['all']=dict(n=len(S),photos=int(S.frame.nunique()),hmin=S.h_d.min(),hmax=S.h_d.max(),hmean=S.h_d.mean(),diff=float((S.h_d-S.h_als).mean()),diff_sd=float((S.h_d-S.h_als).std()),r_als=float(np.corrcoef(S.h_d,S.h_als)[0,1]),n_multi=int((S.n>=2).sum()),spread=float((S.hmax-S.hmin)[S.n>=2].mean()))
X=A[A.has]
o['pred']=dict(n=len(X),by_site=X.site.value_counts().to_dict(),vis=X.visual.value_counts().to_dict(),hmin=X.h_d.min(),hmax=X.h_d.max())
for k in ('FT','K2','T2R','h'):
    e=X[k]-X.h_d; o['pred'][k]=dict(rmse=rm(X[k],X.h_d),bias=float(e.mean()),r=float(np.corrcoef(X[k],X.h_d)[0,1]))
rng=np.random.default_rng(0); dd=[]
for _ in range(10000):
    s=rng.choice(len(X),len(X)); a=X.iloc[s]; dd.append(rm(a.FT,a.h_d)-rm(a.K2,a.h_d))
o['pred']['diff']=[o['pred']['FT']['rmse']-o['pred']['K2']['rmse'],float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))]
for s_ in (-2,2): o['pred'][f'shift{s_}']=[rm(X.FT,X.h_d+s_),rm(X.K2,X.h_d+s_)]
o['pred']['FTvsALS']=[rm(X.FT,X.h),float((X.FT-X.h).mean())]
print(json.dumps(o,indent=1,default=float))
print(X[['site','tid','h_d','h','FT','K2','visual','d','th']].round(1).to_string())
