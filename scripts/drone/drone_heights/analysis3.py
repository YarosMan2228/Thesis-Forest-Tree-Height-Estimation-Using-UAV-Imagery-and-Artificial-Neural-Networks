import pandas as pd,numpy as np,json,sys
W='docs/drone_measured_heights/'
ft=pd.read_csv('runs/final_drone_test_2026-10-19/final_test_trees.csv')
ft['series']=ft.tree_id.str.split(':').str[0]; ft['tid']=ft.tree_id.str.split(':').str[1]
rm=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
def build(tol,dmax=60,vis='crown'):
    R=pd.read_csv(W+f'cols_uzvaras_t{tol}.csv').rename(columns={'tree_id':'tid'}); R=R[R.lat<1.5]
    def pick(df):
        df=df.sort_values('lat').head(3)
        return pd.Series(dict(h_d=df.h_d.median(),th=df.th.median(),d=df.d.median(),H=df.H.iloc[0],zg=df.zg.iloc[0]))
    g=R.groupby(['series','tid','frame']).apply(pick).reset_index()
    g['alt']=g.H+2.42-g.zg; g['corr']=g.h_d-g.alt
    # photo where the top is closest to camera level = measurement
    best=g.sort_values('th').groupby(['series','tid']).head(1)
    agg=g.groupby(['series','tid']).agg(n=('frame','size'),hmin=('h_d','min'),hmax=('h_d','max'),hmed=('h_d','median')).reset_index()
    T=best.merge(agg,on=['series','tid']).merge(ft,on=['series','tid'])
    T=T[(T.d<=dmax)]
    if vis=='crown': T=T[T.visual=='crown']
    return T.sort_values('h_d').reset_index(drop=True)
out={}
for tol in (3,5,8):
    for dmax in (40,60,100):
        for vis in ('crown','all'):
            X=build(tol,dmax,vis)
            print(f'tol{tol} d<={dmax} {vis}: n={len(X)} FT {rm(X.FT,X.h_d):.2f} K2 {rm(X.K2,X.h_d):.2f} | med-of-photos FT {rm(X.FT,X.hmed):.2f} K2 {rm(X.K2,X.hmed):.2f}')
X=build(5,60,'crown')
rng=np.random.default_rng(0)
o={'n':len(X),'h_min':X.h_d.min(),'h_max':X.h_d.max(),'h_mean':X.h_d.mean(),'d_med':X.d.median(),'d_min':X.d.min(),'d_max':X.d.max(),'th_min':X.th.min(),'th_max':X.th.max(),'th_med':X.th.median(),'corr_med':X['corr'].median(),'corr_max':X['corr'].max(),'alt_min':X.alt.min(),'alt_max':X.alt.max(),'n_multi':int((X.n>=2).sum()),'spread':float((X.hmax-X.hmin)[X.n>=2].mean()),'photos':int(X.frame.nunique()),'H_min':X.H.min(),'H_max':X.H.max()}
for k,c in [('FT','FT'),('K2','K2'),('T2R','T2R'),('ALS','h')]:
    e=X[c]-X.h_d; o[k]=dict(rmse=rm(X[c],X.h_d),bias=float(e.mean()),r=float(np.corrcoef(X[c],X.h_d)[0,1]))
dd=[]
for _ in range(10000):
    s=rng.choice(len(X),len(X)); a=X.iloc[s]; dd.append(rm(a.FT,a.h_d)-rm(a.K2,a.h_d))
o['diff']=[o['FT']['rmse']-o['K2']['rmse'],float(np.percentile(dd,2.5)),float(np.percentile(dd,97.5))]
for s_ in (-2,2): o[f'shift{s_}']=[rm(X.FT,X.h_d+s_),rm(X.K2,X.h_d+s_)]
o['FTvsALS']=[rm(X.FT,X.h),float((X.FT-X.h).mean())]
for nm,lo,hi in [('<22',0,22),('22-25',22,25),('>=25',25,99)]:
    Y=X[(X.h_d>=lo)&(X.h_d<hi)]
    if len(Y): o['cls'+nm]=dict(n=len(Y),FT=rm(Y.FT,Y.h_d),K2=rm(Y.K2,Y.h_d),FTb=float((Y.FT-Y.h_d).mean()))
print(json.dumps(o,indent=1,default=float))
X.to_csv(W+'own_trees_v2.csv',index=False)
print(X[['tid','series','frame','H','zg','alt','d','th','corr','h_d','n','hmin','hmax','h','FT','K2']].round(2).to_string())
