import pandas as pd,numpy as np,json,sys
W='docs/drone_measured_heights/'
rm=lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
Z0={'uzvaras':2.42,'mezaparks':7.52}
ftu=pd.read_csv('runs/final_drone_test_2026-10-19/final_test_trees.csv')
ftu['series']=ftu.tree_id.str.split(':').str[0]; ftu['tid']=ftu.tree_id.str.split(':').str[1]
ftm=pd.read_csv('runs/ft_own_riga_595/test_trees.csv'); ftm=ftm[ftm.series.str.startswith('mez')].copy()
ftm['tid']=ftm.tree_id.str.split(':').str[1]; ftm['series']=ftm.series.str.replace('mez_','')+'_50m'
def build(site,tol):
    R=pd.read_csv(W+f'cols_{site}_t{tol}.csv').rename(columns={'tree_id':'tid'}); R=R[R.lat<1.5]
    def pick(df):
        df=df.sort_values('lat').head(3)
        return pd.Series(dict(h_d=df.h_d.median(),th=df.th.median(),d=df.d.median(),H=df.H.iloc[0],zg=df.zg.iloc[0],h_als=df.h_als.iloc[0]))
    g=R.groupby(['series','tid','frame']).apply(pick).reset_index()
    g['alt']=g.H+Z0[site]-g.zg
    best=g.sort_values('th').groupby(['series','tid']).head(1)
    agg=g.groupby(['series','tid']).agg(n=('frame','size'),hmin=('h_d','min'),hmax=('h_d','max')).reset_index()
    T=best.merge(agg,on=['series','tid']); T['site']=site
    P=(ftu if site=='uzvaras' else ftm)[['series','tid','h','K2','T2R','FT','visual']]
    return T.merge(P,on=['series','tid'],how='left')
A=pd.concat([build('uzvaras',5),build('mezaparks',5)],ignore_index=True)
# dedupe same physical tree seen via two series (same ALS height & close) -> keep by tid+series only
A.to_csv(W+'own_all_t5.csv',index=False)
for site in ('uzvaras','mezaparks'):
    for dmax in (40,60,100,250):
        S=A[(A.site==site)&(A.d<=dmax)]
        M=S.dropna(subset=['FT']); C=M[M.visual=='crown']
        print(f'{site} d<={dmax}: heights n={len(S)} (h {S.h_d.min():.1f}-{S.h_d.max():.1f}, photos {S.frame.nunique()}) | with preds n={len(M)} FT {rm(M.FT,M.h_d) if len(M) else 0:.2f} K2 {rm(M.K2,M.h_d) if len(M) else 0:.2f} | crown n={len(C)} FT {rm(C.FT,C.h_d) if len(C) else 0:.2f} K2 {rm(C.K2,C.h_d) if len(C) else 0:.2f} | ALS bias {np.mean(S.h_d-S.h_als):.2f}')
