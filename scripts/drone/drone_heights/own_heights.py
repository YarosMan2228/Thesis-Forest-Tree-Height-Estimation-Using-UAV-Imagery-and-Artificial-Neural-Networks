"""Drone-measured heights of individual trees from the side photos (camera ~horizontal, drone at canopy level).
For every image column the skyline row gives the elevation angle of the crown top; the horizontal distance to the tree comes from the
GPS position of the drone and the ALS-2013 top position; h = Z0 + H + d*tan(theta) - z_ground(tree).
Run from the project root with .venv python."""
import os, sys, math, json
import numpy as np, pandas as pd, cv2
from pathlib import Path
sys.path.insert(0, 'scripts/drone'); import own_flight as of

SITE = sys.argv[1]            # uzvaras | mezaparks
OUT = Path('docs/drone_measured_heights')
F = 1906.25
TOL = float(sys.argv[2]) if len(sys.argv)>2 else 5.0
THMIN = float(sys.argv[3]) if len(sys.argv)>3 else 1.0
if SITE == 'uzvaras':
    RAW = Path('data/drone_lv/raw/2026-10-19_neo2_uzvaras'); Z0 = 2.42
    SER = sorted(Path('runs/final_drone_test_2026-10-19').glob('s*_50m'))
else:
    RAW = Path('data/drone_lv/raw/2026-10-18_neo2_mezaparks'); Z0 = 7.52
    SER = sorted(p for p in Path('runs/own_flight_2026-10-18_mezaparks').glob('s*') if (p / 'tree_tops.csv').exists())
print('series', [s.name for s in SER])
tops = []
for s in SER:
    t = pd.read_csv(s / 'tree_tops.csv'); t['series'] = s.name; tops.append(t)
tops = pd.concat(tops, ignore_index=True)
tops = tops.drop_duplicates(subset=['x', 'y']).reset_index(drop=True)
TX, TY = tops.x.values, tops.y.values
TZ = tops.h_ref.values + tops.z_ground.values  # ALS 2013 top elevation
print('tops', len(tops))

fr = of.read_frames(RAW); fr['frame'] = fr.frame.str[19:23]
side = fr[(fr.pitch.abs() < 5) & (fr.H > 3) & (fr.H < 40)].copy()
print('side photos', len(side))
rows = []
for s in side.itertuples():
    fn = [f for f in os.listdir(RAW) if f[19:23] == s.frame][0]
    im = cv2.imdecode(np.fromfile(str(RAW / fn), np.uint8), 1)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    sky = ((hsv[..., 0] >= 90) & (hsv[..., 0] <= 130) & (hsv[..., 2] > 150)) | (hsv[..., 2] > 235)
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    zc = Z0 + s.H
    dx, dy = TX - s.x, TY - s.y
    dist_all = np.hypot(dx, dy)
    for u in range(300, 3700, 20):
        nz = np.nonzero(sky[:, u] == 0)[0]
        if not len(nz) or nz[0] < 50: continue
        th = math.radians(s.pitch) + math.atan((1500 - nz[0]) / F)
        if math.degrees(th) < THMIN: continue
        blk = hsv[nz[0] + 6: nz[0] + 30, max(u - 6, 0): u + 7].reshape(-1, 3)
        hh, ss = np.median(blk[:, 0]), np.median(blk[:, 1])
        if not (ss > 60 and 5 <= hh <= 90): continue   # foliage under the skyline, not buildings or the Ferris wheel
        az = math.radians(s.yaw) + math.atan((u - 2000) / F)
        ux, uy = math.sin(az), math.cos(az)
        along = dx * ux + dy * uy
        lat = np.abs(-dx * uy + dy * ux)
        m = (along > 6) & (along < 220) & (lat < 2.0)
        if not m.any(): continue
        idx = np.nonzero(m)[0]
        d = along[idx]
        th_pred = np.arctan((TZ[idx] + 2.4 - zc) / d)   # skyline-forming tree = highest predicted elevation angle (typical growth 2.4 m)
        k = int(np.argmax(th_pred)); j = idx[k]
        top_obs = zc + d[k] * math.tan(th)
        if abs(top_obs - (TZ[j] + 2.4)) > TOL: continue
        rows.append(dict(th=math.degrees(th), zg=float(tops.z_ground[j]), x=float(tops.x[j]), y=float(tops.y[j]), dx=float(s.x), dy=float(s.y), frame=s.frame, H=s.H, u=u, tree=int(j), d=float(d[k]), lat=float(lat[j]), h_d=float(top_obs - tops.z_ground[j]), h_als=float(tops.h_ref[j]), series=tops.series[j], tree_id=tops.tree_id[j]))
R = pd.DataFrame(rows)
print('column hits', len(R))
R.to_csv(OUT / f'cols_{SITE}_t{int(TOL)}.csv', index=False)
# per photo+tree: max over columns (silhouette top), need >=2 columns; then median over photos
def pick(df):
    df = df.sort_values('lat').head(3)
    return pd.Series(dict(h_d=df.h_d.median(), n=len(df), d=df.d.median(), lat=df.lat.min(), h_als=df.h_als.iloc[0], series=df.series.iloc[0], tree_id=df.tree_id.iloc[0], H=df.H.iloc[0]))
g = R.groupby(['tree', 'frame']).apply(pick).reset_index()
g = g[(g.lat < 1.5)]
T = g.groupby('tree').agg(h_d=('h_d', 'median'), h_d_min=('h_d', 'min'), h_d_max=('h_d', 'max'), n_photos=('frame', 'size'), d=('d', 'median'), h_als=('h_als', 'first'), series=('series', 'first'), tree_id=('tree_id', 'first')).reset_index(drop=True)
T['diff'] = T.h_d - T.h_als
print(T.describe().to_string())
T.to_csv(OUT / f'trees_{SITE}.csv', index=False)
print(len(T), 'trees')
