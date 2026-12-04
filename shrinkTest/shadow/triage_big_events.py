"""Per-moving-sample residuals + event class (big_dip/big_spike/mid/normal) from the shrink-test
samples, joined with the v3 tracker (speed, tracker ROI temp). Run from the repo root."""
import pandas as pd, numpy as np, glob, json, sys
sys.path.insert(0,'shrinkTest'); from analyze_shrink import rolling_residual
cfg=json.load(open('thermalFeatures/retrack_v3_2026-10/stage7/stage7_sessions_config_retrack_v3_2026-10.json'))
rows=[]
for p in sorted(glob.glob('shrinkTest/samples/*_shrink_samples.csv')):
    s=pd.read_csv(p).dropna(subset=['dorsal_orig']).sort_values('thermal_t'); lane=s.lane.iloc[0]
    tr=pd.read_csv(cfg[lane]['tracking_csv'])
    tr=tr[tr.mouse_roi_valid==True].sort_values('elapsed_time_sec')
    tr['speed']=np.hypot(tr.mouse_centroid_x.diff(),tr.mouse_centroid_y.diff())/tr.elapsed_time_sec.diff()
    s=pd.merge_asof(s,tr[['elapsed_time_sec','speed','mouse_area_px','mouse_surface_temp_max']].rename(columns={'elapsed_time_sec':'t_tr'}),left_on='thermal_t',right_on='t_tr',direction='nearest',tolerance=1.0)
    mv=s[~s.stationary.astype(bool)].copy()
    mv['res']=rolling_residual(mv.thermal_t.values,mv.dorsal_orig.values)
    ok=mv.mouse_surface_temp_mean.notna()
    mv.loc[ok,'res_tracker']=rolling_residual(mv.thermal_t[ok].values,mv.mouse_surface_temp_mean[ok].values)
    mv['dorsal_minus_tracker']=mv.dorsal_orig-mv.mouse_surface_temp_mean
    rows.append(mv)
d=pd.concat(rows)
d['cls']=np.select([d.res<-4,d.res>4,d.res.abs()<1],['big_dip','big_spike','normal'],'mid')
g=d.groupby('cls')
print(g.size())
print(g[['res','res_tracker','dorsal_minus_tracker','ring_floor_mean','speed','n_px','mouse_area_px','local_edge_refined']].median().round(2))
for c in ['big_dip','big_spike']:
    x=d[d.cls==c]
    print(c,'tracker shows same-sign >2C dev:',((np.sign(x.res_tracker)==np.sign(x.res))&(x.res_tracker.abs()>2)).mean().round(2),
          ' dorsal within 1.5C of ring floor:',((x.dorsal_orig-x.ring_floor_mean).abs()<1.5).mean().round(2))
print(d[d.cls.isin(['big_dip','big_spike'])].groupby(['lane','cls']).size().unstack(fill_value=0))
d.to_csv('shrinkTest/shadow/triage_moving.csv',index=False)
