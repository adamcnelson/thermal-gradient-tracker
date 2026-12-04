"""Direction/size of local_edge_refine's shift, with production (loose) vs shadow-free registration masks."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_shadow import lane_context, warp_mask_to_thermal, centroid
from scripts import stage7_real_run as s7
ctx = lane_context(); rows = []
for p in sorted(glob.glob(str(Path(__file__).parent / 'npz/*.npz'))):
    d = np.load(p); lane = Path(p).stem.rsplit('_t', 1)[0]; th = d['thermal']
    ratio = d['crop'] / np.maximum(d['bg'], 1); loose = d['mask_loose'].astype(bool)
    xy = ctx[lane]['lookup'](float(d['thermal_t']))
    r = dict(lane=lane, t=float(d['thermal_t']), cls=str(d['cls']))
    for name, m in [('loose', loose), ('core', loose & (ratio < 0.25))]:
        if m.sum() < 20: continue
        H1, corr = s7.registration_correction_homography(ctx[lane]['H0'], m, th.shape, xy)
        dx, dy, imp, b, s = s7.local_edge_refine(th, warp_mask_to_thermal(m, H1, th.shape))
        r.update({f'{name}_edx': dx if imp else 0, f'{name}_edy': dy if imp else 0, f'{name}_imp': imp})
    # where is the shadow relative to the body, in thermal px (warp both with the base H)
    wl = warp_mask_to_thermal(loose, ctx[lane]['H0'], th.shape); wc = warp_mask_to_thermal(loose & (ratio < 0.25), ctx[lane]['H0'], th.shape)
    cl, cc = centroid(wl), centroid(wc); r.update(shadow_dx=cl[0] - cc[0], shadow_dy=cl[1] - cc[1])
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(Path(__file__).parent / 'edge_shift_check.csv', index=False)
pd.set_option('display.width', 200)
print(df.groupby('lane')[['loose_edx', 'loose_edy', 'core_edx', 'core_edy', 'shadow_dx', 'shadow_dy']].median().round(1))
print(df.groupby('lane')[['loose_imp', 'core_imp']].mean().round(2))
