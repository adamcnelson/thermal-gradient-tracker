# Dorsal-surface partial-volume tests (2026-12-03)

Two test-only studies of Stage 7's dorsal surface temperature (`dorsal_mean_c` /
frame `mouse_surface_temp_mean_c`). Both re-run the production Stage 7 code
unchanged (retrack_v3 config) and intercept the dorsal measurement. Nothing in
`src/` or `scripts/` was modified.

## 1. Shrinking the mask (`run_shrink_test.py`, `analyze_shrink.py`, `results/`)

The warped thermal-space dorsal mask is cut to its innermost 90/80/70/50% of area,
ranked by distance from the edge.

- Shrinking monotonically reduces floor coupling, jitter and dip/spike counts,
  with no plateau.
- It also raises the reading: +0.55 °C at 80%, +1.2 °C at 50%.
- Almost all large (>4 °C) dips/spikes survive even the 50% mask.

Conclusion: those events are a mask-*placement* problem, not an edge-trim problem.

## 2. Shadow (`shadow/`)

**Cause.** The mouse is black and the floor white. RGB segmentation thresholds
|frame − background|, so the soft gray shadow is segmented as mouse. Stage 7 aligns
the centroid of that mask (mouse + shadow) to the thermal tracker's centroid. This
shifts the real body away from the shadow side, onto the floor. `local_edge_refine`
then sometimes "corrects" the shifted mask onto hot floor, which produces spikes.

**Shadow detector.** In frame/background ratio, the body sits around 0.05 and the
shadow/penumbra around 0.3–0.65. "Shadow-free" means ratio < 0.2. Registration is
redone on the shadow-free loose mask (same production functions), and dorsal is
measured over the shadow-free core.

**Result, full time series, 4 lanes, 1,976 moving samples**
(`shadow/results/full_timeseries_summary.md`). Dips/spikes and jitter don't use the
tracker. All 4 lanes improve on every measure.

| variant | floor slope | jitter (robust SD) | dips | spikes | \|err\| vs tracker* |
|---|---|---|---|---|---|
| production | 0.389 | 1.37 °C | 352 | 370 | 1.67 °C |
| edge refine off | 0.338 | 1.31 °C | 334 | 349 | 1.51 °C |
| **shadow-free re-registered** | **0.217** | **0.67 °C** | **127** | **198** | **0.54 °C** |
| (for reference: shrink to 50%) | 0.250 | 0.85 °C | 233 | 244 | – |

\*Partly circular: every variant is anchored to the tracker centroid.

- Shadow-free registration beats even the 50% shrink while keeping the whole body.
- It raises mean dorsal by about +0.9 °C, because there is less floor in the mask.
- Turning edge refinement off alone helps only a little: the shadow-shifted
  registration is the root cause.

**Caveats**
- **Test_3 excluded from the table.** The local `croppedSeqFiles` crop for Test_3 does
  not match the Alcova crop that production and the v3 tracker used. Locally, edge
  refinement fires 99%/77% against production's 31%/27%. Re-run on the Alcova crop
  (edge refinement then 32%/27%, matching production), Test_3 improves the same way:
  - Front: dips 99→73, spikes 82→64, jitter 1.26→0.93 °C.
  - Back: dips 185→103, spikes 177→89, jitter 1.56→0.79 °C.
  - Mean dorsal +1.0/+1.4 °C.
- Local (Mac) vs cluster Stage 7 differs slightly in a few % of samples (median
  0.02 °C; posture agreement 90–98%), from video decoding. This predates this change.
- Remaining spikes (198) include real changes, e.g. the mouse leaving the hot end,
  which the tracker shows too.
- Only the 0.2 and 0.3 ratio cut-offs were tried; 0.2 was slightly better.
- Tested on Test_3/4/7 (3 sessions, 6 lanes); the full 85-lane run is the SLURM job below.

## 3. In production: `stage7_real_run.py --shadow-free-registration`

Opt-in; off by default. Thresholds are `SHADOW_MAX_RATIO = 0.2` and
`SHADOW_FREE_MIN_PX = 20`, with fallback to the full mask below that.

What it changes, per sample:
- **Registration** (centroid correction + `local_edge_refine`) uses the shadow-free mask.
- **Dorsal** is measured over the shadow-free core of the dorsal mask.
- **Warm spot and tail ΔT** keep their own masks but use the new registration.
- **Outputs:** frame_output gains `shadow_free_fallback`, and qc_report gains
  `shadow_free_registration` / `n_shadow_free_fallback`.

Verified 2026-12-03:
- Flag off is identical to the old code (Test_4, 269/269 samples, same 18 columns).
- Flag on reproduces `t_excl_rereg` (Test_4 269/269, Test_7_Back 695/696; the one
  exception fell back).
- Side effects:
  - Tail ΔT gets more valid samples (Test_4 252→266, Test_7_Back 537→596; Test_3
    +15/+27) and shifts about −0.2 °C.
  - Warm spot is unchanged on Test_4.
  - QC-ok rises 2–4 points.
- Unit tests: `tests/test_landmarks_rgb_landmarks.py::TestShadowFreeMask`.

Full-dataset run: `slurm/run_stage7_variant.sbatch` (RUN_TAG=retrack_v3_shadowfree_2026-12),
R data version `retrack_v3_shadowfree_2026-12`.

## Files
- `samples/`: per-sample shrink variants.
- `results/`: shrink metrics and figures.
- `shadow/triage_moving.csv`: per-moving-sample residuals and event class
  (built by `shadow/triage_big_events.py`).
- `capture_shadow_samples.py` → `shadow/npz/`: per-sample RGB crop, background,
  masks, homography and thermal frame, for big events + controls.
- `analyze_shadow.py`: shadow tests on captured samples, with QC overlays in
  `shadow/qc_core0.20/` (blue = production, green = shadow-free, + = tracker,
  plus a ±20 s trace).
- `run_shadowfree_full.py` → `shadow/full/`; `analyze_shadowfree_full.py` →
  `shadow/results/`.
- `shadow/edge_shift_check.py`: the diagnostic that exposed the Test_3 crop mismatch.
