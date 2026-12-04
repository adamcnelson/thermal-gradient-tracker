#!/bin/bash
#
# run_stage7_variant.sbatch
# ---------------------------------------------------------------------------
# Re-run ONLY Stage 7 on all lanes of an existing run (BASE_RUN), with extra
# stage7_real_run.py options (STAGE7_ARGS), into a new run folder
# thermalFeatures/${RUN_TAG}/stage7/. Tracking, bouts and the Stage 7 config
# (homography, sync, entry time, mouse_id) are BASE_RUN's, unchanged, so the
# options are the only difference. Submit with:
#
#   sbatch --export=ALL,RUN_TAG=retrack_v3_shadowfree_2026-12,BASE_RUN=retrack_v3_2026-10,STAGE7_ARGS=--shadow-free-registration \
#       slurm/run_stage7_variant.sbatch
#
# Runs: retrack_v3_shadowfree_2026-12 (v3 tracking + --shadow-free-registration;
# shrinkTest/README.md).
#
# Afterwards (locally, from the repo root): Globus ${RUN_DIR} back to Alcova
# SLURM_RESULTS/${RUN_TAG}/ and thermalFeatures/${RUN_TAG}/, then join into the run's OWN
# folder (velocity from BASE_RUN's master, since tracking is unchanged):
#   python scripts/join_landmark_metadata.py \
#       --landmark-dir thermalFeatures/${RUN_TAG}/stage7/landmark_outputs \
#       --velocity-from thermalFeatures/${BASE_RUN}/retrack/master_tracking_with_metadata.csv \
#       --output-dir thermalFeatures/${RUN_TAG}/landmark_join
#   cd r_analysis_RGB_Thermal && DATA_VERSION=${RUN_TAG} scripts/run_all.sh
#
# Inputs read from Alcova (.seq/.mp4) and ${REPO_DIR}/thermalFeatures/${BASE_RUN}/;
# all output on MedicineBow: ${RUN_DIR}/
# ---------------------------------------------------------------------------
# SUBJECT TO CHANGE: filled in for Adam's MedicineBow setup (2026-10-05); per-user values
# will move to a git-ignored slurm/local.env so each clone (Adam, Lucas) sets its own.
#SBATCH --account=huddlevidmicro
#SBATCH --job-name=stage7_variant
#SBATCH --time=10:00:00
#SBATCH --qos=fast
#SBATCH --constraint=icelake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=anelso74@uwyo.edu
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

REPO_DIR="/project/huddlevidmicro/anelso74/thermal-gradient-tracker"
ALCOVA_TG="/cluster/alcova/bedfordlab/ThermalGradient"
: "${RUN_TAG:?set it: sbatch --export=ALL,RUN_TAG=<new tag>,BASE_RUN=<run>,STAGE7_ARGS=<opts> ...}"
: "${BASE_RUN:?set BASE_RUN, the run whose tracking/bouts/Stage 7 config to reuse}"
STAGE7_ARGS="${STAGE7_ARGS:-}"
BASE_CONFIG="${REPO_DIR}/thermalFeatures/${BASE_RUN}/stage7/stage7_sessions_config_${BASE_RUN}.json"
RUN_DIR="${REPO_DIR}/thermalFeatures/${RUN_TAG}"
STAGE7_CONFIG="${RUN_DIR}/stage7/stage7_sessions_config_${RUN_TAG}.json"
N_LANES=85
STAGE7_PARALLEL="${SLURM_CPUS_PER_TASK:-12}"

cd "${REPO_DIR}"
[ "${RUN_TAG}" != "${BASE_RUN}" ] || { echo "FATAL: RUN_TAG must differ from BASE_RUN" >&2; exit 1; }
[ -f "${BASE_CONFIG}" ] || { echo "FATAL: missing ${BASE_CONFIG}" >&2; exit 1; }
[ ! -d "${RUN_DIR}/stage7/landmark_outputs" ] || [ -z "$(ls "${RUN_DIR}"/stage7/landmark_outputs 2>/dev/null)" ] \
    || { echo "FATAL: ${RUN_DIR} already has Stage 7 output; use a new RUN_TAG" >&2; exit 1; }
mkdir -p "${REPO_DIR}/logs" "${RUN_DIR}/stage7/logs" "${RUN_DIR}/stage7/landmark_outputs"

module load gcc/14.2.0
module load python/3.12.0
export PATH="${REPO_DIR}/vendor/Image-ExifTool-13.59:${PATH}"
source "${REPO_DIR}/.venv/bin/activate"
command -v exiftool >/dev/null || { echo "FATAL: exiftool not on PATH (temperatures would be wrong)" >&2; exit 1; }

# Snapshot the config this run used, and how it was run.
cp "${BASE_CONFIG}" "${STAGE7_CONFIG}"
{
    echo "run_tag: ${RUN_TAG}"
    echo "base_run: ${BASE_RUN}"
    echo "stage7_args: ${STAGE7_ARGS}"
    echo "git: $(git rev-parse HEAD)"
    echo "job: ${SLURM_JOB_ID:-N/A} on $(hostname) at $(date)"
} > "${RUN_DIR}/RUN_INFO.txt"
cat "${RUN_DIR}/RUN_INFO.txt"

python -c "import json; print('\n'.join(k for k in json.load(open('${STAGE7_CONFIG}')) if not k.startswith('_')))" \
    > "${RUN_DIR}/stage7/lanes.txt"
n=$(wc -l < "${RUN_DIR}/stage7/lanes.txt")
[ "${n}" -eq "${N_LANES}" ] || { echo "FATAL: expected ${N_LANES} lanes in the Stage 7 config, got ${n}" >&2; exit 1; }

echo "=== Stage 7 (${STAGE7_ARGS:-no extra options}), ${STAGE7_PARALLEL} lanes at a time :: $(date) ==="
# shellcheck disable=SC2086  # STAGE7_ARGS is intentionally word-split into options
xargs -P "${STAGE7_PARALLEL}" -I{} sh -c \
    'python scripts/stage7_real_run.py --sessions "$1" --sessions-config "$2" --repo-dir "$3" \
         --thermal-seq-root "$4/croppedSeqFiles" --rgb-video-root "$4/Process_Jason" \
         --output-dir "$5/landmark_outputs" $6 > "$5/logs/$1.log" 2>&1 && echo "OK   $1" || echo "FAIL $1"' \
    _ {} "${STAGE7_CONFIG}" "${REPO_DIR}" "${ALCOVA_TG}" "${RUN_DIR}/stage7" "${STAGE7_ARGS}" \
    < "${RUN_DIR}/stage7/lanes.txt" | tee "${RUN_DIR}/stage7/lane_status.txt" || true

n_ok=$(grep -c "^OK" "${RUN_DIR}/stage7/lane_status.txt" || true)
n_fail=$(grep -c "^FAIL" "${RUN_DIR}/stage7/lane_status.txt" || true)
n_out=$( (ls "${RUN_DIR}"/stage7/landmark_outputs/*_frame_output.csv 2>/dev/null || true) | wc -l)
echo "Done: $(date). ${n_ok} OK, ${n_fail} failed, ${n_out} frame_output files."
if [ -n "${STAGE7_ARGS}" ] && grep -q -- "--shadow-free-registration" <<< "${STAGE7_ARGS}"; then
    n_sf=$(grep -l '"shadow_free_registration": true' "${RUN_DIR}"/stage7/landmark_outputs/*_qc_report.json 2>/dev/null | wc -l)
    echo "qc_reports confirming shadow-free registration: ${n_sf}/${n_out}"
    [ "${n_sf}" -eq "${n_out}" ] || { echo "FATAL: not every lane ran with --shadow-free-registration" >&2; exit 1; }
fi
if [ "${n_fail}" -gt 0 ] || [ "${n_out}" -ne "${N_LANES}" ]; then
    grep "^FAIL" "${RUN_DIR}/stage7/lane_status.txt" || true
    echo "See ${RUN_DIR}/stage7/logs/<lane>.log for each failure." >&2
    exit 1
fi
echo "Globus ${RUN_DIR} back to Alcova (SLURM_RESULTS/${RUN_TAG}/)."
