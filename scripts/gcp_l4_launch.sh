#!/usr/bin/env bash
# Launch a self-deleting GCP Spot NVIDIA L4 (g2-standard-8, ~$0.30/hr) training VM.
#
# Reuses cached `gs://clae-bengali-data-511904/subsets/50h_v3_6.tar` ($0/mo Always Free
# in us-central1, $0 intra-region transfer), auto-resumes from HF Hub, logs to W&B,
# and auto-deletes the VM immediately when training exits (so you never pay for idle VMs).
#
# Usage:
#   ./scripts/gcp_l4_launch.sh <run_id> [max_steps=3500] [batch_size=80] [extra_overrides...]
#
# Example (VISReg=0 ablation on cont-w2v2):
#   ./scripts/gcp_l4_launch.sh v3_7-cont-w2v2-novis-l4-3500 3500 80 \
#     model.target_projector.enabled=true loss.jepa.target_source=frontend \
#     loss.jepa.loss_type=infonce loss.jepa.stop_grad_target=false \
#     loss.reg_type=visreg loss.visreg.weight=0.0
set -euo pipefail

RUN_ID="${1:?Usage: $0 <run_id> [max_steps] [batch_size] [extra_overrides...]}"
MAX_STEPS="${2:-3500}"
BATCH_SIZE="${3:-80}"
shift $(( $# >= 3 ? 3 : $# ))
EXTRA_OVERRIDES=("$@")

PROJECT="${GCP_PROJECT:-personal-projects-511904}"
ZONE="${GCP_ZONE:-us-central1-a}"
BUCKET="${GCS_BUCKET:-clae-bengali-data-511904}"
MACHINE_TYPE="${GCP_MACHINE_TYPE:-g2-standard-8}"
IMAGE_FAMILY="common-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT="deeplearning-platform-release"
REPO_URL="https://github.com/Aryan3212/continuous-latent-autoencoder.git"
REPO_BRANCH="v2-50hz-vocos-visreg"
CONFIG_PATH="${CLAE_CONFIG:-configs/v3_6_subset_mvct_50hz.yaml}"
HF_MODEL_REPO="${HF_MODEL_REPO:-aryan3212/clae-checkpoints}"

# Read local secrets without hardcoding them in git
WANDB_API_KEY="${WANDB_API_KEY:-}"
if [[ -z "$WANDB_API_KEY" && -f .env ]]; then
  WANDB_API_KEY="$(grep -E '^WANDB_API_KEY=' .env | head -n1 | cut -d= -f2- | tr -d "\"'")"
fi
HF_TOKEN="${HF_TOKEN:-}"
if [[ -z "$HF_TOKEN" && -f "$HOME/.cache/huggingface/token" ]]; then
  HF_TOKEN="$(cat "$HOME/.cache/huggingface/token" | tr -d '\r\n')"
fi

VM_NAME="clae-$(echo "$RUN_ID" | tr '[:upper:]_' '[:lower:]-' | cut -c1-45)-$(date +%H%M)"
WARMUP_STEPS=$(( MAX_STEPS / 10 ))
(( WARMUP_STEPS < 200 )) && WARMUP_STEPS=200
(( WARMUP_STEPS > 2000 )) && WARMUP_STEPS=2000

OVERRIDES_QUOTED=""
for ov in "${EXTRA_OVERRIDES[@]}"; do
  OVERRIDES_QUOTED+=" $(printf '%q' "$ov")"
done

STARTUP_FILE="$(mktemp)"
trap 'rm -f "$STARTUP_FILE"' EXIT

cat > "$STARTUP_FILE" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/clae-train.log) 2>&1

cleanup() {
  echo "[gcp] Training finished (exit=\$?). Auto-deleting Spot VM ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --zone="${ZONE}" --project="${PROJECT}" --quiet || true
}
trap cleanup EXIT

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_API_KEY=$(printf '%q' "$WANDB_API_KEY")
export HF_TOKEN=$(printf '%q' "$HF_TOKEN")
export HF_MODEL_REPO=$(printf '%q' "$HF_MODEL_REPO")

apt-get update -qq && apt-get install -y -qq ffmpeg libsndfile1 git >/dev/null
pip install -q torch torchaudio numpy pydantic pyyaml python-dotenv soundfile huggingface_hub wandb

mkdir -p /tmp/50h_v3_6 /tmp/runs
echo "[data] Streaming gs://${BUCKET}/subsets/50h_v3_6.tar -> /tmp/50h_v3_6 ..."
gcloud storage cp "gs://${BUCKET}/subsets/50h_v3_6.tar" /tmp/50h_v3_6.tar
tar -xf /tmp/50h_v3_6.tar -C /tmp/50h_v3_6
rm -f /tmp/50h_v3_6.tar

git clone -b "${REPO_BRANCH}" --single-branch "${REPO_URL}" /tmp/repo
cd /tmp/repo

RESUME_PATH="/tmp/runs/${RUN_ID}/checkpoints/last.pt"
if [[ -n "\${HF_TOKEN}" ]]; then
  python3 scripts/housekeeping.py fetch-checkpoint \
    --repo-id "${HF_MODEL_REPO}" \
    --config-name "${CONFIG_PATH}" \
    --run-id "${RUN_ID}" \
    --dest "\${RESUME_PATH}" || true
fi

RESUME_ARGS=()
if [[ -f "\${RESUME_PATH}" ]]; then
  RESUME_ARGS=(--resume "\${RESUME_PATH}")
fi

python3 -u train.py \
  --config "${CONFIG_PATH}" \
  run.out_dir=/tmp/runs \
  run.run_id="${RUN_ID}" \
  run.wandb.name="${RUN_ID}" \
  run.wandb.enabled=true \
  run.amp=true \
  run.amp_dtype=bf16 \
  run.hf_repo_id="${HF_MODEL_REPO}" \
  run.hf_auto_publish=true \
  data.train_manifest=/tmp/50h_v3_6/train.jsonl \
  data.val_manifest=/tmp/50h_v3_6/val.jsonl \
  data.num_workers=6 \
  train.batch_size="${BATCH_SIZE}" \
  train.grad_accum_steps=1 \
  train.max_steps="${MAX_STEPS}" \
  optim.scheduler.total_steps="${MAX_STEPS}" \
  optim.scheduler.warmup_steps="${WARMUP_STEPS}" \
  ${OVERRIDES_QUOTED} \
  "\${RESUME_ARGS[@]}"
EOF

echo "Launching Spot L4 VM: ${VM_NAME} (${MACHINE_TYPE} in ${ZONE}) for ${RUN_ID} (${MAX_STEPS} steps, bs=${BATCH_SIZE})..."
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT}" \
  --zone="${ZONE}" \
  --machine-type="${MACHINE_TYPE}" \
  --provisioning-model=SPOT \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --boot-disk-size=60GB \
  --boot-disk-type=pd-balanced \
  --image-family="${IMAGE_FAMILY}" \
  --image-project="${IMAGE_PROJECT}" \
  --scopes=cloud-platform \
  --metadata-from-file="startup-script=${STARTUP_FILE}"

echo "VM ${VM_NAME} started! Watch logs with:"
echo "  gcloud compute ssh ${VM_NAME} --zone=${ZONE} --project=${PROJECT} -- 'tail -f /var/log/clae-train.log'"
