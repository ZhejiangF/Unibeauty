#!/usr/bin/env bash
set -euo pipefail

cd /content/unibeauty_v3
echo "=== [Step 0] Running CUDA Forward/Backward Smoke Test ==="
python3 - <<'PY'
import torch
import unibeauty_v3_model as m

net = m.HybridBeautyNet10(pretrained=False).cuda()
x = torch.randn(2, 3, 224, 224, device="cuda")
g = torch.randn(2, 32, device="cuda")
a = torch.rand(2, 8, device="cuda")
out = net(x, x, g, a)
loss = out["score_10"].mean() + out["bone_score_10"].mean()
loss.backward()
print("SMOKE_TEST_PASSED:", out["score_10"].shape, out["prob_41"].shape, torch.cuda.get_device_name(0))
PY

echo "=== [Step 1] Building Multi-Source Supervised & Unsupervised Datasets ==="
python3 -u build_datasets_v3.py \
  --data-dir /content/unibeauty_v3_data \
  --celeba-unlab 1400 \
  --celeba-audit 600 \
  --fairface-unlab 1000 \
  --fairface-val 560

echo "=== [Step 2] Running Two-Phase Supervised + Unsupervised EMA Training & 4-Perspective Stress Evaluation ==="
python3 -u train_and_eval_v3.py \
  --data-dir /content/unibeauty_v3_data \
  --out-dir /content/unibeauty_v3_runs \
  --phase1-epochs 5 \
  --phase2-epochs 6 \
  --batch-size 32 \
  --lr 2.2e-4

cp -f /content/unibeauty_v3_data/yunet_to_mesh32_calib.npz /content/unibeauty_v3_runs/ 2>/dev/null || true
echo "=== ALL_PIPELINE_STEPS_COMPLETED ==="
