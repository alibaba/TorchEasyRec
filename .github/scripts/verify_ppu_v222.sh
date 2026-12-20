#!/usr/bin/env bash
set -eo pipefail
export PYTHONPATH=.
export OMP_NUM_THREADS=2
export MKL_THREADING_LAYER=GNU
export TZREC_TEST_TIMEOUT_SCALE=4
python - <<'PY'
import sys
import torch
from importlib.metadata import version
from tzrec.ops import is_ppu_arch
from flash_attn_interface import flash_attn_varlen_func
from transformer_engine import pytorch as te
assert sys.version_info[:2] == (3, 12)
assert torch.__version__.split("+")[0] == "2.13.0" and torch.version.cuda == "13.0"
assert is_ppu_arch(), "PPU device is required"
assert "ppu" in version("flash-attn-3") and "ppu" in version("transformer-engine")
print(torch.cuda.get_device_name(0), version("flash-attn-3"), version("transformer-engine"))
x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
layer = te.Linear(64, 32, params_dtype=torch.bfloat16, device="cuda")
y = layer(x)
torch.testing.assert_close(y, torch.nn.functional.linear(x, layer.weight, layer.bias))
y.float().square().mean().backward()
assert torch.isfinite(x.grad).all()
PY
python -m unittest -v \
  tzrec.modules.genrec.shared_prefix_attention_test \
  tzrec.modules.genrec.backbone.mcore_backbone_test \
  tzrec.optim.optimizer_test \
  tzrec.utils.dynamicemb_util_test \
  tzrec.tests.rank_integration_test.RankIntegrationTest.test_multi_tower_din_with_dynamicemb_rocksdb
