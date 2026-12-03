# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from tzrec.modules.genrec.backbone import create_backbone_ops
from tzrec.modules.genrec.backbone.hf_backbone import (
    HFPaddedBackboneOps,
    HFVarlenBackboneOps,
    _padded_sdpa_attention,
)
from tzrec.protos.models.genrec_model_pb2 import GenRecModelConfig


class HFBackboneOpsTest(unittest.TestCase):
    """CPU unit tests for HF BackboneOps selection and guards."""

    def test_factory_selects_varlen_or_padded_and_rejects_fa3(self) -> None:
        self.assertIsInstance(
            create_backbone_ops(GenRecModelConfig(attn_kernel="flash_attention_2")),
            HFVarlenBackboneOps,
        )
        self.assertIsInstance(
            create_backbone_ops(GenRecModelConfig(attn_kernel="sdpa")),
            HFPaddedBackboneOps,
        )
        with self.assertRaisesRegex(ValueError, "flash_attention_3"):
            create_backbone_ops(GenRecModelConfig(attn_kernel="flash_attention_3"))

    def test_padded_sdpa_attention_disables_cudnn(self) -> None:
        with mock.patch(
            "tzrec.modules.genrec.backbone.hf_backbone.sdpa_attention_forward",
            side_effect=lambda *args, **kwargs: torch.backends.cuda.cudnn_sdp_enabled(),
        ):
            self.assertFalse(_padded_sdpa_attention())

    def test_varlen_shared_prefix_rejects_sliding_window_and_softcap(self) -> None:
        ops = HFVarlenBackboneOps(torch.float32)
        for attr, val in (("use_sliding_window", True), ("attn_logit_softcapping", 30)):
            lm = SimpleNamespace(config=SimpleNamespace(**{attr: val}))
            with self.assertRaisesRegex(ValueError, "sliding-window"):
                ops.shared_prefix_logits(
                    lm, torch.zeros(1, 4), torch.tensor([0, 1]), mock.Mock()
                )


if __name__ == "__main__":
    unittest.main()
