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
from unittest import mock

import torch

from tzrec.modules.shared_prefix_attention import (
    SharedPrefixFlashAttention,
    _padded_sdpa_attention,
    left_pad,
    packed_rotary_angles,
)
from tzrec.utils.test_util import create_tiny_causal_lm


class SharedPrefixAttentionTest(unittest.TestCase):
    """CPU unit tests for left padding, SDPA adapter, RoPE angles, and FA guards."""

    def test_left_pad_packs_rows_of_different_lengths(self) -> None:
        embeds = torch.arange(18, dtype=torch.float32).reshape(9, 2)
        padded, mask = left_pad(embeds, torch.tensor([0, 4, 9]), 7)

        self.assertEqual(padded.shape, (2, 7, 2))
        self.assertEqual(
            mask.tolist(),
            [[0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]],
        )
        torch.testing.assert_close(padded[0, 3:], embeds[:4])
        torch.testing.assert_close(padded[1, 2:], embeds[4:])
        torch.testing.assert_close(padded[0, :3], torch.zeros(3, 2))
        torch.testing.assert_close(padded[1, :2], torch.zeros(2, 2))
        torch.testing.assert_close(padded[:, -1], torch.stack([embeds[3], embeds[8]]))

    def test_padded_sdpa_attention_disables_cudnn(self) -> None:
        with mock.patch(
            "tzrec.modules.shared_prefix_attention.sdpa_attention_forward",
            side_effect=lambda *args, **kwargs: torch.backends.cuda.cudnn_sdp_enabled(),
        ):
            self.assertFalse(_padded_sdpa_attention())

    def test_packed_rotary_angles_shape(self) -> None:
        for model_type in ("qwen2", "qwen3"):
            lm = create_tiny_causal_lm(64, model_type=model_type)
            x = torch.zeros(5, lm.config.hidden_size)
            angles = packed_rotary_angles(lm.model.rotary_emb, x, torch.arange(5))
            head_dim = lm.config.hidden_size // lm.config.num_attention_heads
            self.assertEqual(angles.shape, (5, 1, 1, head_dim))

    def test_fa3_rejects_nonzero_dropout(self) -> None:
        with self.assertRaisesRegex(ValueError, "attention_dropout=0"):
            SharedPrefixFlashAttention("flash_attention_3", dropout_p=0.1)


if __name__ == "__main__":
    unittest.main()
