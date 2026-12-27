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

import importlib.util
import unittest

import torch
from parameterized import parameterized

from tzrec.modules.genrec.shared_prefix_attention import (
    left_pad,
    shared_prefix_flash_attention,
)
from tzrec.ops import is_ppu_arch
from tzrec.utils.test_util import (
    mark_ci_scope,
    nv_gpu_unavailable,
    parameterized_name_func,
)


class SharedPrefixAttentionTest(unittest.TestCase):
    """Unit tests for left padding and shared-prefix varlen FlashAttention."""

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

    @parameterized.expand(
        [["flash_attention_2"], ["flash_attention_3"]],
        name_func=parameterized_name_func,
    )
    @unittest.skipIf(*nv_gpu_unavailable)
    @mark_ci_scope("gpu")
    def test_shared_prefix_attention_isolates_targets(self, attn_kernel: str) -> None:
        package = "flash_attn_3" if attn_kernel == "flash_attention_3" else "flash_attn"
        if package == "flash_attn_3" and torch.cuda.get_device_capability() != (9, 0):
            self.skipTest("The flash_attn_3 wheel requires SM90")
        if importlib.util.find_spec(package) is None:
            self.skipTest(f"{package} is required")
        if (
            attn_kernel == "flash_attention_3"
            and not is_ppu_arch()
            and torch.cuda.get_device_capability()[0] != 9
        ):
            self.skipTest("The FA3 CUDA wheel requires Hopper.")
        generator = torch.Generator(device="cuda").manual_seed(0)
        q, k, v = [
            torch.randn(
                6,
                2,
                8,
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
                requires_grad=True,
            )
            for _ in range(3)
        ]
        actual = shared_prefix_flash_attention(
            q,
            k,
            v,
            cu_seqlens_q=torch.tensor([0, 4, 6], device="cuda", dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32),
            max_seqlen_q=4,
            max_seqlen_k=4,
            attn_kernel=attn_kernel,
            kv_indices=torch.tensor([0, 1, 2, 3, 0, 1, 4, 5], device="cuda"),
        )
        mask = torch.ones(6, 6, device="cuda", dtype=torch.bool).tril()
        mask[4:, 2:4] = False
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(0, 1),
            k.float().transpose(0, 1),
            v.float().transpose(0, 1),
            attn_mask=mask,
        ).transpose(0, 1)
        torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            torch.autograd.grad(actual.float().square().sum(), (q, k, v)),
            torch.autograd.grad(expected.square().sum(), (q, k, v)),
            atol=3e-2,
            rtol=3e-2,
        )


if __name__ == "__main__":
    unittest.main()
