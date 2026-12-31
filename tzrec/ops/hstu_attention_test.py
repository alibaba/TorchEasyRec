# Copyright (c) 2025, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import gc
import random
import unittest
from typing import Optional
from unittest.mock import patch

import torch
from hypothesis import Verbosity, assume, given
from hypothesis import strategies as st

from tzrec.ops import (
    Kernel,
)
from tzrec.utils.test_util import (
    cleanup_cuda_memory,
    cutlass_hstu_unavailable,
    generate_sparse_seq_len,
    get_test_dtypes,
    get_test_enable_tma,
    gpu_unavailable,
    mark_ci_scope,
)
from tzrec.utils.test_util import hypothesis_settings as settings


def test_attn(
    batch_size: int,
    heads: int,
    max_uih_len: int,
    max_targets: int,
    attn_dim: int,
    hidden_dim: int,
    causal: bool,
    has_multiple_targets: bool,
    has_max_attn_len: bool,
    dtype: torch.dtype,
    test_backward: bool,
    ref_kernel: Kernel,
    real_kernel: Kernel,
    skip_comparisons: bool = False,
    sparsity: float = -1.0,
    contextual_seq_len: int = 0,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    enable_tma: bool = False,
    scaling_seqlen: int = -1,
) -> None:
    # has_max_attn_len=True and enable_tma=True will result in TritonGPUCoalesce error
    # include/llvm/llvm/ADT/SmallVector.h:296: const_reference llvm::SmallVectorTemplateCommon<long>::operator[](size_type) const [T = long]: Assertion `idx < size()' failed.    # NOQA
    assume(not has_max_attn_len or not enable_tma)

    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    from tzrec.ops.hstu_attention import hstu_mha

    alpha = 1.0 / (attn_dim**0.5)
    if sparsity > 0.0:
        lengths = generate_sparse_seq_len(
            size=batch_size,
            max_seq_len=max_uih_len,
            sparsity=sparsity,
            device=torch.device("cuda"),
        )
    else:
        lengths = torch.randint(
            max_uih_len + 1, size=(batch_size,), device=torch.device("cuda")
        )
    num_targets = torch.randint(
        1, max_targets + 1, size=(batch_size,), device=torch.device("cuda")
    )
    lengths = lengths + num_targets + contextual_seq_len
    max_seq_len = max_uih_len + max_targets + contextual_seq_len
    if has_max_attn_len:
        max_attn_len = random.randint(1, max_uih_len // 5)
    else:
        max_attn_len = 0
    seq_offsets = torch.zeros(
        (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
    )
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)

    L = int(seq_offsets[-1].item())
    q = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device=torch.device("cuda"))
        .uniform_(-0.1, 0.1)
        .requires_grad_()
    )
    k = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device=torch.device("cuda"))
        .uniform_(-0.1, 0.1)
        .requires_grad_()
    )
    v = (
        torch.empty((L, heads, hidden_dim), dtype=dtype, device=torch.device("cuda"))
        .uniform_(-0.1, 0.1)
        .requires_grad_()
    )

    # ref implementation
    ref_out = hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        causal=causal,
        num_targets=num_targets if has_multiple_targets else None,
        dropout_pr=0.0,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=ref_kernel,
        scaling_seqlen=scaling_seqlen,
    )
    dout = torch.randn_like(ref_out)
    ref_out.backward(dout)

    if skip_comparisons:
        return

    # pyre-ignore
    ref_dv, v.grad = v.grad.clone(), None
    ref_dk, k.grad = k.grad.clone(), None
    ref_dq, q.grad = q.grad.clone(), None

    # triton implementation
    q = q.detach().clone().requires_grad_()
    k = k.detach().clone().requires_grad_()
    v = v.detach().clone().requires_grad_()
    dout = dout.detach().clone()
    real_out = hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        causal=causal,
        num_targets=num_targets if has_multiple_targets else None,
        dropout_pr=0.0,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=real_kernel,
        enable_tma=enable_tma,
        scaling_seqlen=scaling_seqlen,
    )

    torch.testing.assert_close(
        ref_out,
        real_out,
        atol=atol,
        rtol=rtol,
    )
    if test_backward:
        real_out.backward(dout)
        real_dq, real_dk, real_dv = q.grad.clone(), k.grad.clone(), v.grad.clone()
        torch.testing.assert_close(ref_dv, real_dv, atol=atol, rtol=rtol)
        torch.testing.assert_close(ref_dk, real_dk, atol=atol, rtol=rtol)
        torch.testing.assert_close(ref_dq, real_dq, atol=atol, rtol=rtol)


def test_delta_attn(
    batch_size: int,
    heads: int,
    max_uih_len: int,
    max_targets: int,
    delta_size: int,
    attn_dim: int,
    hidden_dim: int,
    has_multiple_targets: bool,
    has_max_attn_len: bool,
    dtype: torch.dtype,
    ref_kernel: Kernel,
    real_kernel: Kernel,
    contextual_seq_len: int = 0,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    enable_tma: bool = False,
) -> None:
    # has_max_attn_len=True and enable_tma=True will result in TritonGPUCoalesce error
    # include/llvm/llvm/ADT/SmallVector.h:296: const_reference llvm::SmallVectorTemplateCommon<long>::operator[](size_type) const [T = long]: Assertion `idx < size()' failed.  # NOQA
    assume(not has_max_attn_len or not enable_tma)

    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    from tzrec.ops.hstu_attention import delta_hstu_mha

    alpha = 1.0 / (attn_dim**0.5)
    lengths = torch.randint(
        max_uih_len + 1, size=(batch_size,), device=torch.device("cuda")
    )
    num_targets = torch.randint(
        1, delta_size + 1, size=(batch_size,), device=torch.device("cuda")
    )
    lengths = lengths + delta_size + contextual_seq_len
    max_seq_len = max_uih_len + delta_size + contextual_seq_len
    if has_max_attn_len:
        max_attn_len = random.randint(1, max_uih_len // 5)
    else:
        max_attn_len = 0
    seq_offsets = torch.zeros(
        (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
    )
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)

    L = int(seq_offsets[-1].item())
    delta_q = torch.empty(
        (batch_size * delta_size, heads, attn_dim),
        dtype=dtype,
        device=torch.device("cuda"),
    ).uniform_(-0.1, 0.1)
    k = torch.empty(
        (L, heads, attn_dim), dtype=dtype, device=torch.device("cuda")
    ).uniform_(-0.1, 0.1)
    v = torch.empty(
        (L, heads, hidden_dim), dtype=dtype, device=torch.device("cuda")
    ).uniform_(-0.1, 0.1)

    # ref implementation
    ref_out = delta_hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        delta_q=delta_q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        num_targets=num_targets if has_multiple_targets else None,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=ref_kernel,
    )

    # real implementation
    real_out = delta_hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        delta_q=delta_q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        num_targets=num_targets if has_multiple_targets else None,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=real_kernel,
        enable_tma=enable_tma,
    )
    torch.testing.assert_close(
        ref_out,
        real_out,
        atol=atol,
        rtol=rtol,
    )


@mark_ci_scope("h20", "gpu")
class HSTUAttentionTest(unittest.TestCase):
    def teardown_example(self, example):
        cleanup_cuda_memory()

    @unittest.skipIf(*gpu_unavailable)
    def test_bwd_accumulation_fallback(self) -> None:
        from triton.runtime.errors import OutOfResources

        from tzrec.ops._triton import triton_hstu_attention as attn

        x = torch.ones(8, 2, 32, dtype=torch.bfloat16, device="cuda")
        offsets = torch.tensor([0, 1, 3, 4, 8], device=x.device)
        packed = torch.zeros(8, 4, 2, 32, dtype=x.dtype, device=x.device)
        du, dv, dq, dk = packed.unbind(1)
        attempts = []

        def launch(**kwargs):
            buf = kwargs["DQ"]
            attempts.append((kwargs["MIN_BLOCK_N"], buf.dtype))
            self.assertEqual(kwargs["stride_dqm"], buf.stride(0))
            self.assertEqual(kwargs["stride_dqh"], buf.stride(1))
            if buf.dtype == torch.bfloat16:
                raise OutOfResources(2, 1, "shared memory")
            self.assertEqual(kwargs["seq_offsets"][0].item(), 0)
            self.assertEqual(kwargs["seq_offsets"][-1].item(), len(buf))
            self.assertEqual(buf.shape, kwargs["Q"].shape)
            buf.fill_(len(attempts))

        def backward(n: int) -> None:
            attn.triton_hstu_attention_bwd(
                x, x, x, x, dq, dk, dv, offsets, None, n, 1.0, 0, True, 0, None, False
            )

        with patch.object(attn, "_hstu_attn_bwd") as kernel:
            kernel.__getitem__.return_value.side_effect = launch
            backward(2001)
            self.assertEqual(attempts, [(64, torch.bfloat16), (16, torch.float32)])
            self.assertTrue(torch.all(dq == 2))
            self.assertTrue(torch.all(du == 0))
            attempts.clear()
            # This upper bound allows two complete sequences per scratch buffer.
            backward(1 << 17)
            self.assertEqual(attempts, [(16, torch.float32)] * 2)
            self.assertTrue(torch.all(dq[:3] == 1))
            self.assertTrue(torch.all(dq[3:] == 2))
            with self.assertRaises(OutOfResources):
                backward(512)

    @unittest.skipIf(*gpu_unavailable)
    def test_packed_uvqk_strides(self) -> None:
        from tzrec.ops._triton.triton_hstu_attention import (
            triton_cached_hstu_mha,
            triton_hstu_attention_bwd,
            triton_hstu_mha,
        )

        generator = torch.Generator().manual_seed(42)
        lengths = [127, 75]
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0)
        heads, dim_q, dim_v = 2, 32, 64
        widths = [heads * dim_v] * 2 + [heads * dim_q] * 2
        uvqk = torch.randn(sum(lengths), sum(widths), generator=generator).bfloat16()
        dout = torch.randn(sum(lengths), heads * 2, dim_v, generator=generator)
        dout = dout.bfloat16().cuda()[:, :heads]
        _, v, q, k = [x.view(len(x), heads, -1) for x in uvqk.cuda().split(widths, 1)]
        du, dv, dq, dk = [
            x.view(len(x), heads, -1)
            for x in torch.full_like(uvqk, 23, device="cuda").split(widths, 1)
        ]
        alpha = dim_q**-0.5
        ref = [x.cpu().float().requires_grad_() for x in (q, k, v)]
        outputs = []
        for x, y, z in zip(*(t.split(lengths) for t in ref)):
            scores = torch.einsum("ihd,jhd->hij", x, y) * alpha
            weights = torch.nn.functional.silu(scores).tril() / max(lengths)
            outputs.append(torch.einsum("hij,jhd->ihd", weights, z))
        expected = torch.cat(outputs)
        grads = torch.autograd.grad(expected, ref, dout.cpu().float())
        enable_tma = True in get_test_enable_tma()
        out = triton_hstu_mha(
            max(lengths), alpha, q, k, v, offsets, True, enable_tma=enable_tma
        )
        triton_hstu_attention_bwd(
            dout,
            q,
            k,
            v,
            dq,
            dk,
            dv,
            offsets,
            num_targets=None,
            N=max(lengths),
            alpha=alpha,
            max_attn_len=0,
            causal=True,
            contextual_seq_len=0,
            sort_by_length_indices=None,
            enable_tma=enable_tma,
        )
        self.assertTrue(torch.all(du == 23))
        for actual, target in zip((out, dq, dk, dv), (expected, *grads)):
            torch.testing.assert_close(
                actual.cpu().float(), target, atol=0.004, rtol=0.02
            )
        last = offsets[1:] - 1
        delta_q = uvqk.cuda()[last].split(widths, 1)[2].view(-1, heads, dim_q)
        cached = triton_cached_hstu_mha(
            max(lengths), alpha, delta_q, k, v, offsets, enable_tma=enable_tma
        )
        torch.testing.assert_close(cached, out[last], atol=0.004, rtol=0.02)

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([20, 100, 128, 256]),
        max_targets=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([16, 32, 64, 128]),
        hidden_dim=st.sampled_from([16, 32, 64, 128]),
        causal=st.sampled_from([True]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(get_test_dtypes([torch.bfloat16, torch.float32])),
        has_max_attn_len=st.sampled_from([True, False]),
        contextual_seq_len=st.sampled_from([0, 10]),
        enable_tma=st.sampled_from(get_test_enable_tma()),
        scaling_seqlen=st.sampled_from([-1, 512, 2048]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=20,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_attn_triton(self, *args, **kwargs) -> None:
        test_attn(
            *args,
            **kwargs,
            test_backward=True,
            ref_kernel=Kernel.PYTORCH,
            real_kernel=Kernel.TRITON,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.just(32),
        heads=st.just(4),
        max_uih_len=st.sampled_from([32768]),
        max_targets=st.sampled_from([32]),
        attn_dim=st.just(128),
        hidden_dim=st.just(128),
        causal=st.sampled_from([True]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(get_test_dtypes([torch.bfloat16, torch.float16])),
        has_max_attn_len=st.sampled_from([True, False]),
        enable_tma=st.sampled_from(get_test_enable_tma()),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=5,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_attn_triton_long_seqs(self, *args, **kwargs) -> None:
        test_attn(
            *args,
            **kwargs,
            test_backward=True,
            ref_kernel=Kernel.TRITON,
            real_kernel=Kernel.TRITON,
            skip_comparisons=True,
            sparsity=1.0,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([100, 128, 256]),
        max_targets=st.sampled_from([20, 512]),
        delta_size=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([16, 32, 64, 128]),
        hidden_dim=st.sampled_from([16, 32, 64, 128]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(get_test_dtypes([torch.bfloat16, torch.float32])),
        has_max_attn_len=st.sampled_from([False, True]),
        contextual_seq_len=st.sampled_from([0, 10]),
        enable_tma=st.sampled_from(get_test_enable_tma()),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=20,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_delta_attn_triton(self, *args, **kwargs) -> None:
        test_delta_attn(
            *args,
            **kwargs,
            ref_kernel=Kernel.PYTORCH,
            real_kernel=Kernel.TRITON,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([20, 100, 128]),
        max_targets=st.sampled_from([20, 512]),
        delta_size=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([16, 32, 64]),
        hidden_dim=st.sampled_from([16, 32, 64]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(get_test_dtypes([torch.bfloat16, torch.float32])),
        has_max_attn_len=st.sampled_from([False, True]),
        contextual_seq_len=st.sampled_from([0, 10]),
        enable_tma=st.sampled_from(get_test_enable_tma()),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=20,
        deadline=None,
    )
    def test_cache(
        self,
        batch_size: int,
        heads: int,
        max_uih_len: int,
        max_targets: int,
        delta_size: int,
        attn_dim: int,
        hidden_dim: int,
        has_multiple_targets: bool,
        dtype: torch.dtype,
        has_max_attn_len: bool,
        contextual_seq_len: int,
        enable_tma: bool,
    ) -> None:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        from tzrec.ops.hstu_attention import delta_hstu_mha, hstu_mha
        from tzrec.ops.jagged_tensors import split_2D_jagged

        alpha = 1.0 / (attn_dim**0.5)
        lengths = torch.randint(
            max_uih_len + 1, size=(batch_size,), device=torch.device("cuda")
        )
        num_targets = torch.randint(
            1, delta_size + 1, size=(batch_size,), device=torch.device("cuda")
        )
        lengths = lengths + delta_size + contextual_seq_len
        max_seq_len = max_uih_len + delta_size + contextual_seq_len
        if has_max_attn_len:
            max_attn_len = random.randint(1, max_uih_len // 5)
        else:
            max_attn_len = 0
        seq_offsets = torch.zeros(
            (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
        )
        seq_offsets[1:] = torch.cumsum(lengths, dim=0)

        L = int(seq_offsets[-1].item())
        q = torch.empty(
            (L, heads, attn_dim),
            dtype=dtype,
            device=torch.device("cuda"),
        ).uniform_(-0.1, 0.1)
        _, delta_q = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=q.view(-1, heads * attn_dim),
            max_len_left=None,
            max_len_right=delta_size,
            offsets_left=torch.ops.fbgemm.asynchronous_complete_cumsum(
                lengths - delta_size
            ),
            offsets_right=None,
            kernel=Kernel.TRITON,
        )
        delta_q = delta_q.view(-1, heads, attn_dim)
        k = torch.empty(
            (L, heads, attn_dim), dtype=dtype, device=torch.device("cuda")
        ).uniform_(-0.1, 0.1)
        v = torch.empty(
            (L, heads, hidden_dim), dtype=dtype, device=torch.device("cuda")
        ).uniform_(-0.1, 0.1)
        prime_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            lengths - delta_size
        )

        # ref implementation
        ref_out = hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            causal=True,
            num_targets=num_targets if has_multiple_targets else None,
            dropout_pr=0.0,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            kernel=Kernel.TRITON,
            enable_tma=enable_tma,
        )
        _, delta_out = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=ref_out.view(-1, heads * hidden_dim),
            max_len_left=None,
            max_len_right=delta_size,
            offsets_left=prime_offsets,
            offsets_right=None,
            kernel=Kernel.TRITON,
        )
        delta_out = delta_out.view(-1, heads, hidden_dim)

        # real implementation
        real_delta_out = delta_hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            delta_q=delta_q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets if has_multiple_targets else None,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            enable_tma=enable_tma,
        )
        torch.testing.assert_close(
            delta_out,
            real_delta_out,
        )

    @unittest.skipIf(*cutlass_hstu_unavailable)
    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([20, 100, 128, 256]),
        max_targets=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([32, 64, 128]),
        causal=st.sampled_from([True]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(get_test_dtypes([torch.bfloat16])),
        has_max_attn_len=st.sampled_from([True, False]),
        contextual_seq_len=st.sampled_from([0, 10]),
        scaling_seqlen=st.sampled_from([-1, 512, 2048]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=20,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_attn_cutlass(self, *args, **kwargs) -> None:
        hidden_dim = kwargs.pop("attn_dim")
        # CUTLASS silently falls back to Triton when max_attn_len>0 combines
        # with target/contextual masking (hstu_attention.py
        # _warn_cutlass_fallback_local_target), so this also exercises the
        # Triton path on those fallback shapes.
        test_attn(
            *args,
            **kwargs,
            attn_dim=hidden_dim,
            hidden_dim=hidden_dim,
            test_backward=True,
            ref_kernel=Kernel.PYTORCH,
            real_kernel=Kernel.CUTLASS,
        )

    # NOTE: no ``test_delta_attn_cutlass`` — ``delta_hstu_mha`` has no
    # CUTLASS implementation and falls back to Triton internally. The
    # delta/cached path is already covered by ``test_delta_attn_triton``.

    @unittest.skipIf(*cutlass_hstu_unavailable)
    @unittest.skipIf(*gpu_unavailable)
    @given(
        batch_size=st.sampled_from([1, 4]),
        heads=st.sampled_from([1, 4]),
        max_uih_len=st.sampled_from([64, 128]),
        max_targets=st.sampled_from([1, 4]),
        attn_dim=st.sampled_from([32, 64]),
        # Include sla_k1==0 (pure global-prefix) and sla_k2==0 (pure
        # local-window) asymmetric cases in addition to the original
        # both-nonzero combinations.
        sla_k1=st.sampled_from([0, 16, 32]),
        sla_k2=st.sampled_from([0, 4, 8]),
        has_multiple_targets=st.sampled_from([True, False]),
        contextual_seq_len=st.sampled_from([0, 4]),
        # Sample both bf16 and fp16 -- fp8 is deferred to ultra-hstu-fp8.
        dtype=st.sampled_from(get_test_dtypes([torch.bfloat16, torch.float16])),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=60,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_sla_attn_cutlass(
        self,
        sla_k1: int,
        sla_k2: int,
        *args,
        **kwargs,
    ) -> None:
        """SLA parity: CUTLASS NFUNC path vs PyTorch reference."""
        # Skip the degenerate (0, 0) point -- that's the no-SLA path.
        if sla_k1 == 0 and sla_k2 == 0:
            return
        hidden_dim = kwargs.pop("attn_dim")
        # Same WGMMA-bwd workaround as test_attn_cutlass; harmless on the
        # pure-CUTLASS NFUNC path (no Triton kernel runs).
        test_sla_attn(
            *args,
            **kwargs,
            attn_dim=hidden_dim,
            sla_k1=sla_k1,
            sla_k2=sla_k2,
            test_backward=True,
            real_kernel=Kernel.CUTLASS,
        )

    def test_sla_matches_fixed_causal_when_k1_spans_full_window(self) -> None:
        """CPU coverage of ``pytorch_hstu_mha(attn_func=...)``.

        An SLA func with ``sla_k1 >= N, sla_k2 = 0`` and no targets /
        contextual prefix must reproduce plain causal attention. Runs
        without CUDA so every CI lane exercises the NFUNC decode.
        """
        from tzrec.ops._pytorch.pt_hstu_attention import pytorch_hstu_mha
        from tzrec.ops.hstu_attention_utils import build_sla_func_tensor

        torch.manual_seed(0)
        H, D = 2, 16
        lengths = torch.tensor([5, 7], dtype=torch.int64)
        seq_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
        L = int(seq_offsets[-1].item())
        q = torch.randn(L, H, D)
        k = torch.randn(L, H, D)
        v = torch.randn(L, H, D)
        N = int(lengths.max().item())
        alpha = 1.0 / (D**0.5)

        out_fixed = pytorch_hstu_mha(
            max_seq_len=N,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            causal=True,
        )
        attn_func = build_sla_func_tensor(
            nheads=H,
            sla_k1=N,
            sla_k2=0,
            seq_offsets=seq_offsets,
            total_q=L,
        )
        out_sla = pytorch_hstu_mha(
            max_seq_len=N,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            attn_func=attn_func,
        )
        torch.testing.assert_close(out_sla, out_fixed)

    def test_decode_covers_all_nfunc_intervals(self) -> None:
        """CPU coverage of every interval the compiled NFUNC exposes.

        ``build_sla_func_tensor`` only ever fills the first two intervals,
        so the rows past them are never exercised semantically -- a
        row-index bug in the decode loop stays invisible because the
        intervals it misreads are empty either way. Here the causal row
        ``[0, q + 1)`` is partitioned into ``(NFUNC + 1) // 2`` adjacent
        non-empty chunks, so their union is again plain causal attention
        but every row of the func tensor carries a live boundary.
        """
        from tzrec.ops._pytorch.pt_hstu_attention import pytorch_hstu_mha
        from tzrec.ops.hstu_attention_utils import HSTU_ARBITRARY_NFUNC

        torch.manual_seed(0)
        H, D = 2, 16
        # Long enough that the last cut point lands strictly inside the row.
        lengths = torch.tensor([7, 9], dtype=torch.int64)
        seq_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)
        L = int(seq_offsets[-1].item())
        q = torch.randn(L, H, D)
        k = torch.randn(L, H, D)
        v = torch.randn(L, H, D)
        N = int(lengths.max().item())
        alpha = 1.0 / (D**0.5)

        pos_local = torch.cat(
            [torch.arange(int(n), dtype=torch.int32) for n in lengths]
        )
        # Rows interleave [max0, min0, max1, min1, ...]; adjacent chunks share
        # a boundary, so each cut point is written twice.
        n_intervals = (HSTU_ARBITRARY_NFUNC + 1) // 2
        rows = []
        for i in range(n_intervals - 1):
            cut = torch.clamp(pos_local + 1, max=2 + 3 * i)
            rows += [cut, cut]
        rows.append(pos_local + 1)
        attn_func = (
            torch.stack(rows, dim=0)
            .unsqueeze(0)
            .expand(H, HSTU_ARBITRARY_NFUNC, L)
            .contiguous()
        )

        out_fixed = pytorch_hstu_mha(
            max_seq_len=N,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            causal=True,
        )
        out_partitioned = pytorch_hstu_mha(
            max_seq_len=N,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            attn_func=attn_func,
        )
        torch.testing.assert_close(out_partitioned, out_fixed)


def test_sla_attn(
    batch_size: int,
    heads: int,
    max_uih_len: int,
    max_targets: int,
    attn_dim: int,
    sla_k1: int,
    sla_k2: int,
    has_multiple_targets: bool,
    contextual_seq_len: int,
    dtype: torch.dtype,
    test_backward: bool,
    real_kernel: Kernel,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
) -> None:
    """Test SLA with contextual prefix and target isolation."""
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    from tzrec.ops._pytorch.pt_hstu_attention import pytorch_hstu_mha
    from tzrec.ops.hstu_attention import hstu_mha
    from tzrec.ops.hstu_attention_utils import build_sla_func_tensor

    alpha = 1.0 / (attn_dim**0.5)
    lengths = torch.randint(
        max_uih_len // 2, max_uih_len + 1, size=(batch_size,), device="cuda"
    )
    num_targets = torch.randint(1, max_targets + 1, size=(batch_size,), device="cuda")
    lengths = lengths + num_targets + contextual_seq_len
    max_seq_len = max_uih_len + max_targets + contextual_seq_len
    seq_offsets = torch.zeros((batch_size + 1,), dtype=torch.int64, device="cuda")
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)

    L = int(seq_offsets[-1].item())
    q = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device="cuda")
        .uniform_(-0.1, 0.1)
        .requires_grad_(test_backward)
    )
    k = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device="cuda")
        .uniform_(-0.1, 0.1)
        .requires_grad_(test_backward)
    )
    v = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device="cuda")
        .uniform_(-0.1, 0.1)
        .requires_grad_(test_backward)
    )

    tgt = num_targets if has_multiple_targets else None

    # Build the NFUNC mask once; reference and real share it.
    attn_func = build_sla_func_tensor(
        nheads=heads,
        sla_k1=sla_k1,
        sla_k2=sla_k2,
        seq_offsets=seq_offsets,
        total_q=L,
        num_targets=tgt,
        contextual_seq_len=contextual_seq_len,
    )

    # Reference: PyTorch backend consuming the same attn_func.
    ref_out = pytorch_hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        attn_func=attn_func,
    )

    if test_backward:
        dout = torch.randn_like(ref_out)
        ref_out.backward(dout)
        ref_dv, v.grad = v.grad.clone(), None
        ref_dk, k.grad = k.grad.clone(), None
        ref_dq, q.grad = q.grad.clone(), None

    # Real: kernel under test, same attn_func.
    q2 = q.detach().clone().requires_grad_(test_backward)
    k2 = k.detach().clone().requires_grad_(test_backward)
    v2 = v.detach().clone().requires_grad_(test_backward)
    real_out = hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q2,
        k=k2,
        v=v2,
        seq_offsets=seq_offsets,
        causal=True,
        num_targets=tgt,
        contextual_seq_len=contextual_seq_len,
        kernel=real_kernel,
        attn_func=attn_func,
    )

    torch.testing.assert_close(
        ref_out,
        real_out,
        atol=atol or 2e-2,
        rtol=rtol or 1e-2,
    )

    if test_backward:
        # pyrefly: ignore[unbound-name]
        real_out.backward(dout.detach().clone())
        # pyrefly: ignore[unbound-name]
        torch.testing.assert_close(ref_dq, q2.grad, atol=atol or 5e-2, rtol=0.1)
        # pyrefly: ignore[unbound-name]
        torch.testing.assert_close(ref_dk, k2.grad, atol=atol or 5e-2, rtol=0.1)
        # pyrefly: ignore[unbound-name]
        torch.testing.assert_close(ref_dv, v2.grad, atol=atol or 5e-2, rtol=0.1)

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
