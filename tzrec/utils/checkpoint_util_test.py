# Copyright (c) 2024, Alibaba Group;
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
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import unittest
import weakref
from pathlib import Path
from typing import Any
from unittest import mock

import torch
import torch.distributed as dist
import torchrec
from parameterized import param, parameterized
from torch import nn
from torch.distributed.checkpoint import (
    FileSystemReader,
    TensorStorageMetadata,
    load,
    save,
)
from torchrec import EmbeddingBagCollection
from torchrec.distributed.model_parallel import (
    DistributedModelParallel,
    get_default_sharders,
)
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.optim import optimizers
from torchrec.optim.apply_optimizer_in_backward import apply_optimizer_in_backward
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from tzrec.constant import TRAIN_EVAL_RESULT_FILENAME
from tzrec.optim.ema import DenseEMA
from tzrec.optim.lr_scheduler import (
    ConstantLR,
    ExponentialDecayLR,
    LinearDecayLR,
)
from tzrec.protos.export_pb2 import ExportConfig
from tzrec.utils import checkpoint_util, filesystem_util, misc_util
from tzrec.utils.test_util import make_test_dir, mark_ci_scope, parameterized_name_func


def _create_test_model(large_table_cnt=2, small_table_cnt=2):
    large_tables = [
        torchrec.EmbeddingBagConfig(
            name="large_table_" + str(i),
            embedding_dim=64,
            num_embeddings=4096,
            feature_names=["large_table_feature_" + str(i)],
        )
        for i in range(large_table_cnt)
    ]
    small_tables = [
        torchrec.EmbeddingBagConfig(
            name="small_table_" + str(i),
            embedding_dim=64,
            num_embeddings=1024,
            feature_names=["small_table_feature_" + str(i)],
        )
        for i in range(small_table_cnt)
    ]

    class DebugModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.ebc = EmbeddingBagCollection(
                tables=large_tables + small_tables, device="meta"
            )
            self.linear = nn.Linear(64 * (small_table_cnt + large_table_cnt), 1)

        def forward(self, kjt: KeyedJaggedTensor):
            emb = self.ebc(kjt)
            return torch.mean(self.linear(emb.values()))

    device: torch.device = torch.device("cpu")
    world_size = dist.get_world_size()

    model = DebugModel()
    apply_optimizer_in_backward(
        optimizers.Adagrad, model.ebc.parameters(), {"lr": 0.001}
    )

    topology = Topology(world_size=world_size, compute_device=device.type)
    planner = EmbeddingShardingPlanner(
        topology=topology,
    )
    plan = planner.collective_plan(
        model, get_default_sharders(), dist.GroupMember.WORLD
    )

    model = DistributedModelParallel(
        model,
        plan=plan,
        device=device,
    )
    dense_optimizer = KeyedOptimizerWrapper(
        dict(in_backward_optimizer_filter(model.named_parameters())),
        lambda params: torch.optim.Adam(params, lr=0.001),
    )
    optimizer = CombinedOptimizer([model.fused_optimizer, dense_optimizer])

    batch_size = 64
    kjt = KeyedJaggedTensor(
        keys=["large_table_feature_" + str(i) for i in range(large_table_cnt)]
        + ["small_table_feature_" + str(i) for i in range(small_table_cnt)],
        values=torch.cat(
            [
                torch.randint(0, 4095, (batch_size * large_table_cnt,), device=device),
                torch.randint(0, 1023, (batch_size * small_table_cnt,), device=device),
            ]
        ),
        lengths=torch.ones(
            batch_size * (small_table_cnt + large_table_cnt),
            dtype=torch.int32,
            device=device,
        ),
    ).to(device=device)
    losses = model.forward(kjt)
    torch.sum(losses, dim=0).backward()
    optimizer.step()
    return model, optimizer


def _create_nested_embedding_model(module_path, value):
    model = nn.Module()
    parent = model
    for module_name in module_path[:-1]:
        child = nn.Module()
        parent.add_module(module_name, child)
        parent = child
    embedding = nn.Embedding(num_embeddings=2, embedding_dim=4)
    nn.init.constant_(embedding.weight, value)
    parent.add_module(module_path[-1], embedding)
    return model


def _lr_scheduler(*lrs: float, by_epoch: bool = False) -> ExponentialDecayLR:
    """A scheduler over one single-parameter group per learning rate."""
    optimizer = torch.optim.SGD(
        [{"params": [nn.Parameter(torch.ones(1))], "lr": lr} for lr in lrs]
    )
    return ExponentialDecayLR(optimizer, 1, 0.5, by_epoch=by_epoch)


def _save_restore_worker(test_dir, rank, world_size, port):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")
    model, optimizer = _create_test_model()
    # distinct rates per rank: the file rank 0 writes carries only the shared
    # position, so each rank must land back on its own shard's base LRs
    for i, group in enumerate(optimizer.param_groups):
        group["lr"] = 0.01 * (rank + 1) * (i + 1)
    scheduler = LinearDecayLR(optimizer, num_training_steps=10)
    scheduler.set_step(4)
    expected = scheduler.get_last_lr()
    checkpoint_util.save_model(test_dir, model, optimizer)
    checkpoint_util.save_lr_schedulers(test_dir, [scheduler])
    dist.barrier()
    checkpoint_util.restore_model(test_dir, model, optimizer)
    scheduler.set_step(0)
    checkpoint_util.restore_lr_schedulers(test_dir, [scheduler])
    torch.testing.assert_close(scheduler.get_last_lr(), expected)
    torch.testing.assert_close(
        [group["lr"] for group in optimizer.param_groups], expected
    )
    optimizer.step()
    scheduler.step()
    torch.testing.assert_close(scheduler.get_last_lr(), [lr * 5 / 6 for lr in expected])


def _report_ts_worker(
    test_dir, rank, world_size, port, data_timestamp, ts_interval_s, ts_quorum
):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")

    gathers = []
    orig_all_gather_object = dist.all_gather_object

    def _counting_all_gather_object(obj_list, obj, group=None):
        gathers.append(1)
        return orig_all_gather_object(obj_list, obj, group=group)

    checkpoint_util.dist.all_gather_object = _counting_all_gather_object

    mgr = checkpoint_util.CheckpointManager(test_dir)
    mgr.set_save_policy(
        save_steps=10,
        save_epochs=0,
        ts_interval_s=ts_interval_s,
        ts_targets=[],
        ts_quorum=ts_quorum,
    )
    # save is mocked, so the only gathers are the event-time reconciles
    mgr.save = mock.MagicMock(return_value="ckpt")
    mgr.maybe_save(10, model=None, data_timestamp=data_timestamp)
    with open(os.path.join(test_dir, f"report_ts.{rank}"), "w") as f:
        f.write(f"{mgr.save.call_args.args[5]!r} {len(gathers)}")


def _partial_restore_worker(test_dir, rank, world_size, port):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")
    model, optimizer = _create_test_model()
    checkpoint_util.save_model(test_dir, model, optimizer)
    model, optimizer = _create_test_model(3, 3)
    checkpoint_util.restore_model(test_dir, model, optimizer)


def _remap_restore_worker(test_dir, rank, world_size, port, remap_file_path):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")
    model1, optimizer = _create_test_model()
    checkpoint_util.save_model(test_dir, model1, optimizer)
    model2, optimizer = _create_test_model(3, 3)
    checkpoint_util.restore_model(test_dir, model2, optimizer, remap_file_path)
    shard_w_0_m1 = model1.state_dict()["ebc.embedding_bags.large_table_0.weight"]
    shard_w_0_m2 = model2.state_dict()["ebc.embedding_bags.large_table_0.weight"]
    shard_w_2_m2 = model2.state_dict()["ebc.embedding_bags.large_table_2.weight"]
    if rank == 0:
        w_0_m1 = torch.empty(shard_w_0_m1.size())
        w_0_m2 = torch.empty(shard_w_0_m2.size())
        w_2_m2 = torch.empty(shard_w_2_m2.size())
        shard_w_0_m1.gather(0, w_0_m1)
        shard_w_0_m2.gather(0, w_0_m2)
        shard_w_2_m2.gather(0, w_2_m2)
        torch.testing.assert_close(w_0_m1, w_0_m2)
        torch.testing.assert_close(w_0_m1, w_2_m2)
    else:
        shard_w_0_m1.gather(0)
        shard_w_0_m2.gather(0)
        shard_w_2_m2.gather(0)


def _chunked_dist_save_restore_worker(test_dir, rank, world_size, port):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
    from torch.distributed.tensor.placement_types import _StridedShard

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo")
    try:
        # 1. TorchRec DMP ShardedTensor model + optimizer with small chunk size.
        dmp_dir = os.path.join(test_dir, "dmp_ckpt")
        model, optimizer = _create_test_model(large_table_cnt=1, small_table_cnt=1)
        expected_w = model.state_dict()["ebc.embedding_bags.large_table_0.weight"]
        gathered_expected = torch.empty(expected_w.size()) if rank == 0 else None
        expected_w.gather(0, gathered_expected)

        # Give every rank's local embedding optimizer shard distinct values so
        # chunk offset bugs surface regardless of table-wise vs row-wise plan.
        opt_state = optimizer.state_dict()["state"]
        for param_state in opt_state.values():
            for state_key, val in param_state.items():
                if state_key.endswith(".momentum1"):
                    for shard in val.local_shards():
                        start_row = shard.metadata.shard_offsets[0]
                        rows, cols = shard.tensor.shape
                        vals = torch.arange(
                            start_row * cols,
                            (start_row + rows) * cols,
                            dtype=shard.tensor.dtype,
                        ).view(rows, cols)
                        shard.tensor.copy_(vals)

        with mock.patch.object(
            checkpoint_util, "_DEFAULT_DCP_MAX_CHUNK_BYTES", 32 * 1024
        ):
            checkpoint_util.save_model(dmp_dir, model, optimizer)
        dist.barrier()

        if rank == 0:
            meta = FileSystemReader(os.path.join(dmp_dir, "model")).read_metadata()
            table_md = meta.state_dict_metadata[
                "ebc.embedding_bags.large_table_0.weight"
            ]
            assert isinstance(table_md, TensorStorageMetadata)
            assert len(table_md.chunks) > world_size, len(table_md.chunks)

            opt_meta = FileSystemReader(
                os.path.join(dmp_dir, "optimizer")
            ).read_metadata()
            opt_m1_key = (
                "state.ebc.embedding_bags.large_table_0.weight.large_table_0.momentum1"
            )
            opt_m1_md = opt_meta.state_dict_metadata[opt_m1_key]
            assert isinstance(opt_m1_md, TensorStorageMetadata)
            assert len(opt_m1_md.chunks) > world_size, len(opt_m1_md.chunks)

            # Resharding check: load 2-rank chunked checkpoints into unsharded tensors.
            full_target = {
                "ebc.embedding_bags.large_table_0.weight": torch.zeros_like(
                    gathered_expected
                )
            }
            load(
                full_target, checkpoint_id=os.path.join(dmp_dir, "model"), no_dist=True
            )
            torch.testing.assert_close(
                full_target["ebc.embedding_bags.large_table_0.weight"],
                gathered_expected,
            )
            full_opt_m1 = {opt_m1_key: torch.zeros(opt_m1_md.size, dtype=torch.float32)}
            load(
                full_opt_m1,
                checkpoint_id=os.path.join(dmp_dir, "optimizer"),
                no_dist=True,
            )
            expected_full_m1 = torch.arange(
                opt_m1_md.size.numel(), dtype=torch.float32
            ).view(opt_m1_md.size)
            torch.testing.assert_close(full_opt_m1[opt_m1_key], expected_full_m1)

        dist.barrier()
        model2, optimizer2 = _create_test_model(large_table_cnt=1, small_table_cnt=1)
        checkpoint_util.restore_model(dmp_dir, model2, optimizer2)
        restored_w = model2.state_dict()["ebc.embedding_bags.large_table_0.weight"]
        gathered_restored = torch.empty(restored_w.size()) if rank == 0 else None
        restored_w.gather(0, gathered_restored)
        if rank == 0:
            torch.testing.assert_close(gathered_restored, gathered_expected)
        restored_opt_state = optimizer2.state_dict()["state"]
        checked_opt_shards = 0
        for param_state in restored_opt_state.values():
            for state_key, val in param_state.items():
                if state_key.endswith(".momentum1"):
                    for shard in val.local_shards():
                        start_row = shard.metadata.shard_offsets[0]
                        rows, cols = shard.tensor.shape
                        expected_vals = torch.arange(
                            start_row * cols,
                            (start_row + rows) * cols,
                            dtype=shard.tensor.dtype,
                        ).view(rows, cols)
                        torch.testing.assert_close(shard.tensor, expected_vals)
                        checked_opt_shards += 1
        assert checked_opt_shards > 0, (
            f"rank {rank} restored no embedding optimizer shards"
        )

        # 2. DTensor (Shard(0), Shard(1), Replicate) + replicated plain tensor.
        dt_dir = os.path.join(test_dir, "dtensor_ckpt")
        mesh = DeviceMesh("cpu", list(range(world_size)))
        # Strided DTensor placements must be left unsplit by _ChunkedSavePlanner.
        strided_dt = DTensor.from_local(
            torch.randn(32, 32), mesh, [_StridedShard(dim=0, split_factor=2)]
        )
        strided_planner = checkpoint_util._ChunkedSavePlanner(max_chunk_bytes=2048)
        strided_planner.set_up_planner({"dt_strided": strided_dt})
        strided_plan = strided_planner.create_local_plan()
        assert len(strided_plan.items) == 1, len(strided_plan.items)
        g = torch.Generator().manual_seed(1234)
        full_s0 = torch.randn(64, 32, generator=g)
        full_s1 = torch.randn(64, 32, generator=g)
        full_rep = torch.randn(64, 32, generator=g)
        full_plain = torch.randn(64, 32, generator=g)

        dt_sd = {
            "dt_s0": distribute_tensor(full_s0, mesh, [Shard(0)]),
            "dt_s1": distribute_tensor(full_s1, mesh, [Shard(1)]),
            "dt_rep": distribute_tensor(full_rep, mesh, [Replicate()]),
            "plain_rep": full_plain.clone(),
            "tiny": torch.tensor([1.0, 2.0]),
        }
        checkpoint_util._save_dcp(dt_sd, dt_dir, max_chunk_bytes=2048)
        dist.barrier()

        if rank == 0:
            meta = FileSystemReader(dt_dir).read_metadata()
            for key in ("dt_s0", "dt_s1", "dt_rep", "plain_rep"):
                md = meta.state_dict_metadata[key]
                assert isinstance(md, TensorStorageMetadata)
                assert len(md.chunks) == 4, (key, len(md.chunks))
            tiny_md = meta.state_dict_metadata["tiny"]
            assert isinstance(tiny_md, TensorStorageMetadata)
            assert len(tiny_md.chunks) == 1

            unsharded = {
                "dt_s0": torch.zeros_like(full_s0),
                "dt_s1": torch.zeros_like(full_s1),
                "dt_rep": torch.zeros_like(full_rep),
                "plain_rep": torch.zeros_like(full_plain),
                "tiny": torch.zeros(2),
            }
            load(unsharded, checkpoint_id=dt_dir, no_dist=True)
            torch.testing.assert_close(unsharded["dt_s0"], full_s0)
            torch.testing.assert_close(unsharded["dt_s1"], full_s1)
            torch.testing.assert_close(unsharded["dt_rep"], full_rep)
            torch.testing.assert_close(unsharded["plain_rep"], full_plain)
            torch.testing.assert_close(unsharded["tiny"], torch.tensor([1.0, 2.0]))

        dist.barrier()
        restore_dt_sd = {
            "dt_s0": distribute_tensor(torch.zeros_like(full_s0), mesh, [Shard(0)]),
            "dt_s1": distribute_tensor(torch.zeros_like(full_s1), mesh, [Shard(1)]),
            "dt_rep": distribute_tensor(
                torch.zeros_like(full_rep), mesh, [Replicate()]
            ),
            "plain_rep": torch.zeros_like(full_plain),
            "tiny": torch.zeros(2),
        }
        load(restore_dt_sd, checkpoint_id=dt_dir)
        torch.testing.assert_close(
            restore_dt_sd["dt_s0"].to_local(), dt_sd["dt_s0"].to_local()
        )
        torch.testing.assert_close(
            restore_dt_sd["dt_s1"].to_local(), dt_sd["dt_s1"].to_local()
        )
        torch.testing.assert_close(
            restore_dt_sd["dt_rep"].to_local(), dt_sd["dt_rep"].to_local()
        )
        torch.testing.assert_close(restore_dt_sd["plain_rep"], full_plain)
    finally:
        dist.destroy_process_group()


class CheckpointUtilTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = make_test_dir()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_static_cpu_checkpoint_with_dynamicemb_installed(self):
        model = nn.Linear(3, 2)
        with (
            mock.patch.object(checkpoint_util, "has_dynamicemb", True),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            checkpoint_util.save_model(self.test_dir, model)
        self.assertTrue((Path(self.test_dir) / "model" / ".metadata").is_file())
        self.assertFalse((Path(self.test_dir) / "dynamicemb").exists())

    def _prepare_dynamicemb_checkpoint(self):
        if not checkpoint_util.has_dynamicemb:
            self.skipTest("requires dynamicemb")
        root = Path(self.test_dir)
        self.source = root / "dynamicemb" / "model.model.ebc"
        self.dest = "model.model.ec_dict.32"
        self.source.mkdir(parents=True)
        self.files = ["_opt_args.json"] + [
            f"_{field}.rank_0.world_size_1"
            for field in (
                "emb_keys",
                "emb_values",
                "emb_scores",
                "emb_opt_values",
                "counter_keys",
                "counter_frequencies",
            )
        ]
        for name in ["old", "old_extra"]:
            for suffix in self.files:
                (self.source / (name + suffix)).write_bytes(b"data")
        self.meta = root / checkpoint_util.CKPT_META_FILENAME
        self.meta.write_text(json.dumps({"load_model": False}))
        self.mapping = root / "param_map.txt"
        self.src = "model.ebc.embedding_bags.old.weight"
        self.dst = "model.ec_dict.32.embeddings.history.weight"
        self.mapping.write_text(f"{self.dst} {self.src}\n")

    def _restore_dynamicemb(self, load_fn):
        with mock.patch(
            "dynamicemb.dump_load.DynamicEmbLoad", side_effect=load_fn
        ) as loader:
            checkpoint_util.restore_model(
                self.test_dir,
                nn.Module(),
                ckpt_param_map_path=str(self.mapping)
                if self.mapping.exists()
                else None,
            )
        return loader

    @mark_ci_scope("gpu")
    def test_dynamicemb_split_and_filter(self):
        self._prepare_dynamicemb_checkpoint()
        self.meta.write_text(
            json.dumps(
                {
                    "load_model": False,
                    "dynamicemb_load_table_names": {"model.model.ebc": ["old"]},
                }
            )
        )
        self.mapping.write_text(
            f"{self.dst} {self.src}\n"
            f"model.ec_dict.32.embeddings.candidate.weight {self.src}\n"
        )

        def inspect(view, model, table_names, optim, counter):
            self.assertEqual(table_names, {"model.model.ebc": ["old"]})
            self.assertTrue((Path(view) / self.source.name).is_symlink())
            self.assertFalse(optim)
            self.assertTrue(counter)
            folder = Path(view) / self.dest
            names = ["history", "candidate"]
            self.assertCountEqual(
                [f.name for f in folder.iterdir()],
                [name + suffix for name in names for suffix in self.files],
            )
            for name in names:
                for suffix in self.files:
                    link = folder / (name + suffix)
                    self.assertTrue(link.is_symlink())
                    self.assertTrue(link.samefile(self.source / ("old" + suffix)))

        loader = self._restore_dynamicemb(inspect)
        self.assertFalse(Path(loader.call_args.args[0]).exists())
        self.assertEqual(len(list(self.source.iterdir())), 2 * len(self.files))

    @parameterized.expand(
        [("explicit", "absent"), ("excluded", "old_extra"), ("unknown", None)],
        name_func=parameterized_name_func,
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_missing_source_hides_same_name(self, case, table):
        self._prepare_dynamicemb_checkpoint()
        source = self.src.replace(".old.", f".{table}.") if table else "unknown"
        self.mapping.write_text(f"{self.src} {source}\n")
        if case == "excluded":
            self.meta.write_text(
                json.dumps(
                    {
                        "load_model": False,
                        "dynamicemb_load_table_names": {self.source.name: ["old"]},
                    }
                )
            )

        def inspect(view, model, **kwargs):
            folder = Path(view) / self.source.name
            self.assertTrue(folder.is_dir())
            self.assertFalse((folder / "old_opt_args.json").exists())
            self.assertEqual(
                (folder / "old_extra_opt_args.json").exists(), case != "excluded"
            )

        self._restore_dynamicemb(inspect).assert_called_once()

    @mark_ci_scope("gpu")
    def test_dynamicemb_missing_directory(self):
        self._prepare_dynamicemb_checkpoint()
        shutil.rmtree(self.source.parent)
        self.mapping.unlink()
        self._restore_dynamicemb(None).assert_not_called()

    @mark_ci_scope("gpu")
    def test_dynamicemb_swap_uses_original_tables(self):
        self._prepare_dynamicemb_checkpoint()
        other = self.src.replace(".old.", ".old_extra.")
        self.mapping.write_text(f"{self.src} {other}\n{other} {self.src}\n")

        def inspect(view, model, **kwargs):
            folder = Path(view) / self.source.name
            for suffix in self.files:
                for dst, src in [("old", "old_extra"), ("old_extra", "old")]:
                    self.assertTrue(
                        (folder / (dst + suffix)).samefile(self.source / (src + suffix))
                    )

        self._restore_dynamicemb(inspect).assert_called_once()

    @mark_ci_scope("gpu")
    def test_dynamicemb_metadata_without_shards_is_corrupt(self):
        self._prepare_dynamicemb_checkpoint()
        for path in self.source.glob("old_*.rank_*"):
            path.unlink()
        with self.assertRaisesRegex(RuntimeError, "Incomplete DynamicEmb"):
            self._restore_dynamicemb(None)

    @mark_ci_scope("gpu")
    def test_dynamicemb_incomplete_shard_set(self):
        self._prepare_dynamicemb_checkpoint()
        for path in self.source.glob("old_emb_keys.*"):
            path.rename(
                path.with_name(path.name.replace("world_size_1", "world_size_2"))
            )

        def load_shards(view, model, **kwargs):
            from dynamicemb.checkpoint.files import get_loading_files

            get_loading_files(
                str(Path(view) / self.dest), "history", rank=0, world_size=1
            )

        with self.assertRaisesRegex(RuntimeError, "corrupted"):
            self._restore_dynamicemb(load_shards)

    @parameterized.expand(
        [("no_map", None), ("dense", "model.static.weight model.other.weight\n")],
        name_func=parameterized_name_func,
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_native_load_unchanged(self, _case, mapping):
        self._prepare_dynamicemb_checkpoint()
        if mapping:
            self.mapping.write_text(mapping)
        else:
            self.mapping.unlink()
        filters = {self.source.name: ["old"]}
        self.meta.write_text(
            json.dumps({"load_model": False, "dynamicemb_load_table_names": filters})
        )
        with mock.patch.object(
            checkpoint_util, "_prepare_dynamicemb_load_dir"
        ) as prepare_load_dir:
            loader = self._restore_dynamicemb(None)
            prepare_load_dir.assert_not_called()
        loader.assert_called_once_with(
            os.path.join(self.test_dir, "dynamicemb"),
            mock.ANY,
            table_names=filters,
            optim=False,
            counter=True,
        )

    @mark_ci_scope("gpu")
    def test_dynamicemb_scoped_tables_share_source_index(self):
        self._prepare_dynamicemb_checkpoint()
        (self.source / "scope").mkdir()
        for suffix in self.files:
            path = self.source / ("old" + suffix)
            path.rename(self.source / "scope" / path.name)
        source = self.src.replace(".old.", ".scope/old.")
        self.mapping.write_text(
            f"{self.dst} {source}\n"
            f"model.ec_dict.32.embeddings.scope/candidate.weight {source}\n"
        )

        def inspect(load_dir, model, **kwargs):
            from dynamicemb.checkpoint.files import get_loading_files

            folder = Path(load_dir) / self.dest
            for table in ("history", "scope/candidate"):
                files = get_loading_files(
                    str(folder), table, rank=0, world_size=1, read_all=True
                )
                self.assertEqual(
                    files,
                    tuple(
                        [str(folder / (table + suffix))] for suffix in self.files[1:]
                    ),
                )
                for suffix in self.files:
                    link = folder / (table + suffix)
                    self.assertTrue(link.samefile(self.source / ("scope/old" + suffix)))

        with mock.patch.object(
            checkpoint_util,
            "_index_dynamicemb_files",
            wraps=checkpoint_util._index_dynamicemb_files,
        ) as index_files:
            self._restore_dynamicemb(inspect)
        index_files.assert_called_once_with(self.source.absolute(), None)

    @mark_ci_scope("gpu")
    def test_dynamicemb_tile_inherits_table_filter(self):
        self._prepare_dynamicemb_checkpoint()
        self.mapping.unlink()
        filters = {self.source.name: ["old"]}
        self.meta.write_text(
            json.dumps({"load_model": False, "dynamicemb_load_table_names": filters})
        )
        with mock.patch.dict(os.environ, {"INPUT_TILE": "3"}):
            loader = self._restore_dynamicemb(None)
        self.assertEqual(
            loader.call_args.kwargs["table_names"],
            {self.source.name: ["old"], "model.model.ebc_user": ["old"]},
        )

    @parameterized.expand(
        [
            ("implicit", False, None, None, "old"),
            ("inherited", False, "old_extra", None, "old_extra"),
            ("existing", True, "old_extra", None, "user"),
            ("explicit", True, "old_extra", "old", "old"),
        ],
        name_func=parameterized_name_func,
    )
    @mark_ci_scope("gpu")
    def test_dynamicemb_user_table_resolution(
        self, _case, existing, base, override, expected
    ):
        self._prepare_dynamicemb_checkpoint()
        user_key = self.src.replace(".ebc.", ".ebc_user.")
        user = self.source.with_name("model.model.ebc_user")
        if existing:
            shutil.copytree(self.source, user)
        elif base:
            user.mkdir()
            for suffix in self.files:
                (user / ("other" + suffix)).write_bytes(b"other")
        lines = []
        for key, alias in [(self.src, base), (user_key, override)]:
            if alias:
                source = self.src.replace(".old.", f".{alias}.")
                lines.append(f"{key} {source}\n")
        if lines:
            self.mapping.write_text("".join(lines))
        else:
            self.mapping.unlink()

        def inspect(view, model, **kwargs):
            source = user / "old" if expected == "user" else self.source / expected
            for suffix in self.files:
                alias = Path(view) / user.name / ("old" + suffix)
                self.assertTrue(alias.samefile(str(source) + suffix))

        with mock.patch.dict(os.environ, {"INPUT_TILE": "3"}):
            loader = self._restore_dynamicemb(inspect)
        loader.assert_called_once()

    @mark_ci_scope("gpu")
    def test_dynamicemb_missing_inherited_source(self):
        self._prepare_dynamicemb_checkpoint()
        self.mapping.write_text(f"{self.src} {self.dst}\n")

        def inspect(view, model, **kwargs):
            user = Path(view) / "model.model.ebc_user"
            self.assertTrue(user.is_dir())
            self.assertFalse((user / "old_opt_args.json").exists())
            self.assertTrue((user / "old_extra_opt_args.json").exists())

        with mock.patch.dict(os.environ, {"INPUT_TILE": "3"}):
            self._restore_dynamicemb(inspect).assert_called_once()

    @mark_ci_scope("gpu")
    def test_dynamicemb_tile_twin_and_cleanup_on_failure(self):
        self._prepare_dynamicemb_checkpoint()
        twin = self.dest.replace("ec_dict", "ec_dict_user")
        paths = []

        def fail(view, model, **kwargs):
            paths.append(Path(view))
            self.assertEqual(os.readlink(paths[0] / twin), self.dest)
            self.assertTrue((paths[0] / twin / "history_opt_args.json").is_symlink())
            raise RuntimeError("test loader failure")

        with mock.patch.object(checkpoint_util, "is_input_tile_emb", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "test loader failure"):
                self._restore_dynamicemb(fail)
        self.assertFalse(paths[0].exists())

    @mark_ci_scope("gpu")
    def test_dynamicemb_invalid_source_path(self):
        self._prepare_dynamicemb_checkpoint()
        self.mapping.write_text(f"{self.dst} model.ebc.embedding_bags.../old.weight\n")
        with self.assertRaisesRegex(ValueError, "Invalid DynamicEmb"):
            self._restore_dynamicemb(None)

    def test_latest_checkpoint_with_model_dir(self):
        os.makedirs(os.path.join(self.test_dir, "model.ckpt-0"))
        os.makedirs(os.path.join(self.test_dir, "model.ckpt-10"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(self.test_dir)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-10"))
        self.assertEqual(step, 10)
        ckpt_path, step = checkpoint_util.latest_checkpoint(
            os.path.join(self.test_dir, "model.ckpt-0")
        )
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-0"))
        self.assertEqual(step, 0)

    def test_best_checkpoint_model_dir(self):
        os.makedirs(os.path.join(self.test_dir, "model.ckpt-0"))
        os.makedirs(os.path.join(self.test_dir, "model.ckpt-10"))
        os.makedirs(os.path.join(self.test_dir, "model.ckpt-20"))
        with open(os.path.join(self.test_dir, TRAIN_EVAL_RESULT_FILENAME), "w+") as f:
            f.write('{"global_step":0, "auc": 0.633, "grouped_auc": 0.565}\n')
            f.write('{"global_step":10, "auc": 0.632, "grouped_auc": 0.570}\n')
            f.write('{"global_step":20, "auc": 0.631, "grouped_auc": 0.567}\n')
        config = ExportConfig(exporter_type="best", best_exporter_metric="grouped_auc")
        ckpt_path, step = checkpoint_util.best_checkpoint(self.test_dir, config)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-10"))
        self.assertEqual(step, 10)
        config.metric_larger_is_better = False
        ckpt_path, step = checkpoint_util.best_checkpoint(self.test_dir, config)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-0"))
        self.assertEqual(step, 0)

    def test_best_checkpoint_skips_undefined_scores(self):
        for step in (0, 10, 20):
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        with open(os.path.join(self.test_dir, TRAIN_EVAL_RESULT_FILENAME), "w+") as f:
            f.write('{"global_step":0, "weighted_gauc": null}\n')
            f.write('{"global_step":10, "weighted_gauc": 0.6}\n')
            f.write('{"global_step":20, "weighted_gauc": null}\n')
        config = ExportConfig(
            exporter_type="best", best_exporter_metric="weighted_gauc"
        )
        ckpt_path, step = checkpoint_util.best_checkpoint(self.test_dir, config)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-10"))
        self.assertEqual(step, 10)

    def test_best_checkpoint_all_undefined_falls_back_to_latest(self):
        for step in (0, 10):
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        with open(os.path.join(self.test_dir, TRAIN_EVAL_RESULT_FILENAME), "w+") as f:
            f.write('{"global_step":0, "weighted_gauc": null}\n')
            f.write('{"global_step":10, "weighted_gauc": null}\n')
        config = ExportConfig(
            exporter_type="best", best_exporter_metric="weighted_gauc"
        )
        ckpt_path, step = checkpoint_util.best_checkpoint(self.test_dir, config)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-10"))
        self.assertEqual(step, 10)

    def test_latest_checkpoint_with_custom_dir(self):
        os.makedirs(os.path.join(self.test_dir, "custom/model"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(
            os.path.join(self.test_dir, "custom")
        )
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "custom"))
        self.assertEqual(step, 0)

    def test_latest_checkpoint_with_unsuffixed_ckpt(self):
        os.makedirs(os.path.join(self.test_dir, "model.ckpt/model"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(self.test_dir)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt"))
        self.assertEqual(step, 0)

    def test_latest_checkpoint_prefers_stepped_over_unsuffixed(self):
        os.makedirs(os.path.join(self.test_dir, "model.ckpt/model"))
        os.makedirs(os.path.join(self.test_dir, "model.ckpt-10/model"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(self.test_dir)
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt-10"))
        self.assertEqual(step, 10)

    def test_latest_checkpoint_without_any_ckpt(self):
        os.makedirs(os.path.join(self.test_dir, "model.ckpt"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(self.test_dir)
        self.assertIsNone(ckpt_path)
        self.assertEqual(step, -1)

    def test_latest_checkpoint_prefers_dir_itself_over_unsuffixed(self):
        os.makedirs(os.path.join(self.test_dir, "model"))
        os.makedirs(os.path.join(self.test_dir, "model.ckpt/model"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(self.test_dir)
        self.assertEqual(ckpt_path, self.test_dir)
        self.assertEqual(step, 0)

    def test_latest_checkpoint_on_unsuffixed_ckpt_path(self):
        os.makedirs(os.path.join(self.test_dir, "model.ckpt/model"))
        ckpt_path, step = checkpoint_util.latest_checkpoint(
            os.path.join(self.test_dir, "model.ckpt")
        )
        self.assertEqual(ckpt_path, os.path.join(self.test_dir, "model.ckpt"))
        self.assertEqual(step, 0)

    def _remaining_ckpt_steps(self):
        return sorted(
            int(p.rsplit("-", 1)[1])
            for p in os.listdir(self.test_dir)
            if p.startswith("model.ckpt-")
        )

    @parameterized.expand(
        [
            # name, keep_checkpoint_max, protect_best, expected remaining steps
            ("keep_all", 0, False, [0, 10, 20, 30]),
            ("recent_2", 2, False, [20, 30]),
            ("protect_best", 2, True, [10, 20, 30]),
            ("keep_ge_count", 10, False, [0, 10, 20, 30]),
        ]
    )
    def test_checkpoint_manager_prune(
        self, _name, keep_checkpoint_max, protect_best, expected_steps
    ):
        for step in [0, 10, 20, 30]:
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        export_config = None
        if protect_best:
            with open(
                os.path.join(self.test_dir, TRAIN_EVAL_RESULT_FILENAME), "w"
            ) as f:
                f.write('{"global_step":0, "auc":0.50}\n')
                f.write('{"global_step":10, "auc":0.99}\n')  # best, outside recent-2
                f.write('{"global_step":20, "auc":0.60}\n')
                f.write('{"global_step":30, "auc":0.70}\n')
            export_config = ExportConfig(
                exporter_type="best",
                best_exporter_metric="auc",
                metric_larger_is_better=True,
            )
        manager = checkpoint_util.CheckpointManager(
            self.test_dir,
            keep_checkpoint_max=keep_checkpoint_max,
            export_config=export_config,
        )
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            manager.prune()
            manager.close()  # drains the async worker -> deterministic
        self.assertEqual(self._remaining_ckpt_steps(), expected_steps)

    def test_checkpoint_manager_prune_non_rank_zero(self):
        for step in [0, 10, 20, 30]:
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        manager = checkpoint_util.CheckpointManager(
            self.test_dir, keep_checkpoint_max=2
        )
        with mock.patch.dict(os.environ, {"RANK": "1"}):
            manager.prune()
            manager.close()
        self.assertEqual(self._remaining_ckpt_steps(), [0, 10, 20, 30])

    def test_checkpoint_manager_prune_keeps_protected_checkpoint(self):
        for step in [0, 10, 20, 30]:
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        protected_ckpt = os.path.join(self.test_dir, "model.ckpt-10")
        manager = checkpoint_util.CheckpointManager(
            self.test_dir, keep_checkpoint_max=2
        )
        manager.protect_checkpoint(protected_ckpt)
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            manager.prune()
            manager.close()
        self.assertEqual(self._remaining_ckpt_steps(), [10, 20, 30])

        manager.unprotect_checkpoint(protected_ckpt)
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            manager.prune()
            manager.close()
        self.assertEqual(self._remaining_ckpt_steps(), [20, 30])

    def test_checkpoint_manager_prune_idempotent(self):
        for step in [0, 10, 20, 30]:
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        manager = checkpoint_util.CheckpointManager(
            self.test_dir, keep_checkpoint_max=2
        )
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            manager.prune()
            manager.prune()  # coalesced; must not double-delete or error
            manager.close()
        self.assertEqual(self._remaining_ckpt_steps(), [20, 30])

    def test_checkpoint_manager_finalizer_drains(self):
        # Simulate the exception path: prune() runs but close() is never reached.
        # The weakref.finalize safety net must drain the worker at interpreter exit.
        for step in [0, 10, 20, 30]:
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        manager = checkpoint_util.CheckpointManager(
            self.test_dir, keep_checkpoint_max=2
        )
        with mock.patch.dict(os.environ, {"RANK": "0"}):
            manager.prune()
        self.assertTrue(manager._finalizer.alive)
        manager._finalizer()  # invoke directly to simulate at-exit
        self.assertEqual(self._remaining_ckpt_steps(), [20, 30])
        self.assertFalse(manager._prune_worker.is_alive())
        self.assertFalse(manager._finalizer.alive)

    def test_checkpoint_manager_discovery(self):
        for step in [0, 10, 20]:
            os.makedirs(os.path.join(self.test_dir, f"model.ckpt-{step}"))
        with open(os.path.join(self.test_dir, TRAIN_EVAL_RESULT_FILENAME), "w") as f:
            f.write('{"global_step":0, "auc":0.6}\n')
            f.write('{"global_step":10, "auc":0.7}\n')  # best
            f.write('{"global_step":20, "auc":0.5}\n')
        export_config = ExportConfig(
            exporter_type="best",
            best_exporter_metric="auc",
            metric_larger_is_better=True,
        )
        manager = checkpoint_util.CheckpointManager(
            self.test_dir, export_config=export_config
        )
        self.assertEqual(
            manager.latest_checkpoint(),
            checkpoint_util.latest_checkpoint(self.test_dir),
        )
        self.assertEqual(
            manager.best_checkpoint(),
            checkpoint_util.best_checkpoint(self.test_dir, export_config),
        )
        self.assertEqual(manager.best_checkpoint()[1], 10)

    def test_dist_report_ts_agrees_across_ranks(self):
        """Ranks at different event-times record the same one on the checkpoint.

        The directory a checkpoint is written to, and the event-time recorded in
        its meta, have to be identical on every rank; the save is collective, so
        a rank-local event-time would split one checkpoint across directories.
        """
        # triggers off: the reconcile happens once, only because a save fired
        reported = self._run_report_ts_workers(
            data_timestamps=[3600.0, 3660.0], ts_interval_s=0, ts_quorum=0.5
        )
        self.assertEqual(reported[0], reported[1])
        # quorum 0.5 over [3600, 3660]: largest T with at least 1 value >= T
        self.assertEqual(reported[0], f"{3660.0!r} 1")

    def test_dist_report_ts_reuses_the_trigger_gather(self):
        """With the triggers on, reporting must not gather a second time.

        The trigger already reconciled this step; repeating it returns the same
        value, so a second all_gather_object is pure waste. Quorum 1.0 with one
        rank lacking a timestamp leaves the trigger unmet, which is the path
        where the redundant gather used to happen.
        """
        reported = self._run_report_ts_workers(
            data_timestamps=[3600.0, -1.0], ts_interval_s=3600, ts_quorum=1.0
        )
        self.assertEqual(reported[0], reported[1])
        # quorum unmet -> nothing to report, and exactly one gather
        self.assertEqual(reported[0], "None 1")

    def _run_report_ts_workers(self, data_timestamps, ts_interval_s, ts_quorum):
        port = misc_util.get_free_port()
        procs = []
        ctx = mp.get_context("spawn")
        for i, data_timestamp in enumerate(data_timestamps):
            p = ctx.Process(
                target=_report_ts_worker,
                args=(
                    self.test_dir,
                    i,
                    len(data_timestamps),
                    port,
                    data_timestamp,
                    ts_interval_s,
                    ts_quorum,
                ),
            )
            p.start()
            procs.append(p)
        for i, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker-{i} failed.")
        reported = []
        for i in range(len(data_timestamps)):
            with open(os.path.join(self.test_dir, f"report_ts.{i}")) as f:
                reported.append(f.read())
        return reported

    def test_dist_save_restore_model(self):
        port = misc_util.get_free_port()
        procs = []
        ctx = mp.get_context("spawn")
        for i in range(2):
            p = ctx.Process(
                target=_save_restore_worker, args=(self.test_dir, i, 2, port)
            )
            p.start()
            procs.append(p)
        for i, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker-{i} failed.")
        param_names = checkpoint_util.list_distcp_param(self.test_dir)
        self.assertEqual(
            sorted(param_names),
            [
                "ebc.embedding_bags.large_table_0.weight",
                "ebc.embedding_bags.large_table_1.weight",
                "ebc.embedding_bags.small_table_0.weight",
                "ebc.embedding_bags.small_table_1.weight",
                "linear.bias",
                "linear.weight",
                "state.ebc.embedding_bags.large_table_0.weight.large_table_0.momentum1",
                "state.ebc.embedding_bags.large_table_1.weight.large_table_1.momentum1",
                "state.ebc.embedding_bags.small_table_0.weight.small_table_0.momentum1",
                "state.ebc.embedding_bags.small_table_1.weight.small_table_1.momentum1",
                "state.linear.bias.exp_avg",
                "state.linear.bias.exp_avg_sq",
                "state.linear.bias.step",
                "state.linear.weight.exp_avg",
                "state.linear.weight.exp_avg_sq",
                "state.linear.weight.step",
            ],
        )

    def test_dist_partial_restore_model(self):
        port = misc_util.get_free_port()
        procs = []
        ctx = mp.get_context("spawn")
        for i in range(2):
            p = ctx.Process(
                target=_partial_restore_worker, args=(self.test_dir, i, 2, port)
            )
            p.start()
            procs.append(p)
        for i, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker-{i} failed.")

    def test_dist_remap_restore_model(self):
        port = misc_util.get_free_port()
        procs = []
        ctx = mp.get_context("spawn")
        remap_file_path = os.path.join(self.test_dir, "mapping.txt")
        with open(remap_file_path, "w") as f:
            f.write(
                "ebc.embedding_bags.large_table_2.weight\tebc.embedding_bags.large_table_0.weight\n"
            )
            f.write(
                "ebc.embedding_bags.small_table_2.weight\tebc.embedding_bags.small_table_0.weight\n"
            )
        for i in range(2):
            p = ctx.Process(
                target=_remap_restore_worker,
                args=(self.test_dir, i, 2, port, remap_file_path),
            )
            p.start()
            procs.append(p)
        for i, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker-{i} failed.")

    def test_input_tile_restores_without_mapping_file(self):
        cases = [
            (
                "ebc",
                ("group", "ebc", "embedding_bags", "table"),
                ("group", "ebc_user", "embedding_bags", "table"),
            ),
            (
                "legacy_ec_list",
                ("group", "ec_list", "0"),
                ("group", "ec_dict_user", "4"),
            ),
        ]
        for name, source_path, target_path in cases:
            with self.subTest(name=name):
                checkpoint_dir = os.path.join(self.test_dir, name)
                source = _create_nested_embedding_model(source_path, 1.0)
                save(
                    source.state_dict(),
                    checkpoint_id=os.path.join(checkpoint_dir, "model"),
                )
                target = _create_nested_embedding_model(target_path, 0.0)

                with mock.patch.dict(os.environ, {"INPUT_TILE": "3"}):
                    checkpoint_util.restore_model(checkpoint_dir, target)

                torch.testing.assert_close(
                    target.state_dict()[".".join(target_path) + ".weight"],
                    source.state_dict()[".".join(source_path) + ".weight"],
                )

    @parameterized.expand(
        [
            ("inherited", False, None, 1.0),
            ("existing", True, None, 2.0),
            ("override", True, "explicit", 3.0),
            ("missing", True, "absent", 0.0),
        ],
        name_func=parameterized_name_func,
    )
    @mark_ci_scope("gpu")
    def test_input_tile_mapping_priority(self, _case, existing, override, value):
        path = ("group", "ec_dict_user", "4", "embeddings", "video")
        key = ".".join(path) + ".weight"
        twin = key.replace("ec_dict_user", "ec_dict")
        state = {"original": torch.ones(2, 4), "explicit": torch.full((2, 4), 3.0)}
        if existing:
            state[key] = torch.full((2, 4), 2.0)
        save(state, checkpoint_id=os.path.join(self.test_dir, "model"), no_dist=True)
        mapping = Path(self.test_dir) / "param_map.txt"
        lines = [f"{twin} original\n", "original explicit\n"]
        if override:
            lines.append(f"{key} {override}\n")
        mapping.write_text("".join(lines))
        target = _create_nested_embedding_model(path, 0.0)
        with mock.patch.dict(os.environ, {"INPUT_TILE": "3"}):
            checkpoint_util.restore_model(
                self.test_dir, target, ckpt_param_map_path=str(mapping)
            )
        torch.testing.assert_close(target.state_dict()[key], torch.full((2, 4), value))

    @parameterized.expand(
        [("explicit", "missing"), ("same_name", None)],
        name_func=parameterized_name_func,
    )
    @mark_ci_scope("gpu")
    def test_missing_source_warns_and_keeps_target(self, _case, alias):
        state = {"bias": torch.ones(1)}
        if alias:
            state["weight"] = torch.ones(1, 1)
        save(state, checkpoint_id=os.path.join(self.test_dir, "model"), no_dist=True)
        mapping = Path(self.test_dir) / "param_map.txt"
        if alias:
            mapping.write_text(f"weight {alias}\n")
        target = nn.Linear(1, 1)
        initial = target.weight.detach().clone()
        with self.assertLogs(checkpoint_util.logger, level="WARNING") as logs:
            checkpoint_util.restore_model(
                self.test_dir,
                target,
                ckpt_param_map_path=str(mapping) if alias else None,
            )
        self.assertIn("weight", logs.output[0])
        self.assertIn(alias or "weight", logs.output[0])
        torch.testing.assert_close(target.weight, initial)
        torch.testing.assert_close(target.bias, state["bias"])

    def test_restore_model_error_on_missing_keys(self):
        class SmallModel(nn.Module):
            def __init__(self, with_extra=False):
                super().__init__()
                self.dense = nn.Linear(4, 2)
                if with_extra:
                    self.extra = nn.Linear(2, 2)

        port = misc_util.get_free_port()
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            world_size=1,
            rank=0,
        )
        try:
            model = SmallModel()
            checkpoint_util.save_model(self.test_dir, model)

            restored = SmallModel(with_extra=True)
            extra_weight = restored.extra.weight.detach().clone()
            checkpoint_util.restore_model(self.test_dir, restored)
            torch.testing.assert_close(restored.dense.weight, model.dense.weight)
            self.assertTrue(torch.equal(restored.extra.weight, extra_weight))

            with self.assertRaisesRegex(RuntimeError, "extra.weight"):
                checkpoint_util.restore_model(
                    self.test_dir, restored, error_on_missing_keys=True
                )
        finally:
            dist.destroy_process_group()

    def test_dense_ema_save_restore_and_inference_overlay(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(3, 2)
                self.dense = nn.Linear(2, 1)
                self.bn = nn.BatchNorm1d(1)

        model = Model()
        dense_ema = DenseEMA(
            {
                "dense.weight": model.dense.weight,
                "dense.bias": model.dense.bias,
            },
            decay=0.5,
        )
        with torch.no_grad():
            model.dense.weight.fill_(2.0)
            model.dense.bias.fill_(2.0)
            model.embedding.weight.fill_(5.0)
            model.bn.running_mean.fill_(7.0)
        dense_ema.update()
        with torch.no_grad():
            model.dense.weight.fill_(4.0)
            model.dense.bias.fill_(4.0)
        dense_ema.update()

        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(
                self.test_dir,
                model,
                dense_ema=dense_ema,
            )

            raw_model = Model()
            checkpoint_util.restore_model(self.test_dir, raw_model)
            torch.testing.assert_close(
                raw_model.dense.weight,
                torch.full_like(raw_model.dense.weight, 4.0),
            )
            torch.testing.assert_close(
                raw_model.embedding.weight,
                torch.full_like(raw_model.embedding.weight, 5.0),
            )
            torch.testing.assert_close(
                raw_model.bn.running_mean,
                torch.full_like(raw_model.bn.running_mean, 7.0),
            )

            inference_model = Model()
            checkpoint_util.restore_model(
                self.test_dir,
                inference_model,
                use_dense_ema=True,
            )
            torch.testing.assert_close(
                inference_model.dense.weight,
                torch.full_like(inference_model.dense.weight, 3.0),
            )
            torch.testing.assert_close(
                inference_model.embedding.weight,
                torch.full_like(inference_model.embedding.weight, 5.0),
            )
            torch.testing.assert_close(
                inference_model.bn.running_mean,
                torch.full_like(inference_model.bn.running_mean, 7.0),
            )

            resumed_model = Model()
            resumed_ema = DenseEMA(
                {
                    "dense.weight": resumed_model.dense.weight,
                    "dense.bias": resumed_model.dense.bias,
                },
                decay=0.5,
            )
            checkpoint_util.restore_model(
                self.test_dir,
                resumed_model,
                dense_ema=resumed_ema,
            )
            torch.testing.assert_close(
                resumed_model.dense.weight,
                torch.full_like(resumed_model.dense.weight, 4.0),
            )
            torch.testing.assert_close(
                resumed_ema.state_dict()["dense.weight"],
                torch.full_like(resumed_model.dense.weight, 3.0),
            )
            self.assertEqual(resumed_ema.n_averaged.item(), 2)

    def test_dense_ema_missing_checkpoint_resets_state(self):
        model = nn.Linear(2, 1)
        dense_ema = DenseEMA(
            {
                "weight": model.weight,
                "bias": model.bias,
            },
            decay=0.5,
        )
        dense_ema.update()
        self.assertEqual(dense_ema.n_averaged.item(), 1)
        with torch.no_grad():
            model.weight.fill_(3.0)
            model.bias.fill_(4.0)

        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(self.test_dir, model)
            checkpoint_util.restore_model(
                self.test_dir,
                model,
                dense_ema=dense_ema,
            )
        self.assertEqual(dense_ema.n_averaged.item(), 0)
        torch.testing.assert_close(
            dense_ema.state_dict()["weight"],
            torch.full_like(model.weight, 3.0),
        )
        torch.testing.assert_close(
            dense_ema.state_dict()["bias"],
            torch.full_like(model.bias, 4.0),
        )

    def test_dense_ema_partial_checkpoint_keeps_restored_model_parameters(self):
        model = nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.fill_(2.0)
            model.bias.fill_(3.0)
        dense_ema = DenseEMA({"weight": model.weight}, decay=0.5)
        dense_ema.update()
        with torch.no_grad():
            model.weight.fill_(4.0)
            model.bias.fill_(5.0)

        with mock.patch.object(checkpoint_util, "has_dynamicemb", False):
            checkpoint_util.save_model(
                self.test_dir,
                model,
                dense_ema=dense_ema,
            )
            resumed_model = nn.Linear(2, 1)
            resumed_ema = DenseEMA(
                {
                    "weight": resumed_model.weight,
                    "bias": resumed_model.bias,
                },
                decay=0.5,
            )
            checkpoint_util.restore_model(
                self.test_dir,
                resumed_model,
                dense_ema=resumed_ema,
            )

        self.assertEqual(resumed_ema.n_averaged.item(), 1)
        torch.testing.assert_close(
            resumed_ema.state_dict()["weight"],
            torch.full_like(resumed_model.weight, 2.0),
        )
        torch.testing.assert_close(
            resumed_ema.state_dict()["bias"],
            torch.full_like(resumed_model.bias, 5.0),
        )

    def test_remap_input_tile_user_key_maps_user_twins(self) -> None:
        self.assertEqual(
            checkpoint_util.remap_input_tile_user_key(
                "model.eg.ebc_user.embedding_bags.t.weight"
            ),
            "model.eg.ebc.embedding_bags.t.weight",
        )
        self.assertEqual(
            checkpoint_util.remap_input_tile_user_key("model.eg.mc_ec_dict_user.16.w"),
            "model.eg.mc_ec_dict.16.w",
        )

    def test_remap_input_tile_user_key_passthrough(self) -> None:
        self.assertEqual(
            checkpoint_util.remap_input_tile_user_key("model.mlp.weight"),
            "model.mlp.weight",
        )

    def test_remap_input_tile_user_key_respects_valid_keys(self) -> None:
        fqn = "model.eg.ebc_user.embedding_bags.t.weight"
        target = "model.eg.ebc.embedding_bags.t.weight"
        # a matching pattern whose candidate is invalid leaves the key alone
        self.assertEqual(
            checkpoint_util.remap_input_tile_user_key(fqn, {"unrelated"}), fqn
        )
        self.assertEqual(
            checkpoint_util.remap_input_tile_user_key(fqn, {target}), target
        )

    def test_round_trip(self):
        original = [_lr_scheduler(0.01), _lr_scheduler(0.01, by_epoch=True)]
        for scheduler, step in zip(original, (4, 7)):
            scheduler.set_step(step)
        manager = checkpoint_util.CheckpointManager(self.test_dir)
        self.addCleanup(manager.close)
        with (
            mock.patch("tzrec.utils.checkpoint_util.save_model"),
        ):
            ckpt = manager.save(3, nn.Linear(1, 1), lr_schedulers=original)
        with open(os.path.join(ckpt, checkpoint_util.LR_SCHEDULER_CKPT_FILENAME)) as f:
            states = json.load(f)
        self.assertEqual(
            states,
            [
                {"type": "ExponentialDecayLR", "state": {"last_epoch": 4}},
                {"type": "ExponentialDecayLR", "state": {"last_epoch": 7}},
            ],
        )
        resumed = [_lr_scheduler(0.01), _lr_scheduler(0.01, by_epoch=True)]
        with mock.patch("tzrec.utils.checkpoint_util.restore_model"):
            manager.restore(ckpt, nn.Linear(1, 1), lr_schedulers=resumed)
        for expected, actual in zip(original, resumed):
            self.assertEqual(expected.state_dict(), actual.state_dict())
            self.assertEqual(
                actual.optimizer.param_groups[0]["lr"], expected.get_last_lr()[0]
            )

    def test_round_trip_through_fsspec_uri(self):
        """model_dir may be an fsspec URI, where os.replace does not apply."""
        filesystem_util.apply_monkeypatch()
        self.addCleanup(filesystem_util.remove_monkeypatch)
        ckpt_dir = "file://" + os.path.join(self.test_dir, "model.ckpt-4")
        original = _lr_scheduler(0.01)
        original.set_step(4)
        checkpoint_util.save_lr_schedulers(ckpt_dir, [original])
        resumed = _lr_scheduler(0.01)
        checkpoint_util.restore_lr_schedulers(ckpt_dir, [resumed])
        self.assertEqual(resumed.state_dict(), original.state_dict())

    def test_no_saved_state_warns_and_keeps_initial_schedule(self):
        """A checkpoint from before this existed has nothing to restore."""
        ckpt = os.path.join(self.test_dir, "model.ckpt-3")
        os.makedirs(ckpt)
        checkpoint_util.save_meta(ckpt, 3)
        checkpoint_util.save_dataloader_state(
            ckpt, {checkpoint_util.EPOCHS_COMPLETED: 2}
        )
        scheduler = _lr_scheduler(0.01)
        fresh = _lr_scheduler(0.01)
        with self.assertLogs(level="WARNING") as logs:
            checkpoint_util.restore_lr_schedulers(ckpt, [scheduler])
        self.assertIn("no LR scheduler state", "".join(logs.output))
        # the step counter and the completed-epoch count are both on disk and
        # both ignored: neither is the position the schedule actually held
        self.assertEqual(scheduler.state_dict(), fresh.state_dict())
        self.assertEqual(
            scheduler.optimizer.param_groups[0]["lr"], fresh.get_last_lr()[0]
        )

    def test_scheduler_type_mismatch(self):
        scheduler = _lr_scheduler(0.01)
        schedulers = [scheduler, ConstantLR(scheduler.optimizer)]
        checkpoint_util.save_lr_schedulers(self.test_dir, schedulers)
        with self.assertRaisesRegex(ValueError, "types/order"):
            checkpoint_util.restore_lr_schedulers(self.test_dir, schedulers[::-1])


class DataloaderCheckpointTest(unittest.TestCase):
    """Tests for dataloader checkpoint utilities."""

    def setUp(self):
        self.test_dir = make_test_dir()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_save_restore_dataloader_state(self):
        """Test saving and restoring dataloader state."""
        checkpoint_state = {
            "/data/test.parquet:0": 499,
            "/data/test.parquet:500": 999,
        }

        # Save
        os.environ["RANK"] = "0"
        checkpoint_util.save_dataloader_state(self.test_dir, checkpoint_state)

        # Verify file exists
        ckpt_path = os.path.join(
            self.test_dir, checkpoint_util.DATALOADER_CKPT_FILENAME
        )
        self.assertTrue(os.path.exists(ckpt_path))

        # Restore
        restored_state = checkpoint_util.restore_dataloader_state(self.test_dir)
        self.assertEqual(restored_state, checkpoint_state)

    def _read_meta(self, ckpt_dir):
        with open(os.path.join(ckpt_dir, checkpoint_util.CKPT_META_FILENAME)) as f:
            return json.load(f)

    def test_save_meta(self):
        """A checkpoint records which step it is."""
        with mock.patch.dict(os.environ, {}, clear=True):
            checkpoint_util.save_meta(self.test_dir, 300)

        self.assertEqual(self._read_meta(self.test_dir), {"step": 300})

    def test_save_meta_data_ts(self):
        """The consumed event-time is recorded when the source has one."""
        with mock.patch.dict(os.environ, {}, clear=True):
            checkpoint_util.save_meta(self.test_dir, 300, data_ts=1755000000.0)

        self.assertEqual(
            self._read_meta(self.test_dir), {"step": 300, "data_ts": 1755000000.0}
        )

    def test_save_meta_tag(self):
        """CHECKPOINT_TAG labels the checkpoint for an external scheduler."""
        with mock.patch.dict(os.environ, {"CHECKPOINT_TAG": "20260828"}):
            checkpoint_util.save_meta(self.test_dir, 300)

        self.assertEqual(
            self._read_meta(self.test_dir), {"step": 300, "tag": "20260828"}
        )

    def test_save_meta_non_zero_rank_skips(self):
        """Only rank 0 writes the meta."""
        with mock.patch.dict(os.environ, {"RANK": "1"}):
            checkpoint_util.save_meta(self.test_dir, 300)

        self.assertFalse(
            os.path.exists(
                os.path.join(self.test_dir, checkpoint_util.CKPT_META_FILENAME)
            )
        )

    def test_save_meta_keeps_restore_defaults(self):
        """The recorded info leaves the restore-relevant keys at their defaults."""
        with mock.patch.dict(os.environ, {"CHECKPOINT_TAG": "t"}):
            checkpoint_util.save_meta(self.test_dir, 300, data_ts=1.0)

        meta = self._read_meta(self.test_dir)
        self.assertTrue(meta.get("load_model", True))
        self.assertTrue(meta.get("load_optim", True))
        self.assertIsNone(meta.get("dynamicemb_load_table_names", None))

    def test_save_success_marker(self):
        """The marker is empty; its presence is the whole signal."""
        checkpoint_util.save_success_marker(self.test_dir)

        marker_path = os.path.join(self.test_dir, checkpoint_util.CKPT_SUCCESS_FILENAME)
        self.assertTrue(os.path.exists(marker_path))
        self.assertEqual(os.path.getsize(marker_path), 0)

    def test_save_success_marker_creates_dir(self):
        """The marker can be written before the directory exists."""
        ckpt_dir = os.path.join(self.test_dir, "model.ckpt-10")
        checkpoint_util.save_success_marker(ckpt_dir)

        self.assertTrue(
            os.path.exists(
                os.path.join(ckpt_dir, checkpoint_util.CKPT_SUCCESS_FILENAME)
            )
        )

    def test_save_success_marker_non_zero_rank_skips(self):
        """Only rank 0 writes the marker."""
        with mock.patch.dict(os.environ, {"RANK": "1"}):
            checkpoint_util.save_success_marker(self.test_dir)

        self.assertFalse(
            os.path.exists(
                os.path.join(self.test_dir, checkpoint_util.CKPT_SUCCESS_FILENAME)
            )
        )

    def test_restore_dataloader_state_not_found(self):
        """Test restore returns None when no checkpoint exists."""
        restored_state = checkpoint_util.restore_dataloader_state(self.test_dir)
        self.assertIsNone(restored_state)

    def test_update_checkpoint_state(self):
        """Test merging checkpoint info by taking max per key."""
        checkpoint_state = {"path:0": 100, "path:500": 200}

        # Update with higher values
        checkpoint_info = {"path:0": 150, "path:500": 180}  # 150 > 100, 180 < 200
        checkpoint_util.update_dataloder_state(checkpoint_state, checkpoint_info)

        self.assertEqual(checkpoint_state["path:0"], 150)  # Updated
        self.assertEqual(checkpoint_state["path:500"], 200)  # Not updated (200 > 180)

    def test_update_checkpoint_state_with_new_keys(self):
        """Test adding new keys to checkpoint state."""
        checkpoint_state = {"path:0": 100}

        checkpoint_info = {"path:500": 200}  # New key
        checkpoint_util.update_dataloder_state(checkpoint_state, checkpoint_info)

        self.assertEqual(checkpoint_state["path:0"], 100)
        self.assertEqual(checkpoint_state["path:500"], 200)

    def test_update_checkpoint_state_with_none(self):
        """Test handling None checkpoint info."""
        checkpoint_state = {"path:0": 100}

        checkpoint_util.update_dataloder_state(checkpoint_state, None)

        # State should be unchanged
        self.assertEqual(checkpoint_state, {"path:0": 100})

    def test_update_checkpoint_state_empty(self):
        """Test updating empty checkpoint state."""
        checkpoint_state = {}

        checkpoint_info = {"path:0": 100, "path:500": 200}
        checkpoint_util.update_dataloder_state(checkpoint_state, checkpoint_info)

        self.assertEqual(checkpoint_state, {"path:0": 100, "path:500": 200})

    @parameterized.expand(
        [
            # no reference yet -> only initialize, never save
            param(
                "first_batch",
                data_ts=1000,
                last=None,
                interval=600,
                targets=[500],
                expected=False,
            ),
            # floor(3600/3600)=1 > floor(3599/3600)=0
            param(
                "interval_crossed",
                data_ts=3600,
                last=3599,
                interval=3600,
                targets=[],
                expected=True,
            ),
            # floor(3500/3600) == floor(3000/3600) == 0
            param(
                "interval_not_crossed",
                data_ts=3500,
                last=3000,
                interval=3600,
                targets=[],
                expected=False,
            ),
            param(
                "interval_disabled",
                data_ts=10000,
                last=0,
                interval=0,
                targets=[],
                expected=False,
            ),
            # target boundary is inclusive on the right
            param(
                "target_crossed_exact",
                data_ts=1500,
                last=1000,
                interval=0,
                targets=[1500],
                expected=True,
            ),
            param(
                "target_crossed_past",
                data_ts=1600,
                last=1000,
                interval=0,
                targets=[1500],
                expected=True,
            ),
            param(
                "target_not_reached",
                data_ts=1400,
                last=1000,
                interval=0,
                targets=[1500],
                expected=False,
            ),
            param(
                "target_no_refire",
                data_ts=2000,
                last=1500,
                interval=0,
                targets=[1500],
                expected=False,
            ),
            param(
                "multiple_targets",
                data_ts=1600,
                last=1000,
                interval=0,
                targets=[900, 1500, 5000],
                expected=True,
            ),
            # same interval bucket, but a target at 1500 is crossed
            param(
                "interval_and_targets",
                data_ts=1600,
                last=1000,
                interval=3600,
                targets=[1500],
                expected=True,
            ),
        ]
    )
    def test_should_save_on_timestamp(
        self, _name, data_ts, last, interval, targets, expected
    ):
        self.assertEqual(
            checkpoint_util.should_save_on_timestamp(data_ts, last, interval, targets),
            expected,
        )

    @parameterized.expand(
        [
            param("empty", ts_list=[], quorum=0.5, expected=None),
            param("single", ts_list=[42.0], quorum=0.5, expected=42.0),
            param("all_equal", ts_list=[5.0, 5.0, 5.0], quorum=0.5, expected=5.0),
            # quorum=1.0 -> all workers must be past T -> min
            param(
                "full_quorum_is_min",
                ts_list=[10.0, 20.0, 30.0, 40.0],
                quorum=1.0,
                expected=10.0,
            ),
            # quorum near 0 -> any one worker -> max
            param(
                "tiny_quorum_is_max",
                ts_list=[10.0, 20.0, 30.0, 40.0],
                quorum=0.01,
                expected=40.0,
            ),
            # m=4, k=ceil(0.5*4)=2 -> 2nd largest, half are >= it
            param(
                "half_even", ts_list=[10.0, 20.0, 30.0, 40.0], quorum=0.5, expected=30.0
            ),
            # m=3, k=ceil(1.5)=2 -> median
            param("half_odd", ts_list=[10.0, 30.0, 20.0], quorum=0.5, expected=20.0),
            # a single far-future garbage value does not move the median
            param(
                "robust_to_outlier",
                ts_list=[100.0, 101.0, 1e18],
                quorum=0.5,
                expected=101.0,
            ),
            # -1.0 (worker without a timestamp) sorts low, counts as "not past":
            # 2 of 3 have a real time, quorum 0.5 met -> 100.0
            param(
                "sentinel_quorum_met",
                ts_list=[100.0, 101.0, -1.0],
                quorum=0.5,
                expected=100.0,
            ),
            # only 1 of 3 has a real time, quorum 0.5 not met -> negative result
            param(
                "sentinel_quorum_unmet",
                ts_list=[100.0, -1.0, -1.0],
                quorum=0.5,
                expected=-1.0,
            ),
        ]
    )
    def test_quorum_event_time(self, _name, ts_list, quorum, expected):
        self.assertEqual(checkpoint_util.quorum_event_time(ts_list, quorum), expected)

    def _policy_manager(self, **policy):
        """A CheckpointManager with save() mocked and a save policy applied."""
        tmp_dir = tempfile.mkdtemp(dir="./")
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        mgr = checkpoint_util.CheckpointManager(tmp_dir)
        defaults = dict(
            save_steps=0,
            save_epochs=0,
            ts_interval_s=0,
            ts_targets=[],
            ts_quorum=0.5,
        )
        defaults.update(policy)
        mgr.set_save_policy(**defaults)
        mgr.save = mock.MagicMock(return_value="ckpt")
        return mgr

    def test_maybe_save_step_interval(self):
        mgr = self._policy_manager(save_steps=10)
        self.assertFalse(mgr.maybe_save(5, model=None))
        self.assertTrue(mgr.maybe_save(10, model=None))
        self.assertEqual(mgr.save.call_count, 1)

    def test_maybe_save_epoch_interval(self):
        mgr = self._policy_manager(save_epochs=2)
        self.assertFalse(mgr.maybe_save(100, model=None, epoch=0))
        self.assertTrue(mgr.maybe_save(100, model=None, epoch=1))

    def test_maybe_save_dedupe_epoch_after_same_step(self):
        # regression: an epoch save right after a same-step save must not re-save
        mgr = self._policy_manager(save_steps=10, save_epochs=1)
        self.assertTrue(mgr.maybe_save(10, model=None))  # step trigger
        self.assertFalse(mgr.maybe_save(10, model=None, epoch=0))  # same step -> no-op
        self.assertEqual(mgr.save.call_count, 1)

    def test_maybe_save_final_dedupe(self):
        mgr = self._policy_manager(save_steps=10)
        self.assertTrue(mgr.maybe_save(10, model=None))
        self.assertFalse(mgr.maybe_save(10, model=None, final=True))  # already saved
        self.assertTrue(mgr.maybe_save(11, model=None, final=True))  # new step

    def test_maybe_save_timestamp_init_then_fire(self):
        mgr = self._policy_manager(ts_interval_s=3600)
        # first observed event-time only initializes the reference, no save
        self.assertFalse(mgr.maybe_save(1, model=None, data_timestamp=3599.0))
        # crossing the next Unix-epoch-aligned boundary fires
        self.assertTrue(mgr.maybe_save(2, model=None, data_timestamp=3600.0))

    def test_maybe_save_timestamp_sentinel(self):
        # -1.0 (no timestamp this step) never establishes/advances the reference
        # nor triggers a save; a real time later initializes cleanly
        mgr = self._policy_manager(ts_interval_s=3600)
        self.assertFalse(mgr.maybe_save(1, model=None, data_timestamp=-1.0))
        self.assertIsNone(mgr._last_data_ts)  # not initialized to -1.0
        self.assertFalse(mgr.maybe_save(2, model=None, data_timestamp=3599.0))
        self.assertEqual(mgr._last_data_ts, 3599.0)  # real time initializes
        self.assertTrue(mgr.maybe_save(3, model=None, data_timestamp=3600.0))

    def test_maybe_save_stamps_watermark(self):
        mgr = self._policy_manager(ts_interval_s=3600)
        state = {}
        self.assertFalse(
            mgr.maybe_save(1, model=None, dataloader_state=state, data_timestamp=3599.0)
        )
        self.assertTrue(
            mgr.maybe_save(2, model=None, dataloader_state=state, data_timestamp=3600.0)
        )
        # the watermark is stamped into the saved state, not the caller's dict
        self.assertNotIn(checkpoint_util.DATA_TS_WATERMARK, state)
        saved_state = mgr.save.call_args.args[3]
        self.assertEqual(saved_state[checkpoint_util.DATA_TS_WATERMARK], 3600.0)

    def test_maybe_save_reports_event_time_on_step_trigger(self):
        """A step-triggered save reports its event-time, with triggers off."""
        mgr = self._policy_manager(save_steps=10)
        state = {"topic:0": 5}
        self.assertTrue(
            mgr.maybe_save(
                10, model=None, dataloader_state=state, data_timestamp=3600.0
            )
        )
        saved_state = mgr.save.call_args.args[3]
        self.assertEqual(saved_state[checkpoint_util.DATA_TS_WATERMARK], 3600.0)
        self.assertEqual(mgr.save.call_args.args[5], 3600.0)
        self.assertNotIn(checkpoint_util.DATA_TS_WATERMARK, state)

    @parameterized.expand([(0,), (3600,)], name_func=parameterized_name_func)
    def test_step_save_updates_restored_watermark(self, ts_interval_s):
        mgr = checkpoint_util.CheckpointManager(self.test_dir)
        key = checkpoint_util.DATA_TS_WATERMARK
        checkpoint_util.save_dataloader_state(
            self.test_dir, {"topic:0": 5, key: 3600.0}
        )
        state = mgr.restore_dataloader_state(self.test_dir)
        mgr.set_save_policy(
            save_steps=10,
            save_epochs=0,
            ts_interval_s=ts_interval_s,
            ts_targets=[],
            ts_quorum=0.5,
        )
        state["topic:0"] = 15
        with mock.patch.object(checkpoint_util, "save_model"):
            self.assertTrue(
                mgr.maybe_save(
                    10, model=None, dataloader_state=state, data_timestamp=7200.0
                )
            )
        ckpt_dir = os.path.join(self.test_dir, "model.ckpt-10")
        self.assertEqual(self._read_meta(ckpt_dir)["data_ts"], 7200.0)
        self.assertEqual(mgr._last_data_ts, 7200.0)
        self.assertEqual(state[key], 3600.0)
        saved = checkpoint_util.restore_dataloader_state(ckpt_dir)
        self.assertEqual(saved, {"topic:0": 15, key: 7200.0})
        state["topic:0"] = 20
        self.assertFalse(
            mgr.maybe_save(
                10,
                model=None,
                dataloader_state=state,
                data_timestamp=10800.0,
                final=True,
            )
        )
        refreshed = checkpoint_util.restore_dataloader_state(ckpt_dir)
        self.assertEqual(refreshed, {"topic:0": 20, key: 7200.0})
        self.assertEqual(self._read_meta(ckpt_dir)["data_ts"], 7200.0)

    @parameterized.expand([(0,), (3600,)], name_func=parameterized_name_func)
    def test_missing_event_time_preserves_last_valid_watermark(self, ts_interval_s):
        mgr = self._policy_manager(save_steps=10, ts_interval_s=ts_interval_s)
        key = checkpoint_util.DATA_TS_WATERMARK
        checkpoint_util.save_dataloader_state(
            self.test_dir, {"topic:0": 5, key: 3600.0}
        )
        state = mgr.restore_dataloader_state(self.test_dir)
        mgr.maybe_save(10, model=None, dataloader_state=state, data_timestamp=7200.0)
        self.assertTrue(
            mgr.maybe_save(20, model=None, dataloader_state=state, data_timestamp=-1.0)
        )
        self.assertIsNone(mgr.save.call_args.args[5])
        self.assertEqual(mgr.save.call_args.args[3][key], 7200.0)
        self.assertEqual(state[key], 3600.0)

    def test_maybe_save_no_event_time_reports_none(self):
        """A source without event-times reports nothing to the marker."""
        mgr = self._policy_manager(save_steps=10)
        state = {"file:0": 5}
        self.assertTrue(
            mgr.maybe_save(10, model=None, dataloader_state=state, data_timestamp=-1.0)
        )
        saved_state = mgr.save.call_args.args[3]
        self.assertNotIn(checkpoint_util.DATA_TS_WATERMARK, saved_state)
        self.assertIsNone(mgr.save.call_args.args[5])

    def test_set_save_policy_rejects_bad_quorum_without_triggers(self):
        """The quorum is used by every save now, so it is always validated."""
        mgr = checkpoint_util.CheckpointManager(self.test_dir)
        with self.assertRaisesRegex(ValueError, "must be in"):
            mgr.set_save_policy(
                save_steps=10,
                save_epochs=0,
                ts_interval_s=0,
                ts_targets=[],
                ts_quorum=0,
            )

    def test_reconcile_event_time_single_process(self):
        # not distributed: this rank's value passes through (quorum of one); -1.0
        # (no timestamp) -> None; disabled policy -> None
        mgr = self._policy_manager(ts_interval_s=3600)
        self.assertEqual(mgr._reconcile_event_time(1717000000.0), 1717000000.0)
        self.assertIsNone(mgr._reconcile_event_time(-1.0))
        mgr_off = self._policy_manager()
        self.assertIsNone(mgr_off._reconcile_event_time(1717000000.0))

    def test_restore_seeds_watermark(self):
        mgr = self._policy_manager(ts_interval_s=3600)
        tmp_dir = tempfile.mkdtemp(dir="./")
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        checkpoint_util.save_dataloader_state(
            tmp_dir, {"topic:0": 5, checkpoint_util.DATA_TS_WATERMARK: 7200.0}
        )
        state = mgr.restore_dataloader_state(tmp_dir)
        self.assertEqual(state[checkpoint_util.DATA_TS_WATERMARK], 7200.0)
        # seeded reference: a value in the same bucket does not re-fire
        self.assertFalse(mgr.maybe_save(1, model=None, data_timestamp=7201.0))
        # crossing the next boundary fires
        self.assertTrue(mgr.maybe_save(2, model=None, data_timestamp=10800.0))


class StreamingDCPWriterTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = make_test_dir()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_streaming_writer_round_trip_single_file_and_view_trim(self):
        ckpt_dir = os.path.join(self.test_dir, "model")
        backing = torch.arange(1024 * 64, dtype=torch.float32)
        view = backing[:128].clone()
        sliced_view = backing[:128]
        state_dict = {
            "weight": torch.randn(32, 16),
            "sliced": sliced_view,
            "meta": {"step": 7, "tag": "ok"},
        }
        writer = checkpoint_util._create_streaming_writer(ckpt_dir)
        self.assertIsInstance(writer, checkpoint_util._StreamingFileSystemWriter)
        save(state_dict, checkpoint_id=ckpt_dir, storage_writer=writer, no_dist=True)

        distcp_files = [f for f in os.listdir(ckpt_dir) if f.endswith(".distcp")]
        self.assertEqual(distcp_files, ["__0_0.distcp"])
        # Trimming sliced_view must avoid writing the 256 KiB backing storage.
        distcp_size = os.path.getsize(os.path.join(ckpt_dir, distcp_files[0]))
        self.assertLess(distcp_size, 32 * 1024)

        restored = {
            "weight": torch.zeros_like(state_dict["weight"]),
            "sliced": torch.zeros_like(view),
            "meta": {"step": 0, "tag": ""},
        }
        load(restored, checkpoint_id=ckpt_dir, no_dist=True)
        torch.testing.assert_close(restored["weight"], state_dict["weight"])
        torch.testing.assert_close(restored["sliced"], view)
        self.assertEqual(restored["meta"], {"step": 7, "tag": "ok"})

    def test_streaming_writer_releases_each_tensor_before_next(self):
        ckpt_dir = os.path.join(self.test_dir, "stream_release")
        # Views into a larger tensor trigger clone() per item so every written
        # tensor is a distinct temporary CPU copy.
        backing = torch.arange(8 * 1024, dtype=torch.float32)
        state_dict = {f"t_{i}": backing[i * 64 : (i + 1) * 64] for i in range(6)}

        orig_torch_save = torch.save
        seen_refs = []
        max_live_prior = [0]

        def spy_save(obj, f, *args, **kwargs):
            if isinstance(obj, torch.Tensor):
                gc.collect()
                live_prior = sum(1 for ref in seen_refs if ref() is not None)
                max_live_prior[0] = max(max_live_prior[0], live_prior)
                seen_refs.append(weakref.ref(obj))
            return orig_torch_save(obj, f, *args, **kwargs)

        writer = checkpoint_util._create_streaming_writer(ckpt_dir)
        # Assign directly rather than mock.patch so call_args does not retain tensors.
        torch.save = spy_save
        try:
            save(
                state_dict, checkpoint_id=ckpt_dir, storage_writer=writer, no_dist=True
            )
        finally:
            torch.save = orig_torch_save

        self.assertEqual(len(seen_refs), 6)
        self.assertEqual(max_live_prior[0], 0)

    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_streaming_writer_cuda_bounded_host_memory_and_zero_shmem_leak(self):
        # Warm up CUDA/DCP one-time allocations before measuring the save delta.
        warmup_dir = os.path.join(self.test_dir, "cuda_warmup")
        save(
            {"w": torch.ones(1024, device="cuda")},
            checkpoint_id=warmup_dir,
            storage_writer=checkpoint_util._create_streaming_writer(warmup_dir),
            no_dist=True,
        )

        ckpt_dir = os.path.join(self.test_dir, "cuda_model")
        # 16 x 36 MiB = 576 MiB on GPU; >32 MiB stays above glibc's max dynamic
        # M_MMAP_THRESHOLD so freed CPU copies munmap immediately instead of
        # fragmenting the brk heap after earlier tests in the same process.
        state_dict = {
            f"t_{i}": torch.full(
                (9 * 1024 * 1024,), float(i), dtype=torch.float32, device="cuda"
            )
            for i in range(16)
        }
        torch.cuda.synchronize()

        def _proc_mem_mib():
            stats = {}
            with open("/proc/self/status", "r") as f:
                for line in f:
                    for key in ("VmRSS", "VmHWM", "RssShmem"):
                        if line.startswith(key + ":"):
                            stats[key] = int(line.split()[1]) / 1024.0
            return stats

        before = _proc_mem_mib()
        writer = checkpoint_util._create_streaming_writer(ckpt_dir)
        save(state_dict, checkpoint_id=ckpt_dir, storage_writer=writer, no_dist=True)
        gc.collect()
        after = _proc_mem_mib()

        self.assertLess(after["RssShmem"] - before["RssShmem"], 16.0)
        self.assertLess(after["VmHWM"] - before["VmHWM"], 128.0)

        restored = {k: torch.empty_like(v, device="cpu") for k, v in state_dict.items()}
        load(restored, checkpoint_id=ckpt_dir, no_dist=True)
        for k, v in state_dict.items():
            torch.testing.assert_close(restored[k], v.cpu())

    def test_chunked_save_planner_splits_large_tensors_and_round_trips(self):
        ckpt_dir = os.path.join(self.test_dir, "chunked_cpu")
        max_chunk_bytes = 1024
        state_dict = {
            "table_2d": torch.randn(100, 16),  # 6400 B -> 7 chunks
            "opt_1d": torch.arange(1024, dtype=torch.float32),  # 4096 B -> 4 chunks
            "tiny": torch.randn(4, 4),  # 64 B -> 1 chunk
            "scalar": torch.tensor(42),  # 0D -> 1 chunk
            "meta": {"step": 12},
        }

        orig_torch_save = torch.save
        seen_refs = []
        max_chunk_seen = [0]
        max_live_prior = [0]

        def spy_save(obj, f, *args, **kwargs):
            if isinstance(obj, torch.Tensor):
                max_chunk_seen[0] = max(max_chunk_seen[0], obj.nbytes)
                gc.collect()
                live_prior = sum(1 for ref in seen_refs if ref() is not None)
                max_live_prior[0] = max(max_live_prior[0], live_prior)
                seen_refs.append(weakref.ref(obj))
            return orig_torch_save(obj, f, *args, **kwargs)

        torch.save = spy_save
        try:
            save(
                state_dict,
                checkpoint_id=ckpt_dir,
                storage_writer=checkpoint_util._create_streaming_writer(ckpt_dir),
                planner=checkpoint_util._ChunkedSavePlanner(
                    max_chunk_bytes=max_chunk_bytes
                ),
                no_dist=True,
            )
        finally:
            torch.save = orig_torch_save

        self.assertEqual(
            [f for f in os.listdir(ckpt_dir) if f.endswith(".distcp")],
            ["__0_0.distcp"],
        )
        self.assertLessEqual(max_chunk_seen[0], max_chunk_bytes)
        self.assertEqual(max_live_prior[0], 0)

        meta = FileSystemReader(ckpt_dir).read_metadata().state_dict_metadata
        self.assertEqual(len(meta["table_2d"].chunks), 7)
        self.assertEqual(len(meta["opt_1d"].chunks), 4)
        self.assertEqual(len(meta["tiny"].chunks), 1)
        self.assertEqual(len(meta["scalar"].chunks), 1)

        restored = {
            "table_2d": torch.zeros_like(state_dict["table_2d"]),
            "opt_1d": torch.zeros_like(state_dict["opt_1d"]),
            "tiny": torch.zeros_like(state_dict["tiny"]),
            "scalar": torch.tensor(0),
            "meta": {"step": 0},
        }
        load(restored, checkpoint_id=ckpt_dir, no_dist=True)
        torch.testing.assert_close(restored["table_2d"], state_dict["table_2d"])
        torch.testing.assert_close(restored["opt_1d"], state_dict["opt_1d"])
        torch.testing.assert_close(restored["tiny"], state_dict["tiny"])
        torch.testing.assert_close(restored["scalar"], state_dict["scalar"])
        self.assertEqual(restored["meta"], {"step": 12})

    def test_chunked_save_planner_guards_and_defaults(self):
        from dataclasses import replace

        from torch.distributed.checkpoint.metadata import ChunkStorageMetadata

        self.assertEqual(
            checkpoint_util._DEFAULT_DCP_MAX_CHUNK_BYTES, 256 * 1024 * 1024
        )
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                checkpoint_util._ChunkedSavePlanner(max_chunk_bytes=bad)

        # Local-shape mismatch (e.g. padded local tensor) must skip splitting.
        planner = checkpoint_util._ChunkedSavePlanner(max_chunk_bytes=64)
        planner.set_up_planner({"w": torch.randn(16, 8)})
        orig_item = checkpoint_util.DefaultSavePlanner.create_local_plan(planner).items[
            0
        ]
        assert orig_item.tensor_data is not None
        mismatched = replace(
            orig_item,
            tensor_data=replace(
                orig_item.tensor_data,
                chunk=ChunkStorageMetadata(
                    offsets=torch.Size((0, 0)), sizes=torch.Size((8, 8))
                ),
            ),
        )
        self.assertEqual(planner._split_write_item(mismatched), [mismatched])

        # Single row wider than max_chunk_bytes emits 1-row chunks and round-trips.
        ckpt_dir = os.path.join(self.test_dir, "wide_row")
        wide = torch.randn(4, 64)  # 256 B/row > 64 B cap -> 4 single-row chunks
        checkpoint_util._save_dcp({"wide": wide}, ckpt_dir, max_chunk_bytes=64)
        meta = FileSystemReader(ckpt_dir).read_metadata().state_dict_metadata
        self.assertEqual(len(meta["wide"].chunks), 4)
        restored = {"wide": torch.zeros_like(wide)}
        load(restored, checkpoint_id=ckpt_dir, no_dist=True)
        torch.testing.assert_close(restored["wide"], wide)

    def test_dist_chunked_save_sharded_tensor_reshard_and_dtensor(self):
        port = misc_util.get_free_port()
        procs = []
        ctx = mp.get_context("spawn")
        for i in range(2):
            p = ctx.Process(
                target=_chunked_dist_save_restore_worker,
                args=(self.test_dir, i, 2, port),
            )
            p.start()
            procs.append(p)
        for i, p in enumerate(procs):
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker-{i} failed.")

    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_chunked_save_fbgemm_uvm_single_large_tensor_bounded_memory(self):
        from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
            ComputeDevice,
            EmbeddingLocation,
            SplitTableBatchedEmbeddingBagsCodegen,
        )

        # Warm up CUDA/DCP one-time allocations before sampling VmHWM.
        warmup_dir = os.path.join(self.test_dir, "uvm_warmup")
        save(
            {"w": torch.ones(1024, device="cuda")},
            checkpoint_id=warmup_dir,
            storage_writer=checkpoint_util._create_streaming_writer(warmup_dir),
            planner=checkpoint_util._ChunkedSavePlanner(),
            no_dist=True,
        )

        # Single 576 MiB FBGEMM UVM table split into 16 x 36 MiB chunks (>32 MiB
        # stays above glibc's max dynamic M_MMAP_THRESHOLD).
        dim = 64
        chunk_bytes = 36 * 1024 * 1024
        rows_per_chunk = chunk_bytes // (dim * 4)
        num_rows = 16 * rows_per_chunk
        emb_op: Any = SplitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (num_rows, dim, EmbeddingLocation.MANAGED, ComputeDevice.CUDA)
            ],
            device=torch.device("cuda:0"),
        )
        uvm_weight = emb_op.split_embedding_weights()[0]
        # Populate chunk-by-chunk so test setup does not allocate a 576 MiB buffer.
        for chunk_idx in range(num_rows // rows_per_chunk):
            start = chunk_idx * rows_per_chunk
            uvm_weight.narrow(0, start, rows_per_chunk).fill_(float(chunk_idx + 1))
        torch.cuda.synchronize()

        def _proc_mem_mib():
            stats = {}
            with open("/proc/self/status", "r") as f:
                for line in f:
                    for key in ("VmRSS", "VmHWM", "RssShmem"):
                        if line.startswith(key + ":"):
                            stats[key] = int(line.split()[1]) / 1024.0
            return stats

        ckpt_dir = os.path.join(self.test_dir, "uvm_model")
        before_save = _proc_mem_mib()
        save(
            {"uvm_weight": uvm_weight},
            checkpoint_id=ckpt_dir,
            storage_writer=checkpoint_util._create_streaming_writer(ckpt_dir),
            planner=checkpoint_util._ChunkedSavePlanner(max_chunk_bytes=chunk_bytes),
            no_dist=True,
        )
        torch.cuda.synchronize()
        gc.collect()
        after_save = _proc_mem_mib()

        meta = FileSystemReader(ckpt_dir).read_metadata().state_dict_metadata
        self.assertEqual(len(meta["uvm_weight"].chunks), 16)
        self.assertLess(after_save["RssShmem"] - before_save["RssShmem"], 16.0)
        self.assertLess(after_save["VmHWM"] - before_save["VmHWM"], 192.0)

        # Zero in place and verify chunked restore also stays well below 576 MiB.
        uvm_weight.zero_()
        torch.cuda.synchronize()
        gc.collect()
        before_load = _proc_mem_mib()
        load({"uvm_weight": uvm_weight}, checkpoint_id=ckpt_dir, no_dist=True)
        torch.cuda.synchronize()
        gc.collect()
        after_load = _proc_mem_mib()

        self.assertLess(after_load["VmHWM"] - before_load["VmHWM"], 192.0)
        for chunk_idx in range(num_rows // rows_per_chunk):
            start = chunk_idx * rows_per_chunk
            sub = uvm_weight.narrow(0, start, rows_per_chunk)
            self.assertTrue(
                bool(torch.all(sub == float(chunk_idx + 1)).item()),
                f"chunk {chunk_idx} mismatch",
            )


if __name__ == "__main__":
    unittest.main()
