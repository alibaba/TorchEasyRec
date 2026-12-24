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


import copy
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Dict, Optional
from unittest import mock

import numpy as np
import torch
from parameterized import parameterized
from torch import distributed as dist
from torch.utils._pytree import treespec_loads
from torchrec import JaggedTensor, KeyedJaggedTensor, KeyedTensor
from torchrec.distributed.train_pipeline.utils import Tracer
from torchrec.modules.embedding_configs import (
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.mc_embedding_modules import (
    ManagedCollisionEmbeddingBagCollection,
    ManagedCollisionEmbeddingCollection,
)
from torchrec.modules.mc_modules import (
    DistanceLFU_EvictionPolicy,
    LFU_EvictionPolicy,
    ManagedCollisionCollection,
    MCHManagedCollisionModule,
)

from tzrec.acc import utils as acc_utils
from tzrec.acc.aot_utils import _build_dynamic_shapes
from tzrec.datasets.data_parser import (
    _infer_tile_size,
    _pad_hard_search_input_tile_lengths,
)
from tzrec.datasets.utils import BASE_DATA_GROUP, Batch
from tzrec.features.feature import FgMode, create_features
from tzrec.models.deepfm import DeepFM
from tzrec.models.model import ScriptWrapper
from tzrec.models.multi_tower import MultiTower
from tzrec.models.multi_tower_din import MultiTowerDIN
from tzrec.modules.dense_embedding_collection import (
    AutoDisEmbeddingConfig,
    DenseEmbeddingCollection,
    MLPDenseEmbeddingConfig,
)
from tzrec.modules.embedding import (
    EmbeddingGroup,
    EmbeddingGroupImpl,
    _expand_hard_search_input_tile,
)
from tzrec.modules.utils import BaseModule
from tzrec.protos import (
    data_pb2,
    feature_pb2,
    loss_pb2,
    model_pb2,
    module_pb2,
    tower_pb2,
)
from tzrec.protos.models import rank_model_pb2
from tzrec.protos.pipeline_pb2 import EasyRecConfig
from tzrec.utils import (
    checkpoint_util,
    config_util,
    export_util,
    npz_util,
)
from tzrec.utils import (
    runtime as runtime_util,
)
from tzrec.utils.export_util import (
    _add_module_by_dotted_path,
    _dedup_key_files_by_realpath,
    _get_dense_embedding_leaf_module_names,
    _get_embedding_bag_configs,
    _get_sparse_embedding_tensor,
    _infer_keyed_tensor_attrs_from_module,
    _isolate_kafka_export_group,
    _prepare_single_rank_distributed_embedding_export,
    _prune_unused_param_and_buffer,
    _shrink_sparse_embedding_tables,
    build_dense_graph_module,
    create_dense_export_warmup_data,
    export_dense_model,
    export_distributed_embedding,
    finalize_dense_export,
)
from tzrec.utils.fx_util import fx_mark_keyed_tensor
from tzrec.utils.state_dict_util import init_parameters
from tzrec.utils.test_util import (
    gpu_unavailable,
    make_test_dir,
    mark_ci_scope,
    parameterized_name_func,
)

# register the mark for fx tracing from this module's call sites, as
# tzrec/modules/embedding.py does for its own
torch.fx.wrap(fx_mark_keyed_tensor)


def _restore_env(old_env):
    for key, value in old_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _dequant_quint8_rowwise_f16(values: np.ndarray, emb_dim: int) -> np.ndarray:
    q = values[:, :emb_dim].astype(np.float32)
    scale = np.ascontiguousarray(values[:, emb_dim : emb_dim + 2]).view(np.float16)
    offset = np.ascontiguousarray(values[:, emb_dim + 2 : emb_dim + 4]).view(np.float16)
    dequant = q * scale.astype(np.float32).reshape(-1, 1)
    dequant += offset.astype(np.float32).reshape(-1, 1)
    return dequant.astype(np.float16).astype(np.float32)


def _create_hard_search_export_config(hard_search=True):
    sequence = feature_pb2.SequenceFeature(
        sequence_name="click_seq",
        sequence_length=3,
        sequence_delim=";",
        sequence_pk="user:click_seq_pk",
        sequence_entity="item",
        features=[
            feature_pb2.SeqFeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="id",
                    expression="item:event_id",
                    embedding_dim=2,
                    num_buckets=8,
                )
            ),
            feature_pb2.SeqFeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="score", expression="item:event_score"
                )
            ),
        ],
    )
    if hard_search:
        sequence.hard_search_key = "item:item_id"
    return EasyRecConfig(
        train_input_path="training-input",
        data_config=data_pb2.DataConfig(fg_mode=data_pb2.FG_NONE),
        feature_configs=[
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="item_id",
                    expression="item:item_id",
                    embedding_dim=2,
                    num_buckets=8,
                    value_dim=1,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="user_id",
                    expression="user:user_id",
                    embedding_dim=2,
                    num_buckets=8,
                    value_dim=1,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="user_score", expression="user:user_score"
                )
            ),
            feature_pb2.FeatureConfig(sequence_feature=sequence),
        ],
        model_config=model_pb2.ModelConfig(
            feature_groups=[
                model_pb2.FeatureGroupConfig(
                    group_name="deep",
                    feature_names=["item_id", "user_id", "user_score"],
                    group_type=model_pb2.DEEP,
                ),
                model_pb2.FeatureGroupConfig(
                    group_name="hsk",
                    feature_names=["click_seq__id", "click_seq__score"],
                    group_type=model_pb2.SEQUENCE,
                ),
            ],
            kernel=model_pb2.PYTORCH,
        ),
    )


def _hard_search_export_inputs(lengths):
    count = sum(lengths)
    return {
        "item_id.values": torch.arange(1, len(lengths) + 1, dtype=torch.int64),
        "item_id.lengths": torch.ones(len(lengths), dtype=torch.int64),
        "user_id.values": torch.tensor([2], dtype=torch.int64),
        "user_id.lengths": torch.tensor([1], dtype=torch.int64),
        "user_score.values": torch.tensor([[0.75]]),
        "click_seq__id.values": torch.arange(count, dtype=torch.int64) % 7 + 1,
        "click_seq__id.lengths": torch.tensor(lengths, dtype=torch.int64),
        "click_seq__score.values": torch.arange(1, count + 1).float().view(-1, 1) / 2,
        "click_seq__score.lengths": torch.tensor(lengths, dtype=torch.int64),
        "batch_size": torch.tensor(len(lengths)),
    }


@mark_ci_scope("gpu")
class HardSearchExportTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self.save_dir = os.path.join(self.test_dir, "export")
        os.mkdir(self.save_dir)

    def test_hard_search_input_tile_metadata_includes_generated_fg_nodes(self):
        with mock.patch.dict(os.environ, INPUT_TILE="3", HARD_SEARCH_INPUT_TILE="1"):
            config = _create_hard_search_export_config()
            config.feature_configs.add(
                lookup_feature=feature_pb2.LookupFeature(
                    feature_name="vector",
                    map="user:shared_map",
                    key="feature:click_seq__id",
                    value_dim=2,
                )
            )
            features = create_features(list(config.feature_configs))
            export_util._write_export_metadata(
                config, features, self.save_dir, None, None
            )
            with open(os.path.join(self.save_dir, "model_acc.json")) as source:
                metadata = json.load(source)["hard_search_input_tile"]
            self.assertEqual(metadata["features"]["vector"], "click_seq")
            self.assertEqual(metadata["features"]["vector__lookup"], "click_seq")

    @parameterized.expand(
        [
            ("normal_tile2", "2", False, False),
            ("normal_tile3", "3", False, False),
            ("distributed_forces_tile3", "2", True, False),
            ("hard_search_input_tile_tile2", "2", False, True),
            ("hard_search_input_tile_tile3", "3", False, True),
            ("hard_search_input_tile_distributed", "3", True, True),
        ],
        name_func=parameterized_name_func,
    )
    def test_hard_search_input_tile_export_numerics(
        self, _name, tile, distributed, hard_search_input_tile
    ):
        if os.environ.get("TZREC_HSK_EXPORT_TEST") != self._testMethodName:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "tzrec.utils.export_util_test."
                    f"{type(self).__name__}.{self._testMethodName}",
                ],
                env=dict(os.environ, TZREC_HSK_EXPORT_TEST=self._testMethodName),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            return

        env = mock.patch.dict(
            os.environ,
            {
                "RANK": "0",
                "LOCAL_RANK": "0",
                "WORLD_SIZE": "1",
                "LOCAL_WORLD_SIZE": "1",
                "INPUT_TILE": tile,
                "HARD_SEARCH_INPUT_TILE": "1" if hard_search_input_tile else "0",
                "INPUT_TILE_3_ONLINE": "0",
                "USE_DISTRIBUTED_EMBEDDING": "1" if distributed else "0",
                "USE_RTP": "0",
                "QUANT_EMB": "0",
                "QUANT_EC_EMB": "0",
                "DIST_QUANT": "0",
                "ENABLE_AOT": "0",
                "UNIFIED_AOT": "0",
                "ENABLE_TRT": "0",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        use_dist, resolved_tile = (
            export_util.ensure_input_tile_for_distributed_embedding()
        )
        self.assertEqual(resolved_tile, "3" if distributed else tile)
        self.assertEqual(os.environ["INPUT_TILE"], tile)
        config = _create_hard_search_export_config()
        original_config = copy.deepcopy(config)
        with acc_utils.export_env_scope(
            use_distributed_embedding=use_dist,
            input_tile=resolved_tile,
        ):
            features = create_features(list(config.feature_configs))
            expected_fg = export_util.create_fg_json(features)
            name_to_feature = {feature.name: feature for feature in features}
            self.assertFalse(name_to_feature["click_seq__id"].is_user_feat)
            self.assertFalse(name_to_feature["click_seq__score"].is_user_feat)
            self.assertTrue(name_to_feature["user_id"].is_user_feat)
            self.assertTrue(name_to_feature["user_score"].is_user_feat)

            class TinyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.features = features
                    self.feature_groups = list(config.model_config.feature_groups)
                    self.embedding_group = EmbeddingGroup(
                        features, self.feature_groups, device=torch.device("cpu")
                    )
                    self.scale = torch.nn.Parameter(torch.tensor(2.0))
                    with torch.no_grad():
                        for module in self.embedding_group.modules():
                            if isinstance(module, EmbeddingBagCollection):
                                tables = module.embedding_bags.values()
                            elif isinstance(module, EmbeddingCollection):
                                tables = module.embeddings.values()
                            else:
                                continue
                            for table in tables:
                                table.weight.copy_(
                                    torch.arange(8).float().view(-1, 1)
                                    + torch.tensor([0.0, 0.25])
                                )

                def predict(self, batch):
                    grouped = self.embedding_group(batch)
                    return {
                        "score": self.scale
                        * (
                            grouped["deep"].sum(dim=1)
                            + grouped["hsk.sequence"].sum(dim=(1, 2))
                        ),
                        "lengths": grouped["hsk.sequence_length"],
                    }

            model = ScriptWrapper(TinyModel()).eval()
            checkpoint_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            fx_model = export_util.symbolic_trace(model)
            lengths_cases = ([2, 0, 1], [0], [3, 1], [0, 0])
            indices_cases = ([2, 0, 2, 1, 0], [0, 0, 0], [1, 0, 1], [1, 0, 1])

            def make_inputs(lengths, indices):
                data = _hard_search_export_inputs(lengths)
                if hard_search_input_tile:
                    data["click_seq__inverse_indices"] = torch.tensor(indices)
                    count = len(indices)
                    data["item_id.values"] = torch.arange(1, count + 1)
                    data["item_id.lengths"] = torch.ones(count, dtype=torch.int64)
                    data["batch_size"] = torch.tensor(count)
                return data

            expected_outputs = []
            for lengths, indices in zip(lengths_cases, indices_cases):
                data = make_inputs(lengths, indices)
                scores = []
                offset = 0
                for index, length in enumerate(lengths):
                    sequence_sum = sum(
                        2 * ((position % 7) + 1) + 0.25 + (position + 1) / 2
                        for position in range(offset, offset + length)
                    )
                    scores.append(
                        2 * (2 * (index + 1) + 0.25 + 4.25 + 0.75 + sequence_sum)
                    )
                    offset += length
                if hard_search_input_tile:
                    scores = [
                        scores[source] + 4 * (target - source)
                        for target, source in enumerate(indices)
                    ]
                expected = {
                    "score": torch.tensor(scores),
                    "lengths": torch.tensor(lengths)[indices]
                    if hard_search_input_tile
                    else torch.tensor(lengths),
                }
                expected_outputs.append(expected)
                self.assertEqual(data["click_seq__id.lengths"].numel(), len(lengths))
                self.assertEqual(data["user_id.lengths"].numel(), 1)
                self.assertEqual(data["user_score.values"].shape, (1, 1))
                torch.testing.assert_close(model(data), expected)
                torch.testing.assert_close(fx_model(data), expected)

            data = make_inputs(lengths_cases[0], indices_cases[0])
            batch = model._data_parser.to_batch(data, force_no_tile=True)

            class ExportDataloader:
                def __iter__(self):
                    return iter([batch])

                def get_iterator(self):
                    return iter(self)

            def restore_model(checkpoint_path, module, **kwargs):
                module.load_state_dict(
                    {name: checkpoint_state[name] for name in module.state_dict()},
                    strict=True,
                )

            def load_sparse(state_dict, **kwargs):
                with torch.no_grad():
                    for name, value in state_dict.items():
                        value.copy_(checkpoint_state[name])

            if not distributed:
                dist.init_process_group(
                    "gloo", store=dist.HashStore(), world_size=1, rank=0
                )
                self.addCleanup(dist.destroy_process_group)
            checkpoint_path = os.path.join(self.test_dir, "checkpoint")
            os.mkdir(checkpoint_path)
            with (
                mock.patch.object(
                    export_util, "create_dataloader", return_value=ExportDataloader()
                ),
                mock.patch.object(
                    checkpoint_util, "restore_model", side_effect=restore_model
                ),
                mock.patch.object(checkpoint_util, "load", side_effect=load_sparse),
            ):
                export_util.export_model(config, model, checkpoint_path, self.save_dir)

        self.assertEqual(config, original_config)
        saved_config = config_util.load_pipeline_config(
            os.path.join(self.save_dir, "pipeline.config")
        )
        self.assertEqual(saved_config, original_config)
        with open(os.path.join(self.save_dir, "fg.json")) as input_file:
            self.assertEqual(json.load(input_file), expected_fg)
        with open(os.path.join(self.save_dir, "model_acc.json")) as input_file:
            model_acc = json.load(input_file)
        self.assertEqual(model_acc["INPUT_TILE"], "3" if distributed else tile)
        self.assertEqual(
            model_acc.get("DISTRIBUTED_EMBEDDING", "0"), "1" if distributed else "0"
        )
        self.assertEqual(model_acc["SPARSE_INT64"], "1")
        scripted = torch.jit.load(
            os.path.join(self.save_dir, "scripted_model.pt"), map_location="cpu"
        )
        if hard_search_input_tile:
            self.assertEqual(
                model_acc["hard_search_input_tile"],
                {
                    "version": 1,
                    "features": {
                        "click_seq__id": "click_seq",
                        "click_seq__score": "click_seq",
                    },
                },
            )
        else:
            self.assertNotIn("hard_search_input_tile", model_acc)
        if not distributed:
            for lengths, indices, expected in zip(
                lengths_cases, indices_cases, expected_outputs
            ):
                with self.subTest(lengths=lengths):
                    torch.testing.assert_close(
                        scripted(make_inputs(lengths, indices)), expected
                    )
            if hard_search_input_tile:
                from tzrec.utils.predict_util import load_predict_model

                with mock.patch.dict(
                    os.environ, HARD_SEARCH_INPUT_TILE="0", INPUT_TILE="0"
                ):
                    offline_data = _hard_search_export_inputs([2, 0, 1])
                    for key in ("user_id.values", "user_id.lengths"):
                        offline_data[key] = offline_data[key].repeat(3)
                    offline_data["user_score.values"] = offline_data[
                        "user_score.values"
                    ].repeat(3, 1)
                    offline = ScriptWrapper(TinyModel())._data_parser.to_batch(
                        offline_data
                    )
                    self.assertNotIn(
                        "click_seq__inverse_indices", offline.additional_infos
                    )
                    predict = load_predict_model(self.save_dir, [torch.device("cpu")])
                    expected = scripted(make_inputs([2, 0, 1], [0, 1, 2]))
                    torch.testing.assert_close(
                        predict(offline, torch.tensor(1), torch.device("cpu")), expected
                    )
            return

        with open(os.path.join(self.save_dir, "dense_meta.json")) as input_file:
            dense_meta = json.load(input_file)
        self.assertEqual(
            dense_meta,
            {
                "deep__ebc": ["item_id__ebc"],
                "deep__ebc_user": ["user_id__ebc"],
                "sequence__ec": ["click_seq__id__ec", "click_seq__id__lengths"],
            },
        )
        sparse_dir = os.path.join(self.save_dir, "sparse")
        with open(os.path.join(sparse_dir, "sparse_features.json")) as input_file:
            sparse_features = json.load(input_file)
        self.assertEqual(
            set(sparse_features), {"item_id__ebc", "user_id__ebc", "click_seq__id__ec"}
        )
        with np.load(
            os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz")
        ) as output:
            weights = {
                name: torch.from_numpy(output[name].copy()) for name in output.files
            }
        training_state = {
            checkpoint_util.remap_input_tile_user_key(name): value
            for name, value in checkpoint_state.items()
        }
        for feature_name, metadata in sparse_features.items():
            table = metadata["embedding_name"]
            self.assertEqual(
                metadata["pooling"], "NONE" if feature_name.endswith("__ec") else "SUM"
            )
            self.assertFalse(metadata["use_weight"])
            torch.testing.assert_close(
                weights[table], training_state[table + ".weight"]
            )
        for lengths, indices, expected in zip(
            lengths_cases, indices_cases, expected_outputs
        ):
            with self.subTest(lengths=lengths):
                data = make_inputs(lengths, indices)
                serving_data = dict(data)
                for raw_prefix in ("item_id", "user_id", "click_seq__id"):
                    serving_data.pop(f"{raw_prefix}.values", None)
                    serving_data.pop(f"{raw_prefix}.lengths", None)
                for group_name, feature_names in dense_meta.items():
                    if group_name == "sequence__ec":
                        for feature_name in feature_names:
                            if feature_name.endswith("__lengths"):
                                name = feature_name[: -len("__lengths")]
                                serving_data[feature_name] = data[name + ".lengths"]
                            else:
                                name = feature_name[: -len("__ec")]
                                table = sparse_features[feature_name]["embedding_name"]
                                serving_data[name] = weights[table][
                                    data[name + ".values"]
                                ]
                    else:
                        serving_data[group_name] = torch.cat(
                            [
                                weights[sparse_features[name]["embedding_name"]][
                                    data[name[: -len("__ebc")] + ".values"]
                                ]
                                for name in feature_names
                            ],
                            dim=1,
                        )
                self.assertEqual(serving_data["deep__ebc_user"].shape, (1, 2))
                self.assertEqual(
                    serving_data["click_seq__id__lengths"].numel(), len(lengths)
                )
                torch.testing.assert_close(scripted(serving_data), expected)


class HardSearchInputTileDerivedExportTest(unittest.TestCase):
    @mock.patch.dict(os.environ, INPUT_TILE="3", HARD_SEARCH_INPUT_TILE="1")
    def test_passthrough_hard_search(self):
        config = _create_hard_search_export_config()
        seq = config.feature_configs[3].sequence_feature
        feature = seq.features[0].id_feature
        feature.ClearField("embedding_dim")
        feature.value_dim = 2
        derived = config.feature_configs.add().id_feature
        derived.feature_name = "derived"
        derived.expression = "feature:click_seq__id"
        derived.value_dim = 1
        derived.num_buckets = 2**63 - 1
        groups = config.model_config.feature_groups
        groups[0].feature_names[:] = ["derived"]
        groups[1].feature_names[:] = ["derived", "click_seq__id"]

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = create_features(list(config.feature_configs))
                self.feature_groups = list(groups)
                self.group = EmbeddingGroup(
                    self.features, self.feature_groups, device=torch.device("cpu")
                )

            def predict(self, batch):
                return self.group(batch)

        model = ScriptWrapper(Model()).eval()
        data = _hard_search_export_inputs([2, 1])
        ids = torch.tensor([2**53 + 1, 2**53 + 2])
        inverse = torch.tensor([1, 0, 1])
        data.update(
            {
                "derived.values": ids,
                "derived.lengths": torch.tensor([1, 1]),
                "click_seq__id.values": torch.tensor([1, 2, 3, 4]),
                "click_seq__id.key_lengths": torch.tensor([1, 2, 1]),
                "click_seq__inverse_indices": inverse,
                "item_id.values": torch.tensor([1, 2, 1]),
                "item_id.lengths": torch.ones(3, dtype=torch.int64),
                "batch_size": torch.tensor(3),
            }
        )
        scripted = torch.jit.script(export_util.symbolic_trace(model))
        result = scripted(data, torch.device("cpu"))
        torch.testing.assert_close(result["deep"], ids[inverse, None])
        torch.testing.assert_close(result["hsk.query"], result["deep"])
        self.assertEqual(result["hsk.sequence_length"].tolist(), [1, 2, 1])
        history = torch.tensor([[[1, 0], [2, 3]], [[4, 0], [0, 0]]])
        torch.testing.assert_close(result["hsk.sequence"], history[inverse])

    @parameterized.expand(
        [
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (True, False, True),
        ],
        name_func=parameterized_name_func,
    )
    def test_derived_and_independent_history(self, distributed, quantized, multivalue):
        with mock.patch.dict(
            os.environ,
            INPUT_TILE="3",
            HARD_SEARCH_INPUT_TILE="1",
            USE_RTP="0",
            ENABLE_AOT="0",
            ENABLE_TRT="0",
        ):
            config = _create_hard_search_export_config()
            if multivalue:
                config.feature_configs[3].sequence_feature.features[
                    0
                ].id_feature.value_dim = 0
            other = config.feature_configs.add()
            other.CopyFrom(config.feature_configs[3])
            other.sequence_feature.sequence_name = "other"
            other.sequence_feature.sequence_pk = "user:other"
            unused = config.feature_configs.add()
            unused.CopyFrom(config.feature_configs[3])
            unused.sequence_feature.sequence_name = "unused"
            unused.sequence_feature.sequence_pk = "user:unused"
            for sub in unused.sequence_feature.features:
                getattr(sub, sub.WhichOneof("feature")).stub_type = True
            config.feature_configs.extend(
                [
                    feature_pb2.FeatureConfig(
                        id_feature=feature_pb2.IdFeature(
                            feature_name="derived",
                            expression="feature:click_seq__id",
                            embedding_dim=2,
                            num_buckets=8,
                        )
                    ),
                    feature_pb2.FeatureConfig(
                        raw_feature=feature_pb2.RawFeature(
                            feature_name="derived_dense",
                            expression="feature:click_seq__score",
                        )
                    ),
                ]
            )
            config.model_config.feature_groups[0].feature_names.extend(
                ["derived", "derived_dense"]
            )
            other_group = config.model_config.feature_groups.add()
            other_group.CopyFrom(config.model_config.feature_groups[1])
            other_group.group_name = "other"
            other_group.feature_names[:] = ["other__id", "other__score"]
            features = create_features(list(config.feature_configs))

            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.features = features
                    self.feature_groups = list(config.model_config.feature_groups)
                    self.embedding_group = EmbeddingGroup(
                        features, self.feature_groups, device=torch.device("cpu")
                    )

                def predict(self, batch):
                    grouped = self.embedding_group(batch)
                    return {
                        name: grouped[name]
                        for name in (
                            "deep",
                            "hsk.sequence",
                            "hsk.sequence_length",
                            "other.sequence",
                            "other.sequence_length",
                        )
                    }

            model = ScriptWrapper(Model()).eval()
            if quantized:
                export_util.quantize_embeddings(
                    model,
                    dtype=torch.float16,
                    inplace=True,
                    additional_qconfig_spec_keys=[EmbeddingCollection],
                    additional_mapping={
                        EmbeddingCollection: export_util.QuantEmbeddingCollection
                    },
                )
            gm = export_util.symbolic_trace(model)
            raw = _hard_search_export_inputs([2, 0])
            raw.update(
                {
                    "batch_size": torch.tensor(4),
                    "item_id.values": torch.tensor([1, 2, 3, 4]),
                    "item_id.lengths": torch.ones(4, dtype=torch.int64),
                    "click_seq__inverse_indices": torch.tensor([1, 0, 1, 0]),
                    "other__inverse_indices": torch.tensor([0, 2, 1, 2]),
                    "other__id.values": torch.tensor([3, 4, 5]),
                    "other__id.lengths": torch.tensor([1, 2, 0]),
                    "other__score.values": torch.tensor([[1.0], [2.0], [3.0]]),
                    "other__score.lengths": torch.tensor([1, 2, 0]),
                    "derived.values": torch.tensor([1, 2]),
                    "derived.lengths": torch.tensor([2, 0]),
                    "derived_dense.values": torch.tensor([[0.7], [0.0]]),
                }
            )
            if multivalue:
                raw["click_seq__id.key_lengths"] = torch.tensor([2, 0])
                raw["other__id.key_lengths"] = torch.tensor([2, 0, 1])
            expected = model(raw)
            torch.testing.assert_close(
                expected["hsk.sequence"][0], expected["hsk.sequence"][2]
            )
            torch.testing.assert_close(
                expected["other.sequence"][1], expected["other.sequence"][3]
            )
            self.assertEqual(expected["deep"].shape[0], 4)
            torch.testing.assert_close(
                expected["deep"][:, -1], torch.tensor([0.0, 0.7, 0.0, 0.7])
            )
            torch.testing.assert_close(expected["deep"][0, -3:-1], torch.zeros(2))
            torch.testing.assert_close(
                expected["deep"][1, -3:-1], expected["deep"][3, -3:-1]
            )
            batch = model._data_parser.to_batch(raw)
            torch.testing.assert_close(batch.to_dict(), raw)
            if distributed:
                kts, jts = {}, {}
                export_util._SparseMarkCapture(gm, kts, jts).run(
                    raw, torch.device("cpu")
                )
                attrs = {}
                serving = dict(raw)
                for name, kt in kts.items():
                    attrs[name + "__keys"] = kt.keys()
                    attrs[name + "__length_per_key"] = kt.length_per_key()
                    serving[name] = (
                        kt.values()[:1] if name.endswith("_user") else kt.values()
                    )
                for name, jt in jts.items():
                    serving[name] = jt.values()
                    serving[name + "__lengths"] = jt.lengths()
                state = dict(gm.state_dict())
                gm, _ = export_util._rewrite_dense_serving_graph(
                    gm.graph, gm, attrs, torch.device("cpu")
                )
                gm.load_state_dict({name: state[name] for name in gm.state_dict()})
                raw = serving
            scripted = torch.jit.script(export_util.symbolic_trace(gm))
            torch.testing.assert_close(scripted(raw), expected)


class ExportUtilTest(unittest.TestCase):
    @mock.patch.dict(os.environ, INPUT_TILE="3")
    def test_passthrough_tile_keys(self):
        configs = _create_hard_search_export_config().feature_configs[:2]
        for config in configs:
            config.id_feature.ClearField("embedding_dim")
        features = create_features(configs)
        keys = ({"user_id.lengths"}, {"item_id.lengths"})
        self.assertEqual(
            export_util._collect_normal_export_tile_input_keys(features), keys
        )
        self.assertEqual(
            export_util._collect_dense_export_tile_input_keys(
                SimpleNamespace(features=features), {}
            ),
            keys,
        )

    def test_passthrough_sequence_axes(self):
        config = EasyRecConfig()
        data = {}
        for i, name in enumerate(["detail", "summary", "cand"]):
            seq = config.feature_configs.add().sequence_feature
            seq.sequence_name = name
            seq.sequence_length = 8
            for feat, width in (("ts", 1), ("sid", 2), ("tags", 0)):
                sub = seq.features.add().id_feature
                sub.feature_name = feat
                sub.expression = "item:" + feat
                sub.value_dim = width
                sub.num_buckets = 2**63 - 1
                if feat == "tags":
                    sub.embedding_dim = 4
            seq.features.add().raw_feature.CopyFrom(
                feature_pb2.RawFeature(
                    feature_name="vec",
                    expression="item:vec",
                    value_dim=4,
                )
            )
            prefix = name + "__"
            steps = 3 + i
            for feat in ("ts", "vec", "tags", "sid"):
                data[prefix + feat + ".lengths"] = torch.tensor([1, steps - 1])
            data[prefix + "ts.values"] = torch.arange(steps) + 1700000000
            data[prefix + "vec.values"] = torch.zeros(steps, 4)
            for feat in ("tags", "sid"):
                data[prefix + feat + ".key_lengths"] = torch.full((steps,), 2)
                data[prefix + feat + ".values"] = torch.arange(2 * steps)

        features = create_features(list(config.feature_configs))
        shapes = _build_dynamic_shapes(data, features, [])
        axes = []
        for name in ("detail", "summary", "cand"):
            prefix = name + "__"
            steps = shapes[prefix + "ts.values"][0]
            for key in ("vec.values", "tags.key_lengths", "sid.key_lengths"):
                self.assertIs(shapes[prefix + key][0], steps)
            sid_count = shapes[prefix + "sid.values"][0]
            tag_count = shapes[prefix + "tags.values"][0]
            self.assertIsNot(sid_count, steps)
            self.assertIsNot(tag_count, steps)
            self.assertIsNot(sid_count, tag_count)
            axes.append(steps)
        self.assertEqual(len(set(axes)), 3)
        save_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, save_dir, ignore_errors=True)
        export_util._write_export_metadata(
            config, features, save_dir, None, {"SPARSE_INT64": "0"}
        )
        with open(os.path.join(save_dir, "model_acc.json")) as src:
            metadata = json.load(src)
            self.assertEqual(metadata["SPARSE_INT64"], "1")
            self.assertNotIn("passthrough_features", metadata)
            self.assertEqual(
                metadata["direct_input_features"],
                [
                    name + "__" + feat
                    for name in ("detail", "summary", "cand")
                    for feat in ("ts", "sid")
                ],
            )

    @parameterized.expand(
        [("only_ids", False), ("with_lookup", True)],
        name_func=parameterized_name_func,
    )
    @mock.patch.dict(os.environ, INPUT_TILE="3", USE_DISTRIBUTED_EMBEDDING="1")
    def test_passthrough_serving_inputs(self, _, lookup):
        config = feature_pb2.FeatureConfig()
        seq = config.sequence_feature
        seq.sequence_name = "c"
        seq.sequence_length = 8
        names = ["sid", "tags"] if lookup else ["sid"]
        for name in names:
            feature = seq.features.add().id_feature
            feature.feature_name = name
            feature.expression = "item:" + name
            feature.num_buckets = 32
            feature.value_dim = 2
            if name == "tags":
                feature.embedding_dim = 4

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = create_features([config])
                self.feature_groups = [
                    model_pb2.FeatureGroupConfig(
                        group_name=k,
                        feature_names=["c__" + k],
                        group_type=model_pb2.JAGGED_SEQUENCE,
                    )
                    for k in names
                ]
                self.group = EmbeddingGroup(
                    self.features, self.feature_groups, device=torch.device("cpu")
                )

            def predict(self, batch):
                out = self.group(batch)
                return {k: out[k + ".sequence"] for k in names}

        module = ScriptWrapper(Model()).eval()
        cpu = torch.device("cpu")
        raw = {
            "batch_size": torch.tensor(1),
            "c__sid.values": torch.tensor([2, 3, 1]),
            "c__sid.key_lengths": torch.tensor([2, 0, 1]),
            "c__sid.lengths": torch.tensor([1, 2]),
        }
        if lookup:
            raw["c__tags.values"] = torch.zeros(4, dtype=torch.long)
            raw["c__tags.lengths"] = torch.tensor([1, 2])
            raw["c__tags.key_lengths"] = torch.tensor([1, 1, 2])
        expected = torch.tensor([[2, 3], [0, 0], [1, 0]])
        scripted = torch.jit.script(export_util.symbolic_trace(module))
        torch.testing.assert_close(scripted(raw, cpu)["sid"], expected)
        if lookup:
            tiled = scripted({**raw, "batch_size": torch.tensor(2)}, cpu)
            torch.testing.assert_close(
                tiled["tags"], scripted(raw, cpu)["tags"].repeat(2, 1)
            )
        dense, full, _ = build_dense_graph_module(module, raw, cpu)
        _, seq_jts = export_util._run_dense_graph_sanity_check(
            module, full, dense, raw, cpu
        )
        serving = dict(raw)
        if lookup:
            del serving["c__tags.values"]
            serving["c__tags"] = torch.ones(4, 4)
            # EC rows count IDs per example, while .lengths counts sequence steps.
            self.assertEqual(seq_jts["c__tags"].lengths().tolist(), [1, 3])
            serving["c__tags__lengths"] = seq_jts["c__tags"].lengths().int()
        result = dense(serving, cpu)
        torch.testing.assert_close(result["sid"], expected)
        if lookup:
            torch.testing.assert_close(
                result["tags"], torch.tensor([[1.0] * 4, [1.0] * 4, [2.0] * 4])
            )

    @parameterized.expand(
        [("generated_fg", False), ("supplied_fg", True)],
        name_func=parameterized_name_func,
    )
    def test_export_metadata_preserves_config_and_fg_asset(self, _name, supplied_fg):
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir, ignore_errors=True)
        save_dir = os.path.join(test_dir, "export")
        os.mkdir(save_dir)
        config = EasyRecConfig(train_input_path="training-input")
        original_feature = feature_pb2.FeatureConfig(
            id_feature=feature_pb2.IdFeature(feature_name="original")
        )
        config.feature_configs.append(original_feature)
        export_feature = feature_pb2.FeatureConfig(
            id_feature=feature_pb2.IdFeature(feature_name="exported")
        )
        assets = []
        if supplied_fg:
            asset = os.path.join(test_dir, "fg.json")
            with open(asset, "w") as output:
                json.dump({"supplied": True}, output)
            assets.append(asset)
        with (
            mock.patch.object(
                export_util, "create_feature_configs", return_value=[export_feature]
            ),
            mock.patch.object(
                export_util, "create_fg_json", return_value={"generated": True}
            ) as create_fg,
        ):
            export_util._write_export_metadata(
                config,
                [],
                save_dir,
                assets,
                {"CUSTOM_EXPORT": "enabled", "SPARSE_INT64": "0"},
            )
        self.assertEqual(list(config.feature_configs), [original_feature])
        saved_config = config_util.load_pipeline_config(
            os.path.join(save_dir, "pipeline.config")
        )
        self.assertEqual(list(saved_config.feature_configs), [export_feature])
        self.assertEqual(saved_config.train_input_path, "training-input")
        with open(os.path.join(save_dir, "fg.json")) as input_file:
            self.assertEqual(
                json.load(input_file),
                {"supplied": True} if supplied_fg else {"generated": True},
            )
        with open(os.path.join(save_dir, "model_acc.json")) as input_file:
            metadata = json.load(input_file)
            self.assertEqual(metadata["CUSTOM_EXPORT"], "enabled")
            self.assertEqual(metadata["SPARSE_INT64"], "0")
            self.assertNotIn("direct_input_features", metadata)
        self.assertEqual(create_fg.call_count, 0 if supplied_fg else 1)

    def test_weighted_sequence_needs_no_acc_metadata(self):
        save_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, save_dir, ignore_errors=True)
        config = _create_hard_search_export_config(hard_search=False)
        item = config.feature_configs[0].id_feature
        item.weighted = item.use_weight = True
        seq = config.feature_configs[-1].sequence_feature
        stub = seq.features.add().id_feature
        stub.CopyFrom(item)
        stub.feature_name = "stub"
        stub.stub_type = True
        tags = seq.features.add().id_feature
        tags.CopyFrom(item)
        tags.feature_name = "tags"

        for enabled in (True, False):
            tags.use_weight = enabled
            features = create_features(list(config.feature_configs))
            export_util._write_export_metadata(config, features, save_dir, None, None)
            with open(os.path.join(save_dir, "model_acc.json")) as src:
                metadata = json.load(src)
            self.assertNotIn("weighted_sequence_features", metadata)

    @parameterized.expand(
        [(None,), ("item",), ("app",)],
        name_func=parameterized_name_func,
    )
    def test_export_metadata_sequence_entity(self, entity):
        save_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, save_dir, ignore_errors=True)
        sequence = feature_pb2.SequenceFeature(
            sequence_name="click_seq",
            sequence_length=50,
            sequence_delim=";",
            sequence_pk="user:click_seq",
            features=[
                feature_pb2.SeqFeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="id",
                        expression="item:id",
                        num_buckets=100,
                        embedding_dim=8,
                    )
                )
            ],
        )
        if entity is not None:
            sequence.sequence_entity = entity
        config = EasyRecConfig(
            feature_configs=[feature_pb2.FeatureConfig(sequence_feature=sequence)]
        )
        features = create_features(list(config.feature_configs))
        export_util._write_export_metadata(config, features, save_dir, None, None)

        with open(os.path.join(save_dir, "fg.json")) as input_file:
            group = json.load(input_file)["features"][0]
        self.assertEqual("sequence_entity" in group, entity is not None)
        self.assertEqual(group.get("sequence_entity"), entity)
        saved_config = config_util.load_pipeline_config(
            os.path.join(save_dir, "pipeline.config")
        )
        self.assertEqual(saved_config.feature_configs[0].sequence_feature, sequence)

    def test_distributed_sparse_quant_env(self) -> None:
        old_env = {
            "DIST_QUANT": os.environ.get("DIST_QUANT"),
            "QUANT": os.environ.get("QUANT"),
            "USE_DISTRIBUTED_EMBEDDING": os.environ.get("USE_DISTRIBUTED_EMBEDDING"),
        }
        try:
            os.environ.pop("USE_DISTRIBUTED_EMBEDDING", None)
            os.environ["QUANT"] = "INT8"
            os.environ.pop("DIST_QUANT", None)
            self.assertFalse(acc_utils.is_distributed_sparse_quant())
            acc_config = acc_utils.export_acc_config()
            self.assertNotIn("DIST_QUANT", acc_config)
            self.assertNotIn("QUANT", acc_config)
            os.environ.pop("QUANT", None)

            for value in (None, "", "0", "NONE", "none"):
                if value is None:
                    os.environ.pop("DIST_QUANT", None)
                else:
                    os.environ["DIST_QUANT"] = value
                self.assertFalse(acc_utils.is_distributed_sparse_quant())
                self.assertEqual(acc_utils.distributed_sparse_quant_format(), "")
                self.assertNotIn("DIST_QUANT", acc_utils.export_acc_config())

            os.environ["DIST_QUANT"] = "INT8"
            self.assertTrue(acc_utils.is_distributed_sparse_quant())
            self.assertEqual(
                acc_utils.distributed_sparse_quant_format(), "QUint8RowwiseF16"
            )
            self.assertNotIn("DIST_QUANT", acc_utils.export_acc_config())

            os.environ["USE_DISTRIBUTED_EMBEDDING"] = "1"
            self.assertEqual(acc_utils.export_acc_config()["DIST_QUANT"], "INT8")

            os.environ["DIST_QUANT"] = "FP16"
            with self.assertRaisesRegex(ValueError, "Unsupported DIST_QUANT"):
                acc_utils.is_distributed_sparse_quant()
        finally:
            _restore_env(old_env)

    def test_dedup_key_files_by_realpath_preserves_first_physical_file(self) -> None:
        tmp = tempfile.mkdtemp(prefix="tzrec_export_dedup_key_files_")
        try:
            real_dir = os.path.join(tmp, "real")
            alias_dir = os.path.join(tmp, "alias")
            other_dir = os.path.join(tmp, "other")
            os.makedirs(real_dir)
            os.makedirs(alias_dir)
            os.makedirs(other_dir)

            key_file = os.path.join(real_dir, "table_emb_keys.rank_0.world_size_1")
            alias_file = os.path.join(alias_dir, "table_emb_keys.rank_0.world_size_1")
            other_file = os.path.join(other_dir, "table_emb_keys.rank_0.world_size_1")
            with open(key_file, "wb") as f:
                f.write(b"key")
            os.symlink(key_file, alias_file)
            with open(other_file, "wb") as f:
                f.write(b"other")

            self.assertEqual(
                _dedup_key_files_by_realpath([alias_file, key_file, other_file]),
                [alias_file, other_file],
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_distributed_embedding_export_forces_rank_zero_single_process(self) -> None:
        """Rank 0 export should be normalized to a single logical GPU."""
        old_env = {
            key: os.environ.get(key)
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
        }
        try:
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "2"
            os.environ["WORLD_SIZE"] = "4"
            os.environ["LOCAL_WORLD_SIZE"] = "4"

            self.assertTrue(_prepare_single_rank_distributed_embedding_export())
            self.assertEqual(os.environ["RANK"], "0")
            self.assertEqual(os.environ["LOCAL_RANK"], "2")
            self.assertEqual(os.environ["WORLD_SIZE"], "4")
            self.assertEqual(os.environ["LOCAL_WORLD_SIZE"], "4")
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_distributed_embedding_export_skips_nonzero_rank_before_pg_init(
        self,
    ) -> None:
        """Non-zero ranks should exit before creating a process group."""
        old_env = {
            key: os.environ.get(key)
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
        }
        try:
            os.environ["RANK"] = "1"
            os.environ["LOCAL_RANK"] = "1"
            os.environ["WORLD_SIZE"] = "2"
            os.environ["LOCAL_WORLD_SIZE"] = "2"

            with mock.patch("tzrec.utils.export_util.init_process_group") as init_pg:
                export_distributed_embedding(None, None, None, "/tmp/unused_export")
                init_pg.assert_not_called()
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_distributed_embedding_export_uses_export_overrides(self) -> None:
        features = create_features(
            [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name=name,
                        expression=f"user:{name}",
                        embedding_dim=4,
                        num_buckets=8,
                        pooling="mean",
                        weighted=weighted,
                        use_weight=weighted,
                    )
                )
                for name, weighted in (("weighted", True), ("plain", False))
            ]
        )
        table_fqn = "ebc.embedding_bags.shared_emb"
        embedding_bag_info = {
            table_fqn: EmbeddingBagConfig(
                name="shared_emb",
                embedding_dim=4,
                num_embeddings=8,
                feature_names=[feature.name for feature in features],
                pooling=PoolingType.SUM,
            )
        }

        class FakeBatch:
            sparse_features = {}

            def to(self, device):  # type: ignore[no-untyped-def]
                return self

            def to_dict(self, sparse_dtype):  # type: ignore[no-untyped-def]
                return {"x": torch.ones(1)}

        class FakeDataloader:
            dataset = SimpleNamespace(sampled_batch_size=1)

            def __iter__(self):  # type: ignore[no-untyped-def]
                return iter([FakeBatch()])

        class TinyModel(torch.nn.Module):
            def __init__(self):  # type: ignore[no-untyped-def]
                super().__init__()
                self.features = features

            def set_is_inference(self, is_inference):  # type: ignore[no-untyped-def]
                self.is_inference = is_inference

            def forward(self, data, device=None):  # type: ignore[no-untyped-def]
                return {"score": data["x"] + 1}

        tmp = tempfile.mkdtemp(prefix="tzrec_export_dist_overrides_")
        old_env = {
            key: os.environ.get(key)
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
        }
        try:
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            os.environ["LOCAL_WORLD_SIZE"] = "1"
            pipeline_config = EasyRecConfig(
                train_input_path="train_input",
                eval_input_path="eval_input",
                model_dir="model_dir",
            )
            model_acc = {"SPARSE_INT64": "1", "cand_seq_pk": "cand_seq"}
            fake_scripted = mock.Mock()

            with (
                mock.patch(
                    "tzrec.utils.export_util._get_sparse_table_to_embedding_info",
                    return_value=(embedding_bag_info, {}),
                ),
                mock.patch(
                    "tzrec.utils.export_util.create_dataloader",
                    return_value=FakeDataloader(),
                ) as create_dataloader_mock,
                mock.patch("tzrec.utils.export_util.checkpoint_util.restore_model"),
                mock.patch("tzrec.utils.export_util.init_parameters"),
                mock.patch("tzrec.utils.export_util.config_util.save_message"),
                mock.patch(
                    "tzrec.utils.export_util.create_fg_json",
                    return_value={"features": []},
                ),
                mock.patch(
                    "tzrec.utils.export_util.symbolic_trace",
                    return_value=SimpleNamespace(code="def forward(self):\n    pass\n"),
                ),
                mock.patch(
                    "tzrec.utils.export_util.torch.jit.script",
                    return_value=fake_scripted,
                ),
                mock.patch(
                    "tzrec.utils.export_util.acc_utils.export_acc_config",
                    return_value=model_acc,
                ) as export_acc_config_mock,
            ):
                export_distributed_embedding(
                    pipeline_config,
                    TinyModel(),
                    "checkpoint_dir",
                    tmp,
                    additional_export_config={"cand_seq_pk": "cand_seq"},
                    data_input_path="override_input",
                )

            create_dataloader_mock.assert_called_once()
            self.assertEqual(create_dataloader_mock.call_args.args[2], "override_input")
            export_acc_config_mock.assert_called_once_with(
                additional_export_config={"cand_seq_pk": "cand_seq"},
                hard_search_input_tile_features={},
            )
            with open(os.path.join(tmp, "model_acc.json")) as f:
                self.assertEqual(json.load(f), model_acc)
            with open(os.path.join(tmp, "sparse", "sparse_features.json")) as f:
                self.assertEqual(
                    json.load(f),
                    {
                        f"{name}__ebc": {
                            "embedding_name": table_fqn,
                            "pooling": "MEAN",
                            "use_weight": weighted,
                        }
                        for name, weighted in (("weighted", True), ("plain", False))
                    },
                )
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_distributed_embedding_export_uses_overrides_and_preserves_config(
        self,
    ) -> None:
        class FakeBatch:
            sparse_features = {}

            def to(self, device):  # type: ignore[no-untyped-def]
                return self

            def to_dict(self, sparse_dtype):  # type: ignore[no-untyped-def]
                return {"x": torch.ones(1)}

        class FakeDataloader:
            dataset = SimpleNamespace(sampled_batch_size=1)

            def __iter__(self):  # type: ignore[no-untyped-def]
                return iter([FakeBatch()])

        class TinyModel(torch.nn.Module):
            def __init__(self):  # type: ignore[no-untyped-def]
                super().__init__()
                self.features = []

            def set_is_inference(self, is_inference):  # type: ignore[no-untyped-def]
                self.is_inference = is_inference

            def forward(self, data, device=None):  # type: ignore[no-untyped-def]
                return {"score": data["x"] + 1}

        tmp = tempfile.mkdtemp(prefix="tzrec_export_dist_overrides_")
        old_env = {
            key: os.environ.get(key)
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
        }
        try:
            os.environ["RANK"] = "0"
            os.environ["LOCAL_RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            os.environ["LOCAL_WORLD_SIZE"] = "1"
            pipeline_config = EasyRecConfig(
                train_input_path="train_input",
                eval_input_path="eval_input",
                model_dir="model_dir",
            )
            dump_config = pipeline_config.train_config.delta_embedding_dump_config
            feature_store_config = dump_config.feature_store_config
            feature_store_config.region = "cn-test"
            feature_store_config.project_name = "project_a"
            feature_store_config.feature_view_name = "shared_embeddings"
            feature_store_config.version = "model_a@export_1"
            model_acc = {"SPARSE_INT64": "1", "cand_seq_pk": "cand_seq"}
            fake_scripted = mock.Mock()

            with (
                mock.patch(
                    "tzrec.utils.export_util._get_sparse_table_to_embedding_info",
                    return_value=({}, {}),
                ),
                mock.patch(
                    "tzrec.utils.export_util.create_dataloader",
                    return_value=FakeDataloader(),
                ) as create_dataloader_mock,
                mock.patch("tzrec.utils.export_util.checkpoint_util.restore_model"),
                mock.patch("tzrec.utils.export_util.init_parameters"),
                mock.patch(
                    "tzrec.utils.export_util._get_sparse_embedding_tensor",
                    return_value=({}, {}, {}, {}),
                ),
                mock.patch(
                    "tzrec.utils.export_util.create_fg_json",
                    return_value={"features": []},
                ),
                mock.patch(
                    "tzrec.utils.export_util.symbolic_trace",
                    return_value=SimpleNamespace(code="def forward(self):\n    pass\n"),
                ),
                mock.patch(
                    "tzrec.utils.export_util.torch.jit.script",
                    return_value=fake_scripted,
                ),
                mock.patch(
                    "tzrec.utils.export_util.acc_utils.export_acc_config",
                    return_value=model_acc,
                ) as export_acc_config_mock,
            ):
                export_distributed_embedding(
                    pipeline_config,
                    TinyModel(),
                    "checkpoint_dir",
                    tmp,
                    additional_export_config={"cand_seq_pk": "cand_seq"},
                    data_input_path="override_input",
                )

            create_dataloader_mock.assert_called_once()
            self.assertEqual(create_dataloader_mock.call_args.args[2], "override_input")
            export_acc_config_mock.assert_called_once_with(
                additional_export_config={"cand_seq_pk": "cand_seq"},
                hard_search_input_tile_features={},
            )
            with open(os.path.join(tmp, "model_acc.json")) as f:
                self.assertEqual(json.load(f), model_acc)
            pipeline_config_path = os.path.join(tmp, "pipeline.config")
            exported_config = config_util.load_pipeline_config(pipeline_config_path)
            exported_dump_config = (
                exported_config.train_config.delta_embedding_dump_config
            )
            exported_feature_store_config = exported_dump_config.feature_store_config
            self.assertEqual(exported_feature_store_config.project_name, "project_a")
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_distributed_embedding_export_preserves_keyed_tensor_layout(self):
        tables = [
            EmbeddingBagConfig(
                name=f"t_{name}",
                embedding_dim=dim,
                num_embeddings=4,
                feature_names=[name],
            )
            for name, dim in (("f_a", 4), ("f_b", 8), ("f_c", 4))
        ]
        user_tables = [
            EmbeddingBagConfig(
                name=f"t_{name}",
                embedding_dim=dim,
                num_embeddings=4,
                feature_names=[name],
            )
            for name, dim in (("u_a", 4), ("u_b", 8))
        ]

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = []
                self.ebc = EmbeddingBagCollection(tables, device=torch.device("cpu"))
                self.ebc_user = EmbeddingBagCollection(
                    user_tables, device=torch.device("cpu")
                )
                with torch.no_grad():
                    for i, table in enumerate(self.ebc.embedding_bags.values(), 1):
                        table.weight.fill_(i)
                    for i, table in enumerate(self.ebc_user.embedding_bags.values(), 4):
                        table.weight.fill_(i)

            def set_is_inference(self, is_inference):
                self.is_inference = is_inference

            def forward(
                self,
                data: Dict[str, torch.Tensor],
                device: Optional[torch.device] = None,
            ):
                kt = self.ebc(data["x"])
                fx_mark_keyed_tensor("grp__ebc", kt)
                raw_user = self.ebc_user(data["x_user"])
                user = KeyedTensor(
                    keys=raw_user.keys(),
                    length_per_key=raw_user.length_per_key(),
                    values=raw_user.values().tile(2, 1),
                )
                fx_mark_keyed_tensor("grp__ebc_user", user)
                grouped = KeyedTensor.regroup_as_dict(
                    [kt, user],
                    [["f_a"], ["f_b", "f_c"], ["u_a", "u_b"]],
                    ["y_a", "y_bc", "y_u"],
                )
                return {
                    name: grouped[name].sum(dim=1) for name in ("y_a", "y_bc", "y_u")
                }

        data = {
            "x": KeyedJaggedTensor.from_lengths_sync(
                keys=["f_a", "f_b", "f_c"],
                values=torch.zeros(6, dtype=torch.int64),
                lengths=torch.ones(6, dtype=torch.int64),
            ),
            "x_user": KeyedJaggedTensor.from_lengths_sync(
                keys=["u_a", "u_b"],
                values=torch.zeros(2, dtype=torch.int64),
                lengths=torch.ones(2, dtype=torch.int64),
            ),
            "batch_size": torch.tensor(2),
        }
        model = TinyModel().eval()
        expected = model(data)
        serving_data = {
            "grp__ebc": model.ebc(data["x"]).values().detach().clone(),
            "grp__ebc_user": model.ebc_user(data["x_user"]).values().detach().clone(),
            "batch_size": data["batch_size"],
        }
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        with (
            mock.patch.dict(
                os.environ,
                {
                    "RANK": "0",
                    "LOCAL_RANK": "0",
                    "WORLD_SIZE": "1",
                    "LOCAL_WORLD_SIZE": "1",
                },
            ),
            mock.patch.object(
                export_util,
                "_get_sparse_table_to_embedding_info",
                return_value=({}, {}),
            ),
            mock.patch.object(
                export_util, "create_dense_export_warmup_data", return_value=data
            ),
            mock.patch.object(
                export_util,
                "_get_sparse_embedding_tensor",
                return_value=({}, {}, {}, {}),
            ),
            mock.patch.object(checkpoint_util, "restore_model"),
        ):
            export_distributed_embedding(
                EasyRecConfig(), model, "checkpoint_dir", test_dir
            )
        with open(os.path.join(test_dir, "dense_meta.json")) as f:
            dense_meta = json.load(f)
        self.assertEqual(dense_meta["grp__ebc"], ["f_a__ebc", "f_b__ebc", "f_c__ebc"])
        self.assertEqual(dense_meta["grp__ebc_user"], ["u_a__ebc", "u_b__ebc"])
        scripted = torch.jit.load(os.path.join(test_dir, "scripted_model.pt"))
        torch.testing.assert_close(scripted(serving_data), expected)

    @parameterized.expand(
        [
            ("weighted_sum_plain_sum", "sum", "sum", True),
            ("weighted_mean_plain_sum", "mean", "sum", True),
            ("weighted_sum_plain_mean", "sum", "mean", True),
            ("weighted_mean_plain_mean", "mean", "mean", True),
            ("disabled_weight_sum", "sum", "sum", False),
            ("disabled_weight_mean", "mean", "mean", False),
        ],
        name_func=parameterized_name_func,
    )
    def test_sparse_export_shared_table_feature_semantics(
        self, name, weighted_pooling, plain_pooling, use_weight
    ) -> None:
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        with mock.patch.dict(
            os.environ,
            {"RANK": "0", "WORLD_SIZE": "1", "INPUT_TILE": "0", "DIST_QUANT": "0"},
        ):
            features = create_features(
                [
                    feature_pb2.FeatureConfig(
                        id_feature=feature_pb2.IdFeature(
                            feature_name=feature_name,
                            expression=f"user:{feature_name}",
                            embedding_dim=4,
                            num_buckets=8,
                            embedding_name="shared_emb",
                            pooling=pooling,
                            weighted=weighted,
                            use_weight=use_weight if weighted else False,
                        )
                    )
                    for feature_name, pooling, weighted in (
                        ("weighted", weighted_pooling, True),
                        ("plain", plain_pooling, False),
                    )
                ]
            )
            model = EmbeddingGroupImpl(
                features,
                [
                    model_pb2.FeatureGroupConfig(
                        group_name="deep",
                        feature_names=["weighted", "plain"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    )
                ],
                device=torch.device("cpu"),
            )
            embedding_bag_info, embedding_info = (
                export_util._get_sparse_table_to_embedding_info(model)
            )
            self.assertEqual(len(embedding_bag_info), 1)
            table_fqn, table_config = next(iter(embedding_bag_info.items()))
            self.assertEqual(
                table_config.pooling,
                PoolingType.SUM
                if use_weight
                else getattr(PoolingType, plain_pooling.upper()),
            )
            self.assertEqual(model.ebc.is_weighted(), use_weight)
            _, _, emb_meta, feat_meta = _get_sparse_embedding_tensor(
                model, test_dir, embedding_info, embedding_bag_info, features
            )

        self.assertEqual(len(emb_meta), 1)
        self.assertEqual(
            feat_meta,
            {
                "weighted__ebc": {
                    "embedding_name": table_fqn,
                    "pooling": weighted_pooling.upper(),
                    "use_weight": use_weight,
                },
                "plain__ebc": {
                    "embedding_name": table_fqn,
                    "pooling": plain_pooling.upper(),
                    "use_weight": False,
                },
            },
        )

    @parameterized.expand(
        [
            ("wide_and_deep", model_pb2.FeatureGroupType.WIDE, ""),
            ("suffixed_towers", model_pb2.FeatureGroupType.DEEP, "tower_b"),
        ],
        name_func=parameterized_name_func,
    )
    def test_sparse_export_shared_feature_across_multiple_tables(
        self, name, group_type, embedding_name_suffix
    ) -> None:
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        features = create_features(
            [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="user_id",
                        expression="user:user_id",
                        embedding_dim=4,
                        num_buckets=8,
                        pooling="mean",
                        weighted=True,
                        use_weight=True,
                    )
                )
            ]
        )
        model = EmbeddingGroupImpl(
            features,
            [
                model_pb2.FeatureGroupConfig(
                    group_name="deep",
                    feature_names=["user_id"],
                    group_type=model_pb2.FeatureGroupType.DEEP,
                ),
                model_pb2.FeatureGroupConfig(
                    group_name="other",
                    feature_names=["user_id"],
                    group_type=group_type,
                    embedding_name_suffix=embedding_name_suffix,
                ),
            ],
            device=torch.device("cpu"),
        )
        embedding_bag_info, embedding_info = (
            export_util._get_sparse_table_to_embedding_info(model)
        )
        _, _, emb_meta, feat_meta = _get_sparse_embedding_tensor(
            model, test_dir, embedding_info, embedding_bag_info, features
        )
        other_table_name = (
            "user_id_emb_wide"
            if group_type == model_pb2.FeatureGroupType.WIDE
            else f"user_id_emb_{embedding_name_suffix}"
        )
        deep_fqn = "ebc.embedding_bags.user_id_emb"
        other_fqn = f"ebc.embedding_bags.{other_table_name}"
        self.assertEqual(
            emb_meta[deep_fqn]["feat_name_impl"],
            ["user_id@user_id_emb__ebc"],
        )
        self.assertEqual(
            emb_meta[other_fqn]["feat_name_impl"],
            [f"user_id@{other_table_name}__ebc"],
        )
        self.assertEqual(
            feat_meta,
            {
                "user_id@user_id_emb__ebc": {
                    "embedding_name": deep_fqn,
                    "pooling": "MEAN",
                    "use_weight": True,
                },
                f"user_id@{other_table_name}__ebc": {
                    "embedding_name": other_fqn,
                    "pooling": "MEAN",
                    "use_weight": True,
                },
            },
        )
        with self.assertRaisesRegex(ValueError, "not found in model features"):
            _get_sparse_embedding_tensor(
                model, test_dir, embedding_info, embedding_bag_info, []
            )

    def test_sparse_export_shared_ec_feature_across_multiple_tables(self) -> None:
        test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, test_dir)
        tables = [
            EmbeddingConfig(
                name=name,
                embedding_dim=4,
                num_embeddings=8,
                feature_names=["seq_feat"],
            )
            for name in ("first_emb", "second_emb")
        ]
        model = torch.nn.Module()
        model.ec = EmbeddingCollection(tables, device=torch.device("cpu"))
        embedding_bag_info, embedding_infos = (
            export_util._get_sparse_table_to_embedding_info(model)
        )
        _, _, emb_meta, feat_meta = _get_sparse_embedding_tensor(
            model, test_dir, embedding_infos, embedding_bag_info, []
        )
        self.assertEqual(
            emb_meta["ec.embeddings.first_emb"]["feat_name_impl"],
            ["seq_feat@first_emb__ec"],
        )
        self.assertEqual(
            emb_meta["ec.embeddings.second_emb"]["feat_name_impl"],
            ["seq_feat@second_emb__ec"],
        )
        self.assertEqual(
            feat_meta,
            {
                "seq_feat@first_emb__ec": {
                    "embedding_name": "ec.embeddings.first_emb",
                    "pooling": "NONE",
                    "use_weight": False,
                },
                "seq_feat@second_emb__ec": {
                    "embedding_name": "ec.embeddings.second_emb",
                    "pooling": "NONE",
                    "use_weight": False,
                },
            },
        )

        config = feature_pb2.FeatureConfig()
        config.sequence_id_feature.CopyFrom(
            feature_pb2.IdFeature(
                feature_name="seq_feat",
                expression="user:tags",
                embedding_dim=4,
                num_buckets=8,
                value_dim=0,
                weighted=True,
                use_weight=True,
                pooling="sum",
            )
        )
        _, _, _, weighted_meta = _get_sparse_embedding_tensor(
            model,
            test_dir,
            embedding_infos,
            embedding_bag_info,
            create_features([config]),
        )
        self.assertEqual(
            weighted_meta,
            {k: dict(v, pooling="SUM", use_weight=True) for k, v in feat_meta.items()},
        )

    def test_sparse_dynamic_embedding_export_concats_training_shards(self) -> None:
        """Single-rank export must not drop multi-GPU dynamicemb checkpoint shards."""
        tmp = tempfile.mkdtemp(prefix="tzrec_export_dynemb_")
        old_rank = os.environ.get("RANK")
        old_world_size = os.environ.get("WORLD_SIZE")
        old_quant = os.environ.get("DIST_QUANT")
        try:
            ckpt_dir = os.path.join(tmp, "model.ckpt-1")
            dy_dir = os.path.join(
                ckpt_dir,
                "dynamicemb",
                "model.model.embedding_group.emb_impls.__BASE__.ebc",
            )
            os.makedirs(dy_dir)

            def write_shard(rank: int, keys: np.ndarray, values: np.ndarray) -> None:
                keys.astype(np.int64).tofile(
                    os.path.join(
                        dy_dir, f"user_id_emb_emb_keys.rank_{rank}.world_size_2"
                    )
                )
                values.astype(np.float32).tofile(
                    os.path.join(
                        dy_dir, f"user_id_emb_emb_values.rank_{rank}.world_size_2"
                    )
                )
                (keys + 100).astype(np.int64).tofile(
                    os.path.join(
                        dy_dir, f"user_id_emb_emb_scores.rank_{rank}.world_size_2"
                    )
                )

            write_shard(
                0,
                np.array([0, 2]),
                np.array([[0.0, 0.1], [2.0, 2.1]], dtype=np.float32),
            )
            write_shard(
                1,
                np.array([1, 3]),
                np.array([[1.0, 1.1], [3.0, 3.1]], dtype=np.float32),
            )

            os.environ["RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            os.environ.pop("DIST_QUANT", None)
            table_fqn = (
                "model.embedding_group.emb_impls.__BASE__.ebc."
                "embedding_bags.user_id_emb"
            )
            embedding_bag_info = {
                table_fqn: SimpleNamespace(
                    name="user_id_emb",
                    embedding_dim=2,
                    feature_names=["user_id"],
                    pooling="SUM",
                )
            }

            _, dynamic_out, emb_meta, feat_meta = _get_sparse_embedding_tensor(
                torch.nn.Module(),
                ckpt_dir,
                {},
                embedding_bag_info,
                create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="user_id", expression="user:user_id"
                            )
                        )
                    ]
                ),
            )

            output_path = os.path.join(tmp, "dynamic.npz")
            npz_util.savez_streaming(output_path, dynamic_out)
            with np.load(output_path) as output:
                np.testing.assert_array_equal(output[f"{table_fqn}.keys"], [0, 2, 1, 3])
                np.testing.assert_array_equal(
                    output[f"{table_fqn}.scores"], [100, 102, 101, 103]
                )
                np.testing.assert_allclose(
                    output[f"{table_fqn}.values"],
                    [[0.0, 0.1], [2.0, 2.1], [1.0, 1.1], [3.0, 3.1]],
                )
            self.assertEqual(emb_meta[table_fqn]["shape"], [4, 2])
            self.assertEqual(emb_meta[table_fqn]["key_name"], f"{table_fqn}.keys")
            self.assertEqual(emb_meta[table_fqn]["value_name"], f"{table_fqn}.values")
            self.assertEqual(emb_meta[table_fqn]["score_name"], f"{table_fqn}.scores")
            self.assertEqual(
                feat_meta["user_id__ebc"],
                {"embedding_name": table_fqn, "pooling": "SUM", "use_weight": False},
            )
        finally:
            if old_rank is None:
                os.environ.pop("RANK", None)
            else:
                os.environ["RANK"] = old_rank
            if old_world_size is None:
                os.environ.pop("WORLD_SIZE", None)
            else:
                os.environ["WORLD_SIZE"] = old_world_size
            if old_quant is None:
                os.environ.pop("DIST_QUANT", None)
            else:
                os.environ["DIST_QUANT"] = old_quant
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_dynamic_embedding_quant_export(self) -> None:
        tmp = tempfile.mkdtemp(prefix="tzrec_export_dynemb_quant_")
        old_env = {
            "RANK": os.environ.get("RANK"),
            "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
            "DIST_QUANT": os.environ.get("DIST_QUANT"),
        }
        try:
            ckpt_dir = os.path.join(tmp, "model.ckpt-1")
            dy_dir = os.path.join(
                ckpt_dir,
                "dynamicemb",
                "model.model.embedding_group.emb_impls.__BASE__.ebc",
            )
            os.makedirs(dy_dir)

            keys = np.array([0, 1], dtype=np.int64)
            values = np.array([[-2.0, 2.0], [-1.0, 1.0]], dtype=np.float32)
            keys.tofile(
                os.path.join(dy_dir, "user_id_emb_emb_keys.rank_0.world_size_1")
            )
            values.tofile(
                os.path.join(dy_dir, "user_id_emb_emb_values.rank_0.world_size_1")
            )
            (keys + 100).tofile(
                os.path.join(dy_dir, "user_id_emb_emb_scores.rank_0.world_size_1")
            )

            os.environ["RANK"] = "0"
            os.environ["WORLD_SIZE"] = "1"
            os.environ["DIST_QUANT"] = "INT8"
            table_fqn = (
                "model.embedding_group.emb_impls.__BASE__.ebc."
                "embedding_bags.user_id_emb"
            )
            embedding_bag_info = {
                table_fqn: SimpleNamespace(
                    name="user_id_emb",
                    embedding_dim=2,
                    feature_names=["user_id"],
                    pooling="SUM",
                )
            }

            _, dynamic_out, emb_meta, _ = _get_sparse_embedding_tensor(
                torch.nn.Module(),
                ckpt_dir,
                {},
                embedding_bag_info,
                create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="user_id", expression="user:user_id"
                            )
                        )
                    ]
                ),
            )

            output_path = os.path.join(tmp, "dynamic.npz")
            npz_util.savez_streaming(output_path, dynamic_out)
            with np.load(output_path) as output:
                np.testing.assert_array_equal(output[f"{table_fqn}.keys"], [0, 1])
                np.testing.assert_array_equal(output[f"{table_fqn}.scores"], [100, 101])
                self.assertEqual(output[f"{table_fqn}.values"].dtype, np.uint8)
                self.assertEqual(output[f"{table_fqn}.values"].shape, (2, 6))
                np.testing.assert_allclose(
                    _dequant_quint8_rowwise_f16(
                        output[f"{table_fqn}.values"], emb_dim=2
                    ),
                    values,
                    atol=5e-3,
                )
            self.assertEqual(emb_meta[table_fqn]["dtype"], "QUint8RowwiseF16")
            self.assertEqual(emb_meta[table_fqn]["shape"], [2, 2])
            self.assertEqual(emb_meta[table_fqn]["storage_shape"], [2, 6])
            self.assertEqual(emb_meta[table_fqn]["row_bytes"], 6)
            self.assertEqual(emb_meta[table_fqn]["quant"]["format"], "QUint8RowwiseF16")
            self.assertEqual(emb_meta[table_fqn]["value_name"], f"{table_fqn}.values")
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_export_converts_zch_tables_to_dynamic(self) -> None:
        """ZCH tables serve by raw id, so they export as dynamic tables."""
        invalid_raw_id = torch.iinfo(torch.int64).max

        def _make_mch(zch_size, eviction_policy):  # type: ignore[no-untyped-def]
            return MCHManagedCollisionModule(
                zch_size=zch_size,
                device=torch.device("cpu"),
                eviction_policy=eviction_policy,
                eviction_interval=2,
            )

        def _set_mch_state(mch, raw_ids, remapped_ids, metadata):  # type: ignore[no-untyped-def]
            mch._buffers["_mch_sorted_raw_ids"].copy_(torch.tensor(raw_ids))
            mch._buffers["_mch_remapped_ids_mapping"].copy_(torch.tensor(remapped_ids))
            for name, value in metadata.items():
                mch._buffers[name].copy_(torch.tensor(value))

        model = torch.nn.Module()

        user_id_config = EmbeddingBagConfig(
            name="user_id_emb",
            embedding_dim=2,
            num_embeddings=4,
            feature_names=["user_id"],
        )
        plain_config = EmbeddingBagConfig(
            name="plain_emb",
            embedding_dim=2,
            num_embeddings=2,
            feature_names=["plain_id"],
        )
        seq_config = EmbeddingConfig(
            name="seq_emb",
            embedding_dim=2,
            num_embeddings=3,
            feature_names=["click_seq__cate"],
        )

        mc_ebc_weight = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
        for path in ("mc_ebc", "mc_ebc_user"):
            mc_ebc = ManagedCollisionEmbeddingBagCollection(
                EmbeddingBagCollection([user_id_config], device=torch.device("cpu")),
                ManagedCollisionCollection(
                    {"user_id_emb": _make_mch(4, LFU_EvictionPolicy())},
                    [user_id_config],
                ),
            )
            mc_ebc._embedding_module.embedding_bags["user_id_emb"].weight.data.copy_(
                mc_ebc_weight
            )
            _set_mch_state(
                mc_ebc._managed_collision_collection._managed_collision_modules[
                    "user_id_emb"
                ],
                raw_ids=[101, 202, 303, invalid_raw_id],
                remapped_ids=[2, 0, 1, 3],
                metadata={"_mch_counts": [5, 7, 9, 0]},
            )
            _add_module_by_dotted_path(
                model, f"model.embedding_group.emb_impls.__BASE__.{path}", mc_ebc
            )

        plain_ebc = EmbeddingBagCollection([plain_config], device=torch.device("cpu"))
        plain_ebc.embedding_bags["plain_emb"].weight.data.copy_(
            torch.tensor([[7.0, 7.1], [8.0, 8.1]])
        )
        _add_module_by_dotted_path(
            model, "model.embedding_group.emb_impls.__BASE__.ebc", plain_ebc
        )

        mc_ec = ManagedCollisionEmbeddingCollection(
            EmbeddingCollection([seq_config], device=torch.device("cpu")),
            ManagedCollisionCollection(
                {"seq_emb": _make_mch(3, DistanceLFU_EvictionPolicy())}, [seq_config]
            ),
        )
        mc_ec._embedding_module.embeddings["seq_emb"].weight.data.copy_(
            torch.tensor([[4.0, 4.1], [5.0, 5.1], [6.0, 6.1]])
        )
        _set_mch_state(
            mc_ec._managed_collision_collection._managed_collision_modules["seq_emb"],
            raw_ids=[11, 22, invalid_raw_id],
            remapped_ids=[1, 0, 2],
            metadata={"_mch_counts": [3, 4, 0], "_mch_last_access_iter": [30, 40, 0]},
        )
        _add_module_by_dotted_path(
            model, "model.embedding_group.seq_emb_impls.__BASE__.mc_ec_dict.2", mc_ec
        )

        zch_ebc_fqn = (
            "model.embedding_group.emb_impls.__BASE__.mc_ebc."
            "_embedding_module.embedding_bags.user_id_emb"
        )
        zch_ebc_user_fqn = zch_ebc_fqn.replace("mc_ebc.", "mc_ebc_user.")
        plain_fqn = (
            "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.plain_emb"
        )
        zch_ec_fqn = (
            "model.embedding_group.seq_emb_impls.__BASE__.mc_ec_dict.2."
            "_embedding_module.embeddings.seq_emb"
        )

        tmp = tempfile.mkdtemp(prefix="tzrec_export_zch_")
        old_env = {"DIST_QUANT": os.environ.get("DIST_QUANT")}
        try:
            os.environ.pop("DIST_QUANT", None)
            with mock.patch.object(export_util, "logger") as m_logger:
                out, dynamic_out, emb_meta, feat_meta = _get_sparse_embedding_tensor(
                    model,
                    tmp,
                    {
                        zch_ec_fqn: SimpleNamespace(
                            name="seq_emb",
                            embedding_dim=2,
                            feature_names=["click_seq__cate"],
                        )
                    },
                    {
                        zch_ebc_fqn: SimpleNamespace(
                            name="user_id_emb",
                            embedding_dim=2,
                            feature_names=["user_id"],
                            pooling="SUM",
                        ),
                        zch_ebc_user_fqn: SimpleNamespace(
                            name="user_id_emb",
                            embedding_dim=2,
                            feature_names=["user_id"],
                            pooling="SUM",
                        ),
                        plain_fqn: SimpleNamespace(
                            name="plain_emb",
                            embedding_dim=2,
                            feature_names=["plain_id"],
                            pooling="SUM",
                        ),
                    },
                    create_features(
                        [
                            feature_pb2.FeatureConfig(
                                id_feature=feature_pb2.IdFeature(
                                    feature_name=name, expression=f"user:{name}"
                                )
                            )
                            for name in ("user_id", "plain_id")
                        ]
                    ),
                )

            self.assertEqual(sorted(out.keys()), [plain_fqn])
            np.testing.assert_array_equal(
                out[plain_fqn], np.array([[7.0, 7.1], [8.0, 8.1]], dtype=np.float32)
            )
            self.assertFalse(emb_meta[plain_fqn]["is_dynamic"])
            self.assertNotIn(zch_ebc_user_fqn, emb_meta)

            torch.testing.assert_close(
                dynamic_out[f"{zch_ebc_fqn}.keys"], torch.tensor([101, 202, 303])
            )
            np.testing.assert_array_equal(
                dynamic_out[f"{zch_ebc_fqn}.values"],
                np.array([[2.0, 2.1], [0.0, 0.1], [1.0, 1.1]], dtype=np.float32),
            )
            torch.testing.assert_close(
                dynamic_out[f"{zch_ebc_fqn}.scores"], torch.tensor([5, 7, 9])
            )
            # zch sends every id it does not hold to its reserved last row.
            np.testing.assert_array_equal(
                dynamic_out[f"{zch_ebc_fqn}.default_value"],
                np.array([[3.0, 3.1]], dtype=np.float32),
            )
            self.assertTrue(emb_meta[zch_ebc_fqn]["is_dynamic"])
            self.assertEqual(emb_meta[zch_ebc_fqn]["shape"], [3, 2])
            self.assertEqual(emb_meta[zch_ebc_fqn]["key_dtype"], "int64")
            self.assertEqual(emb_meta[zch_ebc_fqn]["score_dtype"], "int64")
            self.assertEqual(emb_meta[zch_ebc_fqn]["key_name"], f"{zch_ebc_fqn}.keys")
            self.assertEqual(
                emb_meta[zch_ebc_fqn]["value_name"], f"{zch_ebc_fqn}.values"
            )
            self.assertEqual(
                emb_meta[zch_ebc_fqn]["score_name"], f"{zch_ebc_fqn}.scores"
            )
            self.assertEqual(
                emb_meta[zch_ebc_fqn]["default_value_name"],
                f"{zch_ebc_fqn}.default_value",
            )
            self.assertEqual(
                feat_meta["user_id__ebc"],
                {
                    "embedding_name": zch_ebc_fqn,
                    "pooling": "SUM",
                    "use_weight": False,
                },
            )

            torch.testing.assert_close(
                dynamic_out[f"{zch_ec_fqn}.keys"], torch.tensor([11, 22])
            )
            np.testing.assert_array_equal(
                dynamic_out[f"{zch_ec_fqn}.values"],
                np.array([[5.0, 5.1], [4.0, 4.1]], dtype=np.float32),
            )
            # DistanceLFU keeps counts and last access iter, recency is the score.
            torch.testing.assert_close(
                dynamic_out[f"{zch_ec_fqn}.scores"], torch.tensor([30, 40])
            )
            np.testing.assert_array_equal(
                dynamic_out[f"{zch_ec_fqn}.default_value"],
                np.array([[6.0, 6.1]], dtype=np.float32),
            )
            self.assertTrue(emb_meta[zch_ec_fqn]["is_dynamic"])

            zch_logs = [
                call.args[0]
                for call in m_logger.info.call_args_list
                if "convert zch table" in call.args[0]
            ]
            self.assertEqual(
                {log.split(" to dynamic")[0] for log in zch_logs},
                {
                    f"convert zch table {zch_ebc_fqn}",
                    f"convert zch table {zch_ec_fqn}",
                },
            )
            self.assertTrue(
                any("3 of 3 ids exported" in log for log in zch_logs), zch_logs
            )
            self.assertTrue(
                any("2 of 2 ids exported" in log for log in zch_logs), zch_logs
            )
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_export_quantizes_zch_default_value(self) -> None:
        """The default row is quantized like any other row of the table."""
        weight = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
        mc_ebc_config = EmbeddingBagConfig(
            name="user_id_emb",
            embedding_dim=2,
            num_embeddings=4,
            feature_names=["user_id"],
        )
        mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection([mc_ebc_config], device=torch.device("cpu")),
            ManagedCollisionCollection(
                {
                    "user_id_emb": MCHManagedCollisionModule(
                        zch_size=4,
                        device=torch.device("cpu"),
                        eviction_policy=LFU_EvictionPolicy(),
                        eviction_interval=2,
                    )
                },
                [mc_ebc_config],
            ),
        )
        mc_ebc._embedding_module.embedding_bags["user_id_emb"].weight.data.copy_(weight)
        mch = mc_ebc._managed_collision_collection._managed_collision_modules[
            "user_id_emb"
        ]
        mch._buffers["_mch_sorted_raw_ids"].copy_(
            torch.tensor([101, 202, 303, torch.iinfo(torch.int64).max])
        )
        mch._buffers["_mch_remapped_ids_mapping"].copy_(torch.tensor([2, 0, 1, 3]))
        mch._buffers["_mch_counts"].copy_(torch.tensor([5, 7, 9, 0]))

        model = torch.nn.Module()
        _add_module_by_dotted_path(
            model, "model.embedding_group.emb_impls.__BASE__.mc_ebc", mc_ebc
        )
        table_fqn = (
            "model.embedding_group.emb_impls.__BASE__.mc_ebc."
            "_embedding_module.embedding_bags.user_id_emb"
        )

        tmp = tempfile.mkdtemp(prefix="tzrec_export_zch_quant_")
        old_env = {"DIST_QUANT": os.environ.get("DIST_QUANT")}
        try:
            os.environ["DIST_QUANT"] = "INT8"
            _, dynamic_out, emb_meta, _ = _get_sparse_embedding_tensor(
                model,
                tmp,
                {},
                {
                    table_fqn: SimpleNamespace(
                        name="user_id_emb",
                        embedding_dim=2,
                        feature_names=["user_id"],
                        pooling="SUM",
                    )
                },
                create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="user_id", expression="user:user_id"
                            )
                        )
                    ]
                ),
            )

            default_value = dynamic_out[f"{table_fqn}.default_value"]
            self.assertEqual(default_value.dtype, np.uint8)
            self.assertEqual(default_value.shape, (1, 6))
            np.testing.assert_allclose(
                _dequant_quint8_rowwise_f16(default_value, emb_dim=2),
                weight[3:].numpy(),
                atol=5e-3,
            )
            self.assertEqual(
                emb_meta[table_fqn]["default_value_name"], f"{table_fqn}.default_value"
            )
            self.assertEqual(emb_meta[table_fqn]["shape"], [3, 2])
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_export_zch_without_eviction_metadata_emits_zero_scores(
        self,
    ) -> None:
        """A zch table with no eviction metadata exports zero scores, not an error."""
        invalid_raw_id = torch.iinfo(torch.int64).max
        weight = torch.tensor([[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]])
        mc_ebc_config = EmbeddingBagConfig(
            name="user_id_emb",
            embedding_dim=2,
            num_embeddings=4,
            feature_names=["user_id"],
        )
        mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection([mc_ebc_config], device=torch.device("cpu")),
            ManagedCollisionCollection(
                {
                    "user_id_emb": MCHManagedCollisionModule(
                        zch_size=4,
                        device=torch.device("cpu"),
                        eviction_policy=LFU_EvictionPolicy(),
                        eviction_interval=2,
                    )
                },
                [mc_ebc_config],
            ),
        )
        mc_ebc._embedding_module.embedding_bags["user_id_emb"].weight.data.copy_(weight)
        mch = mc_ebc._managed_collision_collection._managed_collision_modules[
            "user_id_emb"
        ]
        mch._buffers["_mch_sorted_raw_ids"].copy_(
            torch.tensor([101, 202, 303, invalid_raw_id])
        )
        mch._buffers["_mch_remapped_ids_mapping"].copy_(torch.tensor([2, 0, 1, 3]))
        # No eviction metadata buffer: export must fall back to zero scores.
        for buffer_name in ("_mch_counts", "_mch_last_access_iter"):
            mch._buffers.pop(buffer_name, None)

        model = torch.nn.Module()
        _add_module_by_dotted_path(
            model, "model.embedding_group.emb_impls.__BASE__.mc_ebc", mc_ebc
        )
        table_fqn = (
            "model.embedding_group.emb_impls.__BASE__.mc_ebc."
            "_embedding_module.embedding_bags.user_id_emb"
        )

        tmp = tempfile.mkdtemp(prefix="tzrec_export_zch_noscore_")
        old_env = {"DIST_QUANT": os.environ.get("DIST_QUANT")}
        try:
            os.environ.pop("DIST_QUANT", None)
            _, dynamic_out, emb_meta, _ = _get_sparse_embedding_tensor(
                model,
                tmp,
                {},
                {
                    table_fqn: SimpleNamespace(
                        name="user_id_emb",
                        embedding_dim=2,
                        feature_names=["user_id"],
                        pooling="SUM",
                    )
                },
                create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="user_id", expression="user:user_id"
                            )
                        )
                    ]
                ),
            )

            torch.testing.assert_close(
                dynamic_out[f"{table_fqn}.keys"], torch.tensor([101, 202, 303])
            )
            np.testing.assert_array_equal(
                dynamic_out[f"{table_fqn}.values"],
                np.array([[2.0, 2.1], [0.0, 0.1], [1.0, 1.1]], dtype=np.float32),
            )
            torch.testing.assert_close(
                dynamic_out[f"{table_fqn}.scores"], torch.tensor([0, 0, 0])
            )
            np.testing.assert_array_equal(
                dynamic_out[f"{table_fqn}.default_value"],
                np.array([[3.0, 3.1]], dtype=np.float32),
            )
            self.assertTrue(emb_meta[table_fqn]["is_dynamic"])
            self.assertEqual(emb_meta[table_fqn]["score_dtype"], "int64")
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_export_disambiguates_ec_ebc_embedding_name_collision(
        self,
    ) -> None:
        """EC and EBC may use the same config name but hold different tensors."""

        class SparseCollisionModel(torch.nn.Module):
            def state_dict(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                return {
                    "model.embedding_group.emb_impls.__BASE__.ebc_user."
                    "embedding_bags.shared_emb.weight": torch.tensor(
                        [[9.0, 9.1], [9.2, 9.3]]
                    ),
                    "model.embedding_group.emb_impls.__BASE__.ebc."
                    "embedding_bags.shared_emb.weight": torch.tensor(
                        [[1.0, 1.1], [1.2, 1.3]]
                    ),
                    "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.2."
                    "embeddings.shared_emb.weight": torch.tensor(
                        [[2.0, 2.1], [2.2, 2.3]]
                    ),
                }

        tmp = tempfile.mkdtemp(prefix="tzrec_export_sparse_collision_")
        old_env = {"DIST_QUANT": os.environ.get("DIST_QUANT")}
        try:
            os.environ.pop("DIST_QUANT", None)
            ebc_fqn = (
                "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.shared_emb"
            )
            ebc_user_fqn = (
                "model.embedding_group.emb_impls.__BASE__.ebc_user."
                "embedding_bags.shared_emb"
            )
            ec_fqn = (
                "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.2."
                "embeddings.shared_emb"
            )
            out, dynamic_out, emb_meta, feat_meta = _get_sparse_embedding_tensor(
                SparseCollisionModel(),
                tmp,
                {
                    ec_fqn: SimpleNamespace(
                        name="shared_emb",
                        embedding_dim=2,
                        feature_names=["seq_feat"],
                    )
                },
                {
                    ebc_fqn: SimpleNamespace(
                        name="shared_emb",
                        embedding_dim=2,
                        feature_names=["id_feat"],
                        pooling="SUM",
                    ),
                    ebc_user_fqn: SimpleNamespace(
                        name="shared_emb",
                        embedding_dim=2,
                        feature_names=["user_feat"],
                        pooling="SUM",
                    ),
                },
                create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name=name, expression=f"user:{name}"
                            )
                        )
                        for name in ("id_feat", "user_feat")
                    ]
                ),
            )

            self.assertEqual(dynamic_out, {})
            self.assertNotIn("shared_emb", out)
            self.assertNotIn(ebc_user_fqn, out)
            self.assertNotIn(ebc_user_fqn, emb_meta)
            np.testing.assert_array_equal(
                out[ec_fqn],
                np.array([[2.0, 2.1], [2.2, 2.3]], dtype=np.float32),
            )
            np.testing.assert_array_equal(
                out[ebc_fqn],
                np.array([[1.0, 1.1], [1.2, 1.3]], dtype=np.float32),
            )
            self.assertEqual(emb_meta[ec_fqn]["feat_name_impl"], ["seq_feat__ec"])
            self.assertEqual(
                emb_meta[ebc_fqn]["feat_name_impl"],
                ["id_feat__ebc", "user_feat__ebc"],
            )
            self.assertEqual(
                feat_meta["seq_feat__ec"],
                {"embedding_name": ec_fqn, "pooling": "NONE", "use_weight": False},
            )
            self.assertEqual(
                feat_meta["id_feat__ebc"],
                {"embedding_name": ebc_fqn, "pooling": "SUM", "use_weight": False},
            )
            self.assertEqual(
                feat_meta["user_feat__ebc"],
                {"embedding_name": ebc_fqn, "pooling": "SUM", "use_weight": False},
            )
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_export_quantizes_ec_and_ebc_weights(self) -> None:
        class SparseCollisionModel(torch.nn.Module):
            def state_dict(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                return {
                    "model.embedding_group.emb_impls.__BASE__.ebc_user."
                    "embedding_bags.shared_emb.weight": torch.tensor(
                        [[-9.0, 9.0], [-10.0, 10.0]]
                    ),
                    "model.embedding_group.emb_impls.__BASE__.ebc."
                    "embedding_bags.shared_emb.weight": torch.tensor(
                        [[-1.0, 1.0], [-2.0, 2.0]]
                    ),
                    "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.2."
                    "embeddings.shared_emb.weight": torch.tensor(
                        [[-3.0, 3.0], [-4.0, 4.0]]
                    ),
                }

        old_env = {"DIST_QUANT": os.environ.get("DIST_QUANT")}
        tmp = tempfile.mkdtemp(prefix="tzrec_export_sparse_quant_")
        try:
            os.environ["DIST_QUANT"] = "INT8"
            ebc_fqn = (
                "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.shared_emb"
            )
            ebc_user_fqn = (
                "model.embedding_group.emb_impls.__BASE__.ebc_user."
                "embedding_bags.shared_emb"
            )
            ec_fqn = (
                "model.embedding_group.seq_emb_impls.__BASE__.ec_dict.2."
                "embeddings.shared_emb"
            )
            out, dynamic_out, emb_meta, _ = _get_sparse_embedding_tensor(
                SparseCollisionModel(),
                tmp,
                {
                    ec_fqn: SimpleNamespace(
                        name="shared_emb",
                        embedding_dim=2,
                        feature_names=["seq_feat"],
                    )
                },
                {
                    ebc_fqn: SimpleNamespace(
                        name="shared_emb",
                        embedding_dim=2,
                        feature_names=["id_feat"],
                        pooling="SUM",
                    ),
                    ebc_user_fqn: SimpleNamespace(
                        name="shared_emb",
                        embedding_dim=2,
                        feature_names=["user_feat"],
                        pooling="SUM",
                    ),
                },
                create_features(
                    [
                        feature_pb2.FeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name=name, expression=f"user:{name}"
                            )
                        )
                        for name in ("id_feat", "user_feat")
                    ]
                ),
            )

            self.assertEqual(dynamic_out, {})
            self.assertNotIn(ebc_user_fqn, out)
            self.assertNotIn(ebc_user_fqn, emb_meta)
            self.assertEqual(out[ec_fqn].dtype, np.uint8)
            self.assertEqual(out[ebc_fqn].dtype, np.uint8)
            self.assertEqual(out[ec_fqn].shape, (2, 6))
            self.assertEqual(out[ebc_fqn].shape, (2, 6))
            np.testing.assert_allclose(
                _dequant_quint8_rowwise_f16(out[ec_fqn], emb_dim=2),
                np.array([[-3.0, 3.0], [-4.0, 4.0]], dtype=np.float32),
                atol=5e-3,
            )
            np.testing.assert_allclose(
                _dequant_quint8_rowwise_f16(out[ebc_fqn], emb_dim=2),
                np.array([[-1.0, 1.0], [-2.0, 2.0]], dtype=np.float32),
                atol=5e-3,
            )
            self.assertEqual(emb_meta[ec_fqn]["dtype"], "QUint8RowwiseF16")
            self.assertEqual(emb_meta[ec_fqn]["shape"], [2, 2])
            self.assertEqual(emb_meta[ec_fqn]["storage_shape"], [2, 6])
            self.assertEqual(emb_meta[ec_fqn]["row_bytes"], 6)
            self.assertEqual(emb_meta[ebc_fqn]["dtype"], "QUint8RowwiseF16")
            self.assertEqual(emb_meta[ebc_fqn]["shape"], [2, 2])
            self.assertEqual(emb_meta[ebc_fqn]["storage_shape"], [2, 6])
            self.assertEqual(emb_meta[ebc_fqn]["row_bytes"], 6)
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sparse_quant_rejects_odd_embedding_dim(self) -> None:
        class OddDimModel(torch.nn.Module):
            def state_dict(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                return {
                    "model.embedding_group.emb_impls.__BASE__.ebc."
                    "embedding_bags.user_id_emb.weight": torch.ones(2, 3)
                }

        old_env = {"DIST_QUANT": os.environ.get("DIST_QUANT")}
        tmp = tempfile.mkdtemp(prefix="tzrec_export_sparse_quant_odd_")
        try:
            os.environ["DIST_QUANT"] = "INT8"
            with self.assertRaisesRegex(
                ValueError,
                "user_id_emb.*embedding_dim \\+ 4 = 3 \\+ 4 = 7.*"
                "change the table's embedding_dim to an even value.*"
                "DIST_QUANT=0/NONE",
            ):
                table_fqn = (
                    "model.embedding_group.emb_impls.__BASE__.ebc."
                    "embedding_bags.user_id_emb"
                )
                _get_sparse_embedding_tensor(
                    OddDimModel(),
                    tmp,
                    {},
                    {
                        table_fqn: SimpleNamespace(
                            name="user_id_emb",
                            embedding_dim=3,
                            feature_names=["user_id"],
                            pooling="SUM",
                        )
                    },
                    create_features(
                        [
                            feature_pb2.FeatureConfig(
                                id_feature=feature_pb2.IdFeature(
                                    feature_name="user_id", expression="user:user_id"
                                )
                            )
                        ]
                    ),
                )
        finally:
            _restore_env(old_env)
            shutil.rmtree(tmp, ignore_errors=True)

    def test_dense_embedding_restore_survives_fx_flatten(self) -> None:
        """AutoDis/MLP params must restore after the RTP FX flatten.

        Their split-name ``state_dict`` only round-trips if the module class
        survives tracing as a leaf; otherwise restore skips them and leaves
        uninitialized memory. See ``export_rtp_model``.
        """
        configs = [
            AutoDisEmbeddingConfig(16, 3, 0.1, 0.8, ["dense_1", "dense_2"]),
            MLPDenseEmbeddingConfig(8, ["dense_3"]),
        ]
        ec = DenseEmbeddingCollection(configs)
        # state_dict returns parameter views; clone before mutating params.
        ref_state_dict = {k: v.detach().clone() for k, v in ec.state_dict().items()}

        leaf_names = _get_dense_embedding_leaf_module_names(ec)
        self.assertEqual(len([n for n in leaf_names if n.startswith("dense_embs.")]), 2)

        # Trace + flatten as export_rtp_model does.
        tracer = Tracer(leaf_modules=leaf_names)
        graph = tracer.trace(ec)
        gm = torch.fx.GraphModule(ec, graph)
        gm.graph.eliminate_dead_code()
        gm = _prune_unused_param_and_buffer(gm)

        # Garbage-fill to mimic init_parameters, then restore from checkpoint.
        with torch.no_grad():
            for param in gm.parameters():
                param.fill_(float("nan"))
        gm.load_state_dict(ref_state_dict)

        restored = gm.state_dict()
        self.assertEqual(sorted(restored.keys()), sorted(ref_state_dict.keys()))
        for name, ref in ref_state_dict.items():
            self.assertFalse(
                torch.isnan(restored[name]).any(), f"{name} was not restored"
            )
            torch.testing.assert_close(restored[name], ref)

    def test_infer_keyed_tensor_attrs_from_module_matches_ebc(self) -> None:
        """Inferred attrs must equal the EBC's runtime KeyedTensor attrs.

        Covers merged tables (one table serving multiple features) and shared
        features (one feature across tables, which get ``@table`` suffixed
        keys), and the MC-EBC duck-typing fallback via ``_embedding_module``.
        """
        tables = [
            EmbeddingBagConfig(
                name="uid_emb",
                embedding_dim=8,
                num_embeddings=100,
                feature_names=["uid"],
            ),
            EmbeddingBagConfig(
                name="pid_emb",
                embedding_dim=4,
                num_embeddings=100,
                feature_names=["pid", "cid"],
            ),
            EmbeddingBagConfig(
                name="pid_emb_shared",
                embedding_dim=16,
                num_embeddings=100,
                feature_names=["pid"],
            ),
        ]
        ebc = EmbeddingBagCollection(tables=tables, device=torch.device("cpu"))

        attrs = _infer_keyed_tensor_attrs_from_module(ebc)
        self.assertIsNotNone(attrs)
        keys, length_per_key = attrs
        self.assertEqual(keys, ebc._embedding_names)
        self.assertEqual(length_per_key, ebc._lengths_per_embedding)
        self.assertEqual(keys, ["uid", "pid@pid_emb", "cid", "pid@pid_emb_shared"])
        self.assertEqual(length_per_key, [8, 4, 4, 16])

        mc_like = torch.nn.Module()
        mc_like._embedding_module = ebc
        self.assertEqual(
            _infer_keyed_tensor_attrs_from_module(mc_like), (keys, length_per_key)
        )

    def test_get_embedding_bag_configs_reads_private_and_nested_attrs(self) -> None:
        """Sharded modules expose configs only via private attributes.

        ``ShardedEmbeddingBagCollection`` keeps the original-order configs in
        ``_embedding_bag_configs`` without a public accessor, and sharded
        MC-EBC modules nest that holder under ``_embedding_module``.
        """
        configs = [
            EmbeddingBagConfig(
                name="t_a", embedding_dim=4, num_embeddings=10, feature_names=["f_a"]
            ),
            EmbeddingBagConfig(
                name="t_b", embedding_dim=8, num_embeddings=10, feature_names=["f_b"]
            ),
        ]

        sharded_ebc_like = SimpleNamespace(_embedding_bag_configs=configs)
        self.assertEqual(_get_embedding_bag_configs(sharded_ebc_like), configs)

        sharded_mc_ebc_like = SimpleNamespace(
            _embedding_module=SimpleNamespace(_embedding_bag_configs=configs)
        )
        self.assertEqual(_get_embedding_bag_configs(sharded_mc_ebc_like), configs)

        ebc = EmbeddingBagCollection(tables=configs, device=torch.device("cpu"))
        self.assertEqual(_get_embedding_bag_configs(ebc), configs)

        self.assertIsNone(_get_embedding_bag_configs(torch.nn.Module()))

    def test_isolate_kafka_export_group_swaps_group_id(self) -> None:
        """Isolate the export Kafka consumer from the live training group."""
        from tzrec.datasets.kafka_dataset import _parse_kafka_uri

        uri = "kafka://broker:9092/topic?group.id=training&auto.offset.reset=earliest"
        isolated = _isolate_kafka_export_group(uri)
        topic, params, _, _ = _parse_kafka_uri(isolated)
        self.assertEqual(topic, "topic")
        self.assertEqual(params["group.id"], "training__dense_export")
        self.assertEqual(params.get("auto.offset.reset"), "earliest")
        # non-kafka inputs pass through unchanged
        self.assertEqual(
            _isolate_kafka_export_group("hdfs://path/to/file"),
            "hdfs://path/to/file",
        )
        # kafka without group.id is left untouched
        self.assertEqual(
            _isolate_kafka_export_group("kafka://broker:9092/topic?foo=bar"),
            "kafka://broker:9092/topic?foo=bar",
        )

    def test_export_dense_model_cpu_end_to_end(self) -> None:
        """Warm-up, strict restore, sanity run and scripting on a real model."""
        test_dir = make_test_dir()
        try:
            feature_cfgs = [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_a", embedding_dim=16, num_buckets=100
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_b", embedding_dim=16, num_buckets=1000
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(feature_name="int_a")
                ),
            ]
            features = create_features(feature_cfgs)
            model_config = model_pb2.ModelConfig(
                feature_groups=[
                    model_pb2.FeatureGroupConfig(
                        group_name="wide",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.WIDE,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="fm",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="deep",
                        feature_names=["cat_a", "cat_b", "int_a"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                ],
                deepfm=rank_model_pb2.DeepFM(
                    deep=module_pb2.MLP(hidden_units=[8, 4]),
                    final=module_pb2.MLP(hidden_units=[2]),
                ),
                losses=[
                    loss_pb2.LossConfig(
                        binary_cross_entropy=loss_pb2.BinaryCrossEntropy()
                    )
                ],
            )

            def _build_model() -> DeepFM:
                return DeepFM(
                    model_config=model_config, features=features, labels=["label"]
                )

            def _build_wrapped_model() -> ScriptWrapper:
                model = _build_model()
                init_parameters(model, device=torch.device("cpu"))
                return ScriptWrapper(model)

            batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                    )
                },
                # First id is an out-of-range dynamicemb-style 64-bit FG hash
                # to guard the warm-up zeroing in export_dense_model:
                # without it F.embedding_bag's strict CPU range-check raises.
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["cat_a", "cat_b"],
                        values=torch.tensor([2100765614044343531, 2, 3, 4, 5, 6, 7]),
                        lengths=torch.tensor([1, 2, 1, 3]),
                    )
                },
                labels={},
            )

            pipeline_config = EasyRecConfig()
            pipeline_config.train_input_path = "unused-mocked"

            ckpt_dir = os.path.join(test_dir, "model.ckpt-0")
            export_dir = os.path.join(test_dir, "dense_export")
            dist.init_process_group(
                backend="gloo",
                store=dist.HashStore(),
                world_size=1,
                rank=0,
            )
            try:
                with (
                    mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False),
                    mock.patch(
                        "tzrec.utils.export_util.create_dataloader",
                        return_value=iter([batch]),
                    ),
                ):
                    checkpoint_util.save_model(ckpt_dir, _build_wrapped_model())
                    # pass meta embeddings to exercise in-function init_parameters
                    export_dense_model(
                        pipeline_config=pipeline_config,
                        model=ScriptWrapper(_build_model()),
                        checkpoint_path=ckpt_dir,
                        save_dir=export_dir,
                        device=torch.device("cpu"),
                    )
            finally:
                dist.destroy_process_group()

            with open(os.path.join(export_dir, "dense_meta.json")) as f:
                dense_meta = json.load(f)
            ebc_groups = {k: v for k, v in dense_meta.items() if k != "sequence__ec"}
            all_emb_names = [n for names in ebc_groups.values() for n in names]
            self.assertTrue(all_emb_names)
            for emb_name in all_emb_names:
                self.assertIn(emb_name.split("@")[0], {"cat_a", "cat_b"})
            # never bare table names (cat_a_emb / cat_b_emb): the old
            # table-name inference emitted those instead of feature names
            self.assertNotIn("cat_a_emb__ebc", all_emb_names)
            self.assertNotIn("cat_b_emb__ebc", all_emb_names)
            # cat_a/cat_b are shared by the wide and fm/deep tables, so the
            # shared-feature @table form must appear
            self.assertTrue(any("@" in n for n in all_emb_names))
            self.assertEqual(dense_meta["sequence__ec"], [])

            scripted = torch.jit.load(os.path.join(export_dir, "scripted_model.pt"))
            serving_data = dict(batch.to_dict())
            for group_name, names in ebc_groups.items():
                # wide tables use the 4-dim wide embedding, others 16
                dims = [4 if "_wide" in n else 16 for n in names]
                serving_data[group_name] = torch.rand(2, sum(dims))
            serving_data["batch_size"] = torch.tensor(2)
            predictions = scripted(serving_data)
            self.assertEqual(predictions["logits"].size(), (2,))
            self.assertEqual(predictions["probs"].size(), (2,))
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_in_process_dense_export_matches_checkpoint_export(self) -> None:
        """Build + in-memory weight load + finalize must match the checkpoint path.

        The in-process online export hot-swaps weights gathered from the live
        model into a resident dense graph instead of restoring a checkpoint;
        given the same weights, both paths must script identical predictions.
        """
        test_dir = make_test_dir()
        try:
            feature_cfgs = [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_a", embedding_dim=16, num_buckets=100
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_b", embedding_dim=16, num_buckets=1000
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(feature_name="int_a")
                ),
            ]
            features = create_features(feature_cfgs)
            model_config = model_pb2.ModelConfig(
                feature_groups=[
                    model_pb2.FeatureGroupConfig(
                        group_name="wide",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.WIDE,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="fm",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="deep",
                        feature_names=["cat_a", "cat_b", "int_a"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                ],
                deepfm=rank_model_pb2.DeepFM(
                    deep=module_pb2.MLP(hidden_units=[8, 4]),
                    final=module_pb2.MLP(hidden_units=[2]),
                ),
                losses=[
                    loss_pb2.LossConfig(
                        binary_cross_entropy=loss_pb2.BinaryCrossEntropy()
                    )
                ],
            )

            def _build_model() -> DeepFM:
                return DeepFM(
                    model_config=model_config, features=features, labels=["label"]
                )

            batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                    )
                },
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["cat_a", "cat_b"],
                        values=torch.tensor([1, 2, 3, 4, 5, 6, 7]),
                        lengths=torch.tensor([1, 2, 1, 3]),
                    )
                },
                labels={},
            )

            pipeline_config = EasyRecConfig()
            pipeline_config.train_input_path = "unused-mocked"

            device = torch.device("cpu")
            live_model = ScriptWrapper(_build_model())
            init_parameters(live_model, device=device)

            ckpt_dir = os.path.join(test_dir, "model.ckpt-0")
            ckpt_export_dir = os.path.join(test_dir, "dense_export_ckpt")
            inproc_export_dir = os.path.join(test_dir, "dense_export_inproc")
            dist.init_process_group(
                backend="gloo",
                store=dist.HashStore(),
                world_size=1,
                rank=0,
            )
            try:
                with (
                    mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False),
                    # a fresh single-batch iterator per dataloader creation
                    mock.patch(
                        "tzrec.utils.export_util.create_dataloader",
                        side_effect=lambda *args, **kwargs: iter([batch]),
                    ),
                ):
                    checkpoint_util.save_model(ckpt_dir, live_model)
                    export_dense_model(
                        pipeline_config=pipeline_config,
                        model=ScriptWrapper(_build_model()),
                        checkpoint_path=ckpt_dir,
                        save_dir=ckpt_export_dir,
                        device=device,
                    )
                    # in-process path: gather the weights from the live
                    # model's own state_dict (single process => no sharding,
                    # every source is a plain replicated tensor), load them
                    # into the resident graph and finalize.
                    warmup_data = create_dense_export_warmup_data(
                        pipeline_config, live_model, device
                    )
                    gm, full_graph, dense_graph_config = build_dense_graph_module(
                        live_model, warmup_data, device
                    )
                    live_state = live_model.state_dict()
                    snapshot = {
                        key: live_state[
                            key
                            if key in live_state
                            else checkpoint_util.remap_input_tile_user_key(
                                key, live_state
                            )
                        ]
                        .detach()
                        .cpu()
                        for key in sorted(gm.state_dict().keys())
                    }
                    gm.load_state_dict(snapshot)
                    dense_model_traced = finalize_dense_export(
                        live_model,
                        full_graph,
                        gm,
                        warmup_data,
                        device,
                        inproc_export_dir,
                        dense_graph_config,
                    )
            finally:
                dist.destroy_process_group()

            scripted_ckpt = torch.jit.load(
                os.path.join(ckpt_export_dir, "scripted_model.pt")
            )
            scripted_inproc = torch.jit.load(
                os.path.join(inproc_export_dir, "scripted_model.pt")
            )
            with open(os.path.join(ckpt_export_dir, "dense_meta.json")) as f:
                dense_meta = json.load(f)
            ebc_groups = {k: v for k, v in dense_meta.items() if k != "sequence__ec"}
            serving_data = dict(batch.to_dict())
            for group_name, names in ebc_groups.items():
                dims = [4 if "_wide" in n else 16 for n in names]
                serving_data[group_name] = torch.rand(2, sum(dims))
            serving_data["batch_size"] = torch.tensor(2)
            out_ckpt = scripted_ckpt(serving_data)
            out_inproc = scripted_inproc(serving_data)
            self.assertEqual(set(out_ckpt.keys()), set(out_inproc.keys()))
            for key in out_ckpt:
                torch.testing.assert_close(out_ckpt[key], out_inproc[key])

            # The online export traces once (captured above) and reuses the
            # traced module across versions instead of re-tracing on the worker.
            # Reusing it must not call symbolic_trace at all: a regression that
            # re-traces on the reuse path would re-open the worker-thread race
            # this PR fixes while still passing a mere output-equivalence check,
            # so patch symbolic_trace to raise under the reuse calls.
            with mock.patch(
                "tzrec.utils.export_util.symbolic_trace",
                side_effect=AssertionError("reuse path must not call symbolic_trace"),
            ):
                reuse_dir = os.path.join(test_dir, "dense_export_reuse")
                finalize_dense_export(
                    live_model,
                    full_graph,
                    gm,
                    warmup_data,
                    device,
                    reuse_dir,
                    dense_graph_config,
                    dense_model_traced=dense_model_traced,
                )
                out_reuse = torch.jit.load(
                    os.path.join(reuse_dir, "scripted_model.pt")
                )(serving_data)
                for key in out_inproc:
                    torch.testing.assert_close(out_reuse[key], out_inproc[key])

                # A weight reload into gm (whose parameters the traced module
                # shares) must be reflected by the reused traced module without
                # re-tracing, matching a fresh internal-trace finalize on the
                # same reloaded weights.
                reloaded = {
                    key: value + 1.0 if value.is_floating_point() else value
                    for key, value in gm.state_dict().items()
                }
                gm.load_state_dict(reloaded)
                reload_reuse_dir = os.path.join(test_dir, "dense_export_reload_reuse")
                finalize_dense_export(
                    live_model,
                    full_graph,
                    gm,
                    warmup_data,
                    device,
                    reload_reuse_dir,
                    dense_graph_config,
                    dense_model_traced=dense_model_traced,
                )
            # The fresh internal-trace path (no cached module) still traces.
            reload_fresh_dir = os.path.join(test_dir, "dense_export_reload_fresh")
            finalize_dense_export(
                live_model,
                full_graph,
                gm,
                warmup_data,
                device,
                reload_fresh_dir,
                dense_graph_config,
            )
            out_reload_reuse = torch.jit.load(
                os.path.join(reload_reuse_dir, "scripted_model.pt")
            )(serving_data)
            out_reload_fresh = torch.jit.load(
                os.path.join(reload_fresh_dir, "scripted_model.pt")
            )(serving_data)
            for key in out_reload_fresh:
                torch.testing.assert_close(out_reload_reuse[key], out_reload_fresh[key])
            self.assertTrue(
                any(
                    not torch.allclose(out_reload_reuse[key], out_reuse[key])
                    for key in out_reload_reuse
                ),
                "weight reload was not reflected by the reused traced module",
            )
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_shrink_sparse_embedding_tables(self) -> None:
        """EBC / EC tables and zch buffers shrink to one row in place.

        Covers plain EBC, sequence EC, and the MC-EBC wrapper whose inner
        EBC is reached through ``_embedding_module``; meta device must be
        preserved so materialization still happens later, at 1 row.
        """
        ebc_config = EmbeddingBagConfig(
            name="huge_emb",
            embedding_dim=16,
            num_embeddings=10_000_000,
            feature_names=["huge"],
        )
        ebc = EmbeddingBagCollection(tables=[ebc_config], device=torch.device("meta"))
        ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name="seq_emb",
                    embedding_dim=8,
                    num_embeddings=5_000_000,
                    feature_names=["seq_feat"],
                )
            ],
            device=torch.device("meta"),
        )
        zch_config = EmbeddingBagConfig(
            name="zch_emb",
            embedding_dim=8,
            num_embeddings=1000,
            feature_names=["zch_feat"],
        )
        mch = MCHManagedCollisionModule(
            zch_size=1000,
            device=torch.device("meta"),
            eviction_policy=LFU_EvictionPolicy(),
            eviction_interval=5,
        )
        mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(tables=[zch_config], device=torch.device("meta")),
            ManagedCollisionCollection({"zch_emb": mch}, [zch_config]),
        )
        root = torch.nn.ModuleDict({"ebc": ebc, "ec": ec, "mc_ebc": mc_ebc})

        # the zch-sized buffers shrink selects by name
        mch_buffer_names = {"_mch_sorted_raw_ids", "_mch_remapped_ids_mapping"} | {
            f"_mch_{name}" for name in mch._mch_metadata
        }
        # (1,)-shaped sentinels that a shape heuristic would mishandle:
        # _mch_slots carries the *value* zch_size - 1, _delimiter iinfo.max
        sentinel_names = ["_mch_slots", "_delimiter", "_output_segments_tensor"]
        sentinels_before = {name: mch._buffers[name] for name in sentinel_names}

        _shrink_sparse_embedding_tables(root)

        self.assertEqual(ebc.embedding_bags["huge_emb"].weight.shape, (1, 16))
        self.assertTrue(ebc.embedding_bags["huge_emb"].weight.is_meta)
        self.assertEqual(ec.embeddings["seq_emb"].weight.shape, (1, 8))
        self.assertEqual(
            mc_ebc._embedding_module.embedding_bags["zch_emb"].weight.shape,
            (1, 8),
        )
        self.assertEqual(mch._zch_size, 1)
        for name in mch_buffer_names:
            self.assertEqual(mch._buffers[name].shape[0], 1)
        # _mch_metadata caches references to the eviction buffers; without
        # a refresh it would keep pointing at the old zch-sized tensors.
        for metadata_name in mch._mch_metadata:
            self.assertIs(
                mch._mch_metadata[metadata_name],
                mch._buffers[f"_mch_{metadata_name}"],
            )
        for name in sentinel_names:
            self.assertIs(mch._buffers[name], sentinels_before[name])

    def test_shrink_sparse_embedding_tables_preserves_sentinels_at_zch_size_2(
        self,
    ) -> None:
        """zch_size=2: (1,)-shaped sentinel buffers must survive untouched.

        With zch_size=2 every (1,)-shaped buffer's shape[0] equals
        zch_size - 1, so a shape-based match would zero the sentinels
        (_mch_slots=[1], _delimiter=iinfo.max) while the name-based match
        only shrinks the zch-sized remap buffers.
        """
        zch_config = EmbeddingBagConfig(
            name="zch_emb", embedding_dim=8, num_embeddings=2, feature_names=["f"]
        )
        mch = MCHManagedCollisionModule(
            zch_size=2,
            device=torch.device("cpu"),
            eviction_policy=LFU_EvictionPolicy(),
            eviction_interval=5,
        )
        mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(tables=[zch_config], device=torch.device("cpu")),
            ManagedCollisionCollection({"zch_emb": mch}, [zch_config]),
        )

        _shrink_sparse_embedding_tables(mc_ebc)

        self.assertEqual(mch._zch_size, 1)
        self.assertEqual(mch._buffers["_mch_sorted_raw_ids"].shape[0], 1)
        self.assertEqual(mch._buffers["_mch_remapped_ids_mapping"].shape[0], 1)
        self.assertEqual(mch._buffers["_mch_slots"].item(), 1)
        self.assertEqual(
            mch._buffers["_delimiter"].item(), torch.iinfo(torch.int64).max
        )

    def test_export_dense_model_cpu_with_zch_end_to_end(self) -> None:
        """A zch (MC-EBC) model traces, prunes and scripts after shrinking.

        Locks the MCH branch of the shrink: the zeroed warm-up batch must
        trace through the MC remap, the sparse lookups and their zch buffers
        must be pruned out of the dense graph, and the sanitized module must
        script -- i.e. the MCH shrink keeps the export runnable end to end.
        """
        test_dir = make_test_dir()
        try:
            feature_cfgs = [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_zch",
                        embedding_dim=16,
                        num_buckets=10_000,
                        zch=feature_pb2.ZeroCollisionHash(
                            zch_size=1000,
                            eviction_interval=5,
                            lfu=feature_pb2.LFU_EvictionPolicy(),
                        ),
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_b", embedding_dim=16, num_buckets=100
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(feature_name="int_a")
                ),
            ]
            features = create_features(feature_cfgs)
            model_config = model_pb2.ModelConfig(
                feature_groups=[
                    model_pb2.FeatureGroupConfig(
                        group_name="wide",
                        feature_names=["cat_zch", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.WIDE,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="fm",
                        feature_names=["cat_zch", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="deep",
                        feature_names=["cat_zch", "cat_b", "int_a"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                ],
                deepfm=rank_model_pb2.DeepFM(
                    deep=module_pb2.MLP(hidden_units=[8, 4]),
                    final=module_pb2.MLP(hidden_units=[2]),
                ),
                losses=[
                    loss_pb2.LossConfig(
                        binary_cross_entropy=loss_pb2.BinaryCrossEntropy()
                    )
                ],
            )

            def _build_model() -> DeepFM:
                return DeepFM(
                    model_config=model_config, features=features, labels=["label"]
                )

            batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                    )
                },
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["cat_zch", "cat_b"],
                        values=torch.tensor([1, 2, 3, 4, 5, 6, 7]),
                        lengths=torch.tensor([1, 2, 1, 3]),
                    )
                },
                labels={},
            )
            # mirror create_dense_export_warmup_data: zero the sparse ids so
            # the shrunken tables' only valid index (0) is the one looked up.
            for kjt in batch.sparse_features.values():
                kjt.values().zero_()
            data = batch.to_dict(sparse_dtype=torch.int64)

            model = ScriptWrapper(_build_model())
            mch_modules = [
                m for m in model.modules() if isinstance(m, MCHManagedCollisionModule)
            ]
            self.assertTrue(mch_modules)
            gm, full_graph, dense_graph_config = build_dense_graph_module(
                model, data, torch.device("cpu")
            )
            # build_dense_graph_module shrank the model's zch tables in place.
            for mch_module in mch_modules:
                self.assertEqual(mch_module._zch_size, 1)
            # the sparse lookups and their zch buffers are pruned out of the
            # dense graph; no _mch_* state may survive into gm.
            self.assertTrue(gm.state_dict())
            for key in gm.state_dict():
                self.assertNotIn("_mch_", key)

            export_dir = os.path.join(test_dir, "dense_export")
            finalize_dense_export(
                model,
                full_graph,
                gm,
                data,
                torch.device("cpu"),
                export_dir,
                dense_graph_config,
            )
            scripted = torch.jit.load(os.path.join(export_dir, "scripted_model.pt"))
            with open(os.path.join(export_dir, "dense_meta.json")) as f:
                dense_meta = json.load(f)
            ebc_groups = {k: v for k, v in dense_meta.items() if k != "sequence__ec"}
            serving_data = dict(batch.to_dict())
            for group_name, names in ebc_groups.items():
                dims = [4 if "_wide" in n else 16 for n in names]
                serving_data[group_name] = torch.rand(2, sum(dims))
            serving_data["batch_size"] = torch.tensor(2)
            predictions = scripted(serving_data)
            self.assertEqual(predictions["logits"].size(), (2,))
            self.assertEqual(predictions["probs"].size(), (2,))
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_export_dense_model_cpu_materializes_only_shrunken_tables(self) -> None:
        """Sparse tables must be shrunk before any parameter materialization.

        Regression for the online dense export OOM kill: init_parameters
        materializes every meta parameter at full shape, so a dynamicemb
        table at its max_capacity row count exhausts host memory before the
        sparse pruning ever runs. Guard init_parameters and fail the moment
        a sparse table reaches it with more than one row.
        """
        test_dir = make_test_dir()
        try:
            feature_cfgs = [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_a",
                        embedding_dim=16,
                        num_buckets=1_000_000,
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_b", embedding_dim=16, num_buckets=1000
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(feature_name="int_a")
                ),
            ]
            features = create_features(feature_cfgs)
            model_config = model_pb2.ModelConfig(
                feature_groups=[
                    model_pb2.FeatureGroupConfig(
                        group_name="wide",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.WIDE,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="fm",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="deep",
                        feature_names=["cat_a", "cat_b", "int_a"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                ],
                deepfm=rank_model_pb2.DeepFM(
                    deep=module_pb2.MLP(hidden_units=[8, 4]),
                    final=module_pb2.MLP(hidden_units=[2]),
                ),
                losses=[
                    loss_pb2.LossConfig(
                        binary_cross_entropy=loss_pb2.BinaryCrossEntropy()
                    )
                ],
            )

            def _build_model() -> DeepFM:
                return DeepFM(
                    model_config=model_config, features=features, labels=["label"]
                )

            def _build_wrapped_model() -> ScriptWrapper:
                model = _build_model()
                init_parameters(model, device=torch.device("cpu"))
                return ScriptWrapper(model)

            batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                    )
                },
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["cat_a", "cat_b"],
                        values=torch.tensor([2100765614044343531, 2, 3, 4, 5, 6, 7]),
                        lengths=torch.tensor([1, 2, 1, 3]),
                    )
                },
                labels={},
            )

            pipeline_config = EasyRecConfig()
            pipeline_config.train_input_path = "unused-mocked"

            real_init_parameters = export_util.init_parameters

            def guarded_init_parameters(module, device):
                for sub in module.modules():
                    tables = None
                    if isinstance(sub, EmbeddingBagCollection):
                        tables = list(sub.embedding_bags.values())
                    elif isinstance(sub, EmbeddingCollection):
                        tables = list(sub.embeddings.values())
                    for table in tables or []:
                        self.assertEqual(
                            table.weight.shape[0],
                            1,
                            "sparse table not shrunk before materialization",
                        )
                real_init_parameters(module, device)

            ckpt_dir = os.path.join(test_dir, "model.ckpt-0")
            export_dir = os.path.join(test_dir, "dense_export")
            dist.init_process_group(
                backend="gloo",
                store=dist.HashStore(),
                world_size=1,
                rank=0,
            )
            try:
                with (
                    mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False),
                    mock.patch(
                        "tzrec.utils.export_util.create_dataloader",
                        return_value=iter([batch]),
                    ),
                    mock.patch.object(
                        export_util,
                        "init_parameters",
                        side_effect=guarded_init_parameters,
                    ),
                ):
                    checkpoint_util.save_model(ckpt_dir, _build_wrapped_model())
                    export_dense_model(
                        pipeline_config=pipeline_config,
                        model=ScriptWrapper(_build_model()),
                        checkpoint_path=ckpt_dir,
                        save_dir=export_dir,
                        device=torch.device("cpu"),
                    )
            finally:
                dist.destroy_process_group()

            self.assertTrue(
                os.path.exists(os.path.join(export_dir, "scripted_model.pt"))
            )
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)


class DistributedEmbeddingCheckpointExportTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        env = mock.patch.dict(
            os.environ,
            {
                "RANK": "0",
                "LOCAL_RANK": "0",
                "WORLD_SIZE": "1",
                "LOCAL_WORLD_SIZE": "1",
                "USE_DISTRIBUTED_EMBEDDING": "1",
                "INPUT_TILE": "0",
                "DIST_QUANT": "",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self.checkpoint_dir = os.path.join(self.test_dir, "model.ckpt-1")
        self.export_dir = os.path.join(self.test_dir, "export")
        self.pipeline_config = EasyRecConfig(
            train_input_path="training-input",
            eval_input_path="eval-input",
            model_dir=self.test_dir,
            feature_configs=[
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_a",
                        expression="item:cat_a",
                        embedding_dim=16,
                        dynamicemb=feature_pb2.DynamicEmbedding(max_capacity=2**36),
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="cat_b",
                        expression="item:cat_b",
                        embedding_dim=16,
                        num_buckets=8,
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(
                        feature_name="int_a", expression="item:int_a"
                    )
                ),
            ],
            model_config=model_pb2.ModelConfig(
                feature_groups=[
                    model_pb2.FeatureGroupConfig(
                        group_name="wide",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.WIDE,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="fm",
                        feature_names=["cat_a", "cat_b"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                    model_pb2.FeatureGroupConfig(
                        group_name="deep",
                        feature_names=["cat_a", "cat_b", "int_a"],
                        group_type=model_pb2.FeatureGroupType.DEEP,
                    ),
                ],
                deepfm=rank_model_pb2.DeepFM(
                    deep=module_pb2.MLP(hidden_units=[8, 4]),
                    final=module_pb2.MLP(hidden_units=[2]),
                ),
                losses=[
                    loss_pb2.LossConfig(
                        binary_cross_entropy=loss_pb2.BinaryCrossEntropy()
                    )
                ],
            ),
        )

    def _build_model(self, dynamic=True):
        feature_configs = copy.deepcopy(self.pipeline_config.feature_configs)
        if not dynamic:
            feature_configs[0].id_feature.ClearField("dynamicemb")
            feature_configs[0].id_feature.num_buckets = 8
        with mock.patch(
            "tzrec.utils.dynamicemb_util.build_dynamicemb_constraints",
            return_value=None,
        ):
            return ScriptWrapper(
                DeepFM(
                    model_config=self.pipeline_config.model_config,
                    features=create_features(feature_configs),
                    labels=["label"],
                )
            )

    def _write_dynamic_shards(self, table_infos):
        expected = {}
        for name, info in table_infos.items():
            if not getattr(info, "use_dynamicemb", False):
                continue
            module_name, table_name = name.rsplit(".embedding_bags.", 1)
            directory = os.path.join(
                self.checkpoint_dir, "dynamicemb", f"model.{module_name}"
            )
            os.makedirs(directory, exist_ok=True)
            keys = np.array([-7, 2**60 + 1, 0], dtype=np.int64)
            values = np.arange(3 * info.embedding_dim, dtype=np.float32).reshape(
                3, info.embedding_dim
            )
            values = values / 7 - 2
            scores = np.array([10, 11, 12], dtype=np.int64)
            for rank, shard_slice in enumerate((slice(0, 2), slice(2, 3))):
                for column, data in (
                    ("keys", keys),
                    ("values", values),
                    ("scores", scores),
                ):
                    data[shard_slice].tofile(
                        os.path.join(
                            directory,
                            f"{table_name}_emb_{column}.rank_{rank}.world_size_2",
                        )
                    )
            expected[name] = (keys, values, scores)
        return expected

    @parameterized.expand(
        [
            ("npz_only", False, "", ""),
            ("ordinary", False, "", ""),
            ("ordinary_configured", False, "", ""),
            ("ordinary_empty_dump", False, "", ""),
            ("ordinary_int8", False, "INT8", ""),
            ("zch_only", False, "", ""),
            ("mixed_zch", False, "", ""),
            ("mixed_zch_int8", False, "INT8", ""),
            ("mixed_zch_upload", True, "", ""),
            ("fp32_upload", True, "", ""),
            ("int8_upload", True, "INT8", ""),
            ("write_failure", True, "", "write"),
            ("flush_failure", True, "", "flush"),
        ],
        name_func=parameterized_name_func,
    )
    def test_export_checkpoint_without_loading_dynamic_tables(
        self, _name, upload, quant, failure
    ):
        self._check_export_without_loading_dynamic_tables(_name, upload, quant, failure)

    @mark_ci_scope("gpu")
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_export_checkpoint_with_cuda_dense_graph(self):
        self._check_export_without_loading_dynamic_tables(
            "cuda", True, "", "", kernel=model_pb2.TRITON
        )

    def _check_export_without_loading_dynamic_tables(
        self, case_name, upload, quant, failure, kernel=model_pb2.PYTORCH
    ):
        os.environ["DIST_QUANT"] = quant
        self.pipeline_config.model_config.kernel = kernel
        has_dynamic_tables = (
            not case_name.startswith("ordinary") and case_name != "zch_only"
        )
        if not has_dynamic_tables:
            feature = self.pipeline_config.feature_configs[0].id_feature
            feature.ClearField("dynamicemb")
            feature.num_buckets = 8
        if case_name in (
            "mixed_zch",
            "mixed_zch_int8",
            "mixed_zch_upload",
            "zch_only",
        ):
            self.pipeline_config.feature_configs[1].id_feature.zch.CopyFrom(
                feature_pb2.ZeroCollisionHash(
                    zch_size=8,
                    eviction_interval=5,
                    lfu=feature_pb2.LFU_EvictionPolicy(),
                )
            )
        model = self._build_model()
        table_infos, _ = export_util._get_sparse_table_to_embedding_info(model)
        dynamic_names = {
            name
            for name, info in table_infos.items()
            if getattr(info, "use_dynamicemb", False)
        }
        self.assertEqual(bool(dynamic_names), has_dynamic_tables)
        for name in dynamic_names:
            weight = model.state_dict()[f"{name}.weight"]
            self.assertTrue(weight.is_meta)
            self.assertEqual(weight.shape[0], 2**36)

        expected_dynamic = self._write_dynamic_shards(table_infos)
        checkpoint_model = self._build_model(dynamic=False)
        init_parameters(checkpoint_model, torch.device("cpu"))
        expected_defaults = {}
        for name, mch in export_util._get_zch_export_tables(
            checkpoint_model,
            {name: info.embedding_dim for name, info in table_infos.items()},
        ).items():
            mch._buffers["_mch_sorted_raw_ids"].copy_(
                torch.tensor(
                    [31]
                    + [torch.iinfo(torch.int64).max] * 3
                    + [11]
                    + [torch.iinfo(torch.int64).max] * 3
                )
            )
            mch._buffers["_mch_remapped_ids_mapping"].copy_(
                torch.tensor([0, 2, 3, 4, 1, 5, 6, 7])
            )
            mch._buffers["_mch_counts"].copy_(torch.tensor([6, 0, 0, 0, 4, 0, 0, 0]))
            weight = checkpoint_model.state_dict()[f"{name}.weight"].numpy()
            expected_dynamic[name] = (
                np.array([11, 31], dtype=np.int64),
                weight[[1, 0]],
                np.array([4, 6], dtype=np.int64),
            )
            expected_defaults[name] = weight[-1:]
        checkpoint_state = checkpoint_model.state_dict()
        dist.init_process_group("gloo", store=dist.HashStore(), world_size=1, rank=0)
        self.addCleanup(dist.destroy_process_group)
        with mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False):
            checkpoint_util.save_model(self.checkpoint_dir, checkpoint_model)

        if case_name == "ordinary_empty_dump":
            os.makedirs(os.path.join(self.checkpoint_dir, "dynamicemb"))
        settings = self.pipeline_config.export_config.dynamic_embedding
        if case_name == "ordinary_configured":
            settings.read_chunk_size_mb = 1
        if upload:
            settings.read_chunk_size_mb = 1
            settings.upload_max_in_flight_batches = 2
            settings.feature_store_config.region = "cn-beijing"
            settings.feature_store_config.project_name = "test_project"
            settings.feature_store_config.feature_view_name = "test_embeddings"
            settings.feature_store_config.version = "full_test_1"
        batch = Batch(
            dense_features={
                BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                    keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                )
            },
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["cat_a", "cat_b"],
                    values=torch.tensor([2**60 + 1, -7, 3, 4]),
                    lengths=torch.tensor([1, 1, 1, 1]),
                )
            },
            labels={},
        )
        asset = os.path.join(self.test_dir, "fg.json")
        with open(asset, "w") as output:
            json.dump({"custom_asset": True}, output)
        uploaded = {}

        def capture_upload(name, keys, values):
            if failure == "write":
                raise RuntimeError("upload failed")
            uploaded.setdefault(name, []).append((keys.copy(), values.copy()))

        uploader = mock.Mock()
        uploader.write.side_effect = capture_upload
        if failure == "flush":
            uploader.close.side_effect = [RuntimeError("upload failed"), None]

        real_init = export_util.init_parameters
        real_empty_like = torch.empty_like
        real_dense_export = export_util.export_dense_model

        def guarded_dense_export(*args, **kwargs):
            self.assertTrue(
                os.path.exists(
                    os.path.join(
                        self.export_dir, "sparse", "sparse_embeddings-00-of-01.npz"
                    )
                )
            )
            uploader.start.assert_not_called()
            real_dense_export(*args, **kwargs)

        def start_upload(*args, **kwargs):
            self.assertTrue(
                os.path.exists(os.path.join(self.export_dir, "scripted_model.pt"))
            )

        uploader.start.side_effect = start_upload

        def guarded_init(module, device):
            self.assertEqual(
                device,
                torch.device("cpu" if kernel == model_pb2.PYTORCH else "cuda:0"),
            )
            for submodule in module.modules():
                if isinstance(submodule, EmbeddingBagCollection):
                    for table in submodule.embedding_bags.values():
                        self.assertEqual(table.weight.shape[0], 1)
            real_init(module, device)

        def guarded_empty_like(tensor, *args, **kwargs):
            self.assertLess(tensor.numel(), 1_000_000)
            return real_empty_like(tensor, *args, **kwargs)

        with (
            mock.patch.object(
                export_util, "FeatureStoreFullUploader", return_value=uploader
            ) as uploader_class,
            mock.patch.object(
                export_util, "create_dataloader", return_value=iter([batch])
            ) as dataloader,
            mock.patch.object(export_util, "init_parameters", side_effect=guarded_init),
            mock.patch.object(
                export_util,
                "export_dense_model",
                side_effect=guarded_dense_export,
            ),
            mock.patch.object(torch, "empty_like", new=guarded_empty_like),
            mock.patch.object(
                checkpoint_util, "restore_model", wraps=checkpoint_util.restore_model
            ) as restore,
            mock.patch.object(
                runtime_util,
                "DistributedModelParallel",
                side_effect=AssertionError("dynamic tables must not be materialized"),
            ),
            mock.patch.object(export_util.logger, "warning") as warning,
        ):
            if failure:
                with self.assertRaisesRegex(RuntimeError, "upload failed"):
                    export_distributed_embedding(
                        self.pipeline_config,
                        model,
                        self.checkpoint_dir,
                        self.export_dir,
                    )
            else:
                export_distributed_embedding(
                    self.pipeline_config,
                    model,
                    self.checkpoint_dir,
                    self.export_dir,
                    assets=[asset],
                    additional_export_config={"CUSTOM_EXPORT": "enabled"},
                    data_input_path="export-input",
                )
                self.assertEqual(dataloader.call_args.args[2], "export-input")
            restore.assert_called_once()
            self.assertFalse(restore.call_args.kwargs["load_dynamicemb"])
            if upload:
                uploader_class.assert_called_once_with(
                    settings.feature_store_config,
                    {
                        checkpoint_util.remap_input_tile_user_key(
                            name
                        ): info.embedding_dim
                        for name, info in table_infos.items()
                    },
                    embedding_field_type="ARRAY<UINT8>" if quant else "ARRAY<FLOAT>",
                    max_in_flight_batches=2,
                )
                uploader.start.assert_called_once_with(
                    total_records=sum(
                        len(expected_dynamic[name][0]) for name in dynamic_names
                    )
                )
                if case_name == "mixed_zch_upload":
                    warning.assert_any_call(
                        "FeatureStore full export uploads only native dynemb tables; "
                        "ZCH tables remain NPZ-only: %s",
                        ", ".join(sorted(expected_defaults)),
                    )
            else:
                uploader_class.assert_not_called()

        sparse_dir = os.path.join(self.export_dir, "sparse")
        if failure:
            self.assertTrue(
                os.path.exists(
                    os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz")
                )
            )
            self.assertFalse(
                os.path.exists(os.path.join(sparse_dir, "sparse_embedding.json"))
            )
            uploader.close.assert_called_with(raise_on_error=False)
            self.assertFalse(any(".part." in name for name in os.listdir(sparse_dir)))
            return
        if upload:
            uploader.close.assert_called_once_with()
            self.assertEqual(set(uploaded), dynamic_names)
        dynamic_npz_files = sorted(
            glob.glob(os.path.join(sparse_dir, "sparse_dynamic_embedding-*.npz"))
        )
        if not expected_dynamic:
            self.assertEqual(dynamic_npz_files, [])
        elif dynamic_names and not upload:
            self.assertEqual(
                [os.path.basename(p) for p in dynamic_npz_files],
                [
                    "sparse_dynamic_embedding-00-of-02.npz",
                    "sparse_dynamic_embedding-01-of-02.npz",
                ],
            )
        else:
            self.assertEqual(
                [os.path.basename(p) for p in dynamic_npz_files],
                ["sparse_dynamic_embedding-00-of-01.npz"],
            )
        if expected_dynamic:
            part_outputs = [np.load(p) for p in dynamic_npz_files]
            try:
                expected_val_dtype = np.dtype(np.uint8 if quant else np.float32)
                for name, (keys, values, scores) in expected_dynamic.items():
                    for out in part_outputs:
                        self.assertEqual(out[f"{name}.keys"].dtype, np.dtype(np.int64))
                        self.assertEqual(
                            out[f"{name}.scores"].dtype, np.dtype(np.int64)
                        )
                        self.assertEqual(
                            out[f"{name}.values"].dtype, expected_val_dtype
                        )
                    actual_keys = np.concatenate(
                        [out[f"{name}.keys"] for out in part_outputs], axis=0
                    )
                    actual_scores = np.concatenate(
                        [out[f"{name}.scores"] for out in part_outputs], axis=0
                    )
                    exported = np.concatenate(
                        [out[f"{name}.values"] for out in part_outputs], axis=0
                    )
                    np.testing.assert_array_equal(actual_keys, keys)
                    np.testing.assert_array_equal(actual_scores, scores)
                    if quant:
                        self.assertEqual(exported.dtype, np.uint8)
                        np.testing.assert_allclose(
                            _dequant_quint8_rowwise_f16(exported, values.shape[1]),
                            values,
                            atol=0.02,
                        )
                    else:
                        np.testing.assert_array_equal(exported, values)
                    if upload and name in dynamic_names:
                        np.testing.assert_array_equal(
                            np.concatenate([chunk[0] for chunk in uploaded[name]]), keys
                        )
                        np.testing.assert_array_equal(
                            np.concatenate([chunk[1] for chunk in uploaded[name]]),
                            exported,
                        )
                for name, default_value in expected_defaults.items():
                    default_parts = [
                        out[f"{name}.default_value"]
                        for out in part_outputs
                        if f"{name}.default_value" in out
                    ]
                    self.assertEqual(len(default_parts), 1)
                    if quant:
                        self.assertEqual(default_parts[0].dtype, np.uint8)
                        np.testing.assert_allclose(
                            _dequant_quint8_rowwise_f16(
                                default_parts[0], default_value.shape[1]
                            ),
                            default_value,
                            atol=0.02,
                        )
                    else:
                        np.testing.assert_array_equal(default_parts[0], default_value)
            finally:
                for out in part_outputs:
                    out.close()
        with np.load(
            os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz")
        ) as output:
            for name in set(table_infos) - dynamic_names - expected_defaults.keys():
                expected = checkpoint_state[f"{name}.weight"].numpy()
                if quant:
                    np.testing.assert_allclose(
                        _dequant_quint8_rowwise_f16(output[name], expected.shape[1]),
                        expected,
                        atol=0.02,
                    )
                else:
                    np.testing.assert_array_equal(output[name], expected)
        with open(os.path.join(sparse_dir, "sparse_embedding.json")) as input_file:
            metadata = json.load(input_file)
        for name, (keys, _, _) in expected_dynamic.items():
            self.assertEqual(
                metadata[name]["shape"], [len(keys), table_infos[name].embedding_dim]
            )
            self.assertTrue(metadata[name]["is_dynamic"])
        with open(os.path.join(sparse_dir, "sparse_features.json")) as input_file:
            feature_metadata = json.load(input_file)
        with open(os.path.join(self.export_dir, "dense_meta.json")) as input_file:
            dense_metadata = json.load(input_file)
        for dense_features in dense_metadata.values():
            for feat_name_impl in dense_features:
                if feat_name_impl.endswith("__lengths"):
                    continue
                self.assertIn(feat_name_impl, feature_metadata)
                self.assertIn(
                    feature_metadata[feat_name_impl]["embedding_name"], metadata
                )
        with open(os.path.join(self.export_dir, "fg.json")) as input_file:
            self.assertEqual(json.load(input_file), {"custom_asset": True})
        with open(os.path.join(self.export_dir, "model_acc.json")) as input_file:
            self.assertEqual(json.load(input_file)["CUSTOM_EXPORT"], "enabled")
        saved_config = config_util.load_pipeline_config(
            os.path.join(self.export_dir, "pipeline.config")
        )
        self.assertEqual(saved_config.export_config, self.pipeline_config.export_config)
        self.assertEqual(saved_config.train_input_path, "training-input")
        scripted = torch.jit.load(
            os.path.join(self.export_dir, "scripted_model.pt"), map_location="cpu"
        )
        self.assertTrue(scripted.state_dict())
        for name, value in scripted.state_dict().items():
            torch.testing.assert_close(value, checkpoint_state[name])

    @parameterized.expand(
        [("rtp", True, True), ("no_distributed_embedding", False, False)],
        name_func=parameterized_name_func,
    )
    def test_dynamic_export_config_rejects_incompatible_modes(
        self, _name, rtp, distributed_embedding
    ):
        self.pipeline_config.feature_configs[0].id_feature.ClearField("dynamicemb")
        self.pipeline_config.feature_configs[0].id_feature.num_buckets = 8
        self.pipeline_config.export_config.dynamic_embedding.SetInParent()
        with (
            mock.patch.object(export_util.env_util, "use_rtp", return_value=rtp),
            mock.patch.object(
                acc_utils,
                "use_distributed_embedding",
                return_value=distributed_embedding,
            ),
            mock.patch.object(export_util, "url_to_fs") as resolve_output,
            self.assertRaisesRegex(
                ValueError,
                "dynamic_embedding requires "
                "USE_DISTRIBUTED_EMBEDDING=1 and a non-RTP export",
            ),
        ):
            export_util.export_model(
                self.pipeline_config,
                self._build_model(dynamic=False),
                self.checkpoint_dir,
                self.export_dir,
            )
        resolve_output.assert_not_called()

    @parameterized.expand(
        [
            ("pytorch", model_pb2.PYTORCH, False),
            ("triton", model_pb2.TRITON, True),
            ("cutlass", model_pb2.CUTLASS, True),
            ("triton_without_cuda", model_pb2.TRITON, False),
            ("cutlass_without_cuda", model_pb2.CUTLASS, False),
        ],
        name_func=parameterized_name_func,
    )
    def test_dense_export_uses_configured_kernel_device(self, _name, kernel, cuda):
        model = self._build_model()
        table_infos, _ = export_util._get_sparse_table_to_embedding_info(model)
        self._write_dynamic_shards(table_infos)
        self.pipeline_config.model_config.kernel = kernel
        requires_cuda = kernel != model_pb2.PYTORCH
        with (
            mock.patch.object(export_util, "_restore_export_sparse_state"),
            mock.patch.object(
                export_util,
                "_get_sparse_embedding_tensor",
                return_value=({}, {}, {}, {}),
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=cuda),
            mock.patch.object(torch.cuda, "set_device") as set_device,
            mock.patch.object(
                export_util,
                "export_dense_model",
                side_effect=RuntimeError("dense device selected"),
            ) as dense_export,
            self.assertRaisesRegex(
                RuntimeError,
                "requires a CUDA device"
                if requires_cuda and not cuda
                else "dense device selected",
            ),
        ):
            export_distributed_embedding(
                self.pipeline_config, model, self.checkpoint_dir, self.export_dir
            )
        if requires_cuda and not cuda:
            dense_export.assert_not_called()
            set_device.assert_not_called()
        else:
            dense_export.assert_called_once()
            device = torch.device("cuda:0" if requires_cuda else "cpu")
            self.assertEqual(dense_export.call_args.args[4], device)
            if requires_cuda:
                set_device.assert_called_once_with(device)
            else:
                set_device.assert_not_called()

    @parameterized.expand(
        [
            ("read_chunk_size_mb", "read_chunk_size_mb"),
            ("upload_max_in_flight_batches", "upload_max_in_flight_batches"),
            ("max_num_parts", "max_num_parts"),
            ("missing_tables", "missing tables"),
        ],
        name_func=parameterized_name_func,
    )
    def test_invalid_export_fails_before_materialization(self, setting, error):
        settings = self.pipeline_config.export_config.dynamic_embedding
        settings.SetInParent()
        if setting != "missing_tables":
            setattr(settings, setting, 0)
        with (
            mock.patch.object(export_util, "export_dense_model") as dense_export,
            mock.patch.object(
                export_util, "_restore_export_sparse_state"
            ) as sparse_restore,
            self.assertRaisesRegex(ValueError, error),
        ):
            export_distributed_embedding(
                self.pipeline_config,
                self._build_model(),
                self.checkpoint_dir,
                self.export_dir,
            )
        dense_export.assert_not_called()
        sparse_restore.assert_not_called()
        self.assertFalse(os.path.exists(self.export_dir))

    def test_sharded_dynamic_npz_worker_failure_cleans_up_parts(self):
        sparse_dir = os.path.join(self.export_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)
        table = "model.embedding_group.emb_impls.__BASE__.ebc.embedding_bags.cat_a_emb"

        def bad_chunks():
            raise ValueError("corrupted dynamic shard")
            yield np.zeros((1,), dtype=np.int64)

        part0 = {
            f"{table}.keys": npz_util.StreamingArray(
                np.dtype(np.int64), (1,), [np.array([1], dtype=np.int64)]
            ),
            f"{table}.values": npz_util.StreamingArray(
                np.dtype(np.float32),
                (1, 2),
                [np.ones((1, 2), dtype=np.float32)],
            ),
            f"{table}.scores": npz_util.StreamingArray(
                np.dtype(np.int64), (1,), [np.array([10], dtype=np.int64)]
            ),
        }
        part1 = {
            f"{table}.keys": npz_util.StreamingArray(
                np.dtype(np.int64), (1,), bad_chunks()
            ),
            f"{table}.values": npz_util.StreamingArray(
                np.dtype(np.float32),
                (1, 2),
                [np.ones((1, 2), dtype=np.float32)],
            ),
            f"{table}.scores": npz_util.StreamingArray(
                np.dtype(np.int64), (1,), [np.array([20], dtype=np.int64)]
            ),
        }
        embedding_meta = {
            table: {
                "is_dynamic": True,
                "key_name": f"{table}.keys",
                "value_name": f"{table}.values",
                "score_name": f"{table}.scores",
            }
        }
        orphan = os.path.join(
            sparse_dir, "sparse_dynamic_embedding-01-of-02.npz.part.deadbeef"
        )
        with open(orphan, "wb") as f:
            f.write(b"orphan")
        with self.assertRaisesRegex(RuntimeError, "corrupted dynamic shard"):
            export_util._save_sharded_dynamic_embedding_npz(
                sparse_dir,
                [part0, part1],
                part0,
                embedding_meta,
                {table},
            )
        self.assertEqual(os.listdir(sparse_dir), [])

    @parameterized.expand(
        [
            ("static_top_level", False, False, "0", "0", "0"),
            ("dynamic_top_level_unset", True, False, None, "1", "3"),
            ("dynamic_top_level_override", True, False, "0", "1", "3"),
            ("static_sequence_sub_feature", False, True, "0", "0", "0"),
            ("dynamic_sequence_sub_feature", True, True, "0", "1", "3"),
        ],
        name_func=parameterized_name_func,
    )
    def test_ensure_input_tile_for_distributed_embedding(
        self,
        _name,
        has_dynamicemb,
        in_sequence,
        initial_dist_emb,
        expected_dist_emb,
        expected_input_tile,
    ):
        if in_sequence:
            id_cfg = feature_pb2.IdFeature(
                feature_name="item_id",
                expression="item:item_id",
                embedding_dim=8,
            )
            if has_dynamicemb:
                id_cfg.dynamicemb.CopyFrom(
                    feature_pb2.DynamicEmbedding(max_capacity=1024)
                )
            else:
                id_cfg.num_buckets = 8
            config = EasyRecConfig(
                feature_configs=[
                    feature_pb2.FeatureConfig(
                        sequence_feature=feature_pb2.SequenceFeature(
                            sequence_name="seq",
                            sequence_length=2,
                            sequence_pk="user:seq_pk",
                            features=[feature_pb2.SeqFeatureConfig(id_feature=id_cfg)],
                        )
                    )
                ]
            )
        else:
            config = copy.deepcopy(self.pipeline_config)
            if not has_dynamicemb:
                config.feature_configs[0].id_feature.ClearField("dynamicemb")
                config.feature_configs[0].id_feature.num_buckets = 8

        with (
            mock.patch.dict(os.environ, {"INPUT_TILE": "0", "USE_RTP": "0"}),
            mock.patch.object(export_util.logger, "info") as info_log,
            mock.patch.object(export_util.logger, "warning") as warn_log,
        ):
            if initial_dist_emb is None:
                os.environ.pop("USE_DISTRIBUTED_EMBEDDING", None)
            else:
                os.environ["USE_DISTRIBUTED_EMBEDDING"] = initial_dist_emb

            use_dist_emb, resolved_input_tile = (
                export_util.ensure_input_tile_for_distributed_embedding(config)
            )
            self.assertEqual("1" if use_dist_emb else "0", expected_dist_emb)
            self.assertEqual(resolved_input_tile, expected_input_tile)
            self.assertEqual(
                os.environ.get("USE_DISTRIBUTED_EMBEDDING"), initial_dist_emb
            )
            self.assertEqual(os.environ["INPUT_TILE"], "0")
            if has_dynamicemb and initial_dist_emb is None:
                info_log.assert_called_once()
                warn_log.assert_called_once_with(
                    "USE_DISTRIBUTED_EMBEDDING=1 requires INPUT_TILE=3, "
                    "got INPUT_TILE=0. Overriding to 3."
                )
            elif has_dynamicemb and initial_dist_emb == "0":
                info_log.assert_not_called()
                warn_log.assert_any_call(
                    "dynamicemb requires USE_DISTRIBUTED_EMBEDDING=1, "
                    "got USE_DISTRIBUTED_EMBEDDING=0. Overriding to 1."
                )
                warn_log.assert_any_call(
                    "USE_DISTRIBUTED_EMBEDDING=1 requires INPUT_TILE=3, "
                    "got INPUT_TILE=0. Overriding to 3."
                )
            else:
                info_log.assert_not_called()
                warn_log.assert_not_called()

    def test_dlrm_hstu_disables_input_tile_for_distributed_embedding(self):
        config = copy.deepcopy(self.pipeline_config)
        config.model_config.dlrm_hstu.SetInParent()
        with mock.patch.dict(
            os.environ,
            {"INPUT_TILE": "3", "USE_RTP": "0", "USE_DISTRIBUTED_EMBEDDING": "0"},
        ):
            self.assertEqual(
                export_util.ensure_input_tile_for_distributed_embedding(config),
                (True, "0"),
            )

    def test_dynamicemb_auto_enables_distributed_embedding_in_export_model(self):
        dyn_model = self._build_model()
        seen_scope = {}

        def _capture_dist_scope(*args, **kwargs):
            del args, kwargs
            seen_scope["dist"] = acc_utils.use_distributed_embedding()
            seen_scope["tile"] = acc_utils.get_input_tile()

        with (
            mock.patch.dict(
                os.environ,
                {"USE_DISTRIBUTED_EMBEDDING": "0", "INPUT_TILE": "0", "USE_RTP": "0"},
            ),
            mock.patch.object(
                export_util,
                "export_distributed_embedding",
                side_effect=_capture_dist_scope,
            ) as dist_export,
            mock.patch.object(export_util, "export_model_normal") as normal_export,
        ):
            export_util.export_model(
                self.pipeline_config,
                dyn_model,
                self.checkpoint_dir,
                self.export_dir,
            )
            self.assertEqual(os.environ["USE_DISTRIBUTED_EMBEDDING"], "0")
            self.assertEqual(os.environ["INPUT_TILE"], "0")
            dist_export.assert_called_once()
            self.assertEqual(seen_scope, {"dist": True, "tile": "3"})
            normal_export.assert_not_called()

        static_config = copy.deepcopy(self.pipeline_config)
        static_config.feature_configs[0].id_feature.ClearField("dynamicemb")
        static_config.feature_configs[0].id_feature.num_buckets = 8
        static_model = self._build_model(dynamic=False)
        with (
            mock.patch.dict(
                os.environ,
                {"USE_DISTRIBUTED_EMBEDDING": "0", "INPUT_TILE": "0", "USE_RTP": "0"},
            ),
            mock.patch.object(
                export_util, "export_distributed_embedding"
            ) as dist_export,
            mock.patch.object(export_util, "export_model_normal") as normal_export,
        ):
            export_util.export_model(
                static_config,
                static_model,
                self.checkpoint_dir,
                self.export_dir,
            )
            self.assertEqual(os.environ["USE_DISTRIBUTED_EMBEDDING"], "0")
            self.assertEqual(os.environ["INPUT_TILE"], "0")
            normal_export.assert_called_once()
            dist_export.assert_not_called()

        with (
            mock.patch.dict(
                os.environ,
                {"USE_DISTRIBUTED_EMBEDDING": "0", "INPUT_TILE": "0", "USE_RTP": "1"},
            ),
            mock.patch.object(export_util, "export_rtp_model") as rtp_export,
            mock.patch.object(
                export_util, "export_distributed_embedding"
            ) as dist_export,
            mock.patch.object(export_util, "export_model_normal") as normal_export,
        ):
            export_util.export_model(
                self.pipeline_config,
                dyn_model,
                self.checkpoint_dir,
                self.export_dir,
            )
            self.assertEqual(os.environ["USE_DISTRIBUTED_EMBEDDING"], "0")
            self.assertEqual(os.environ["INPUT_TILE"], "0")
            rtp_export.assert_called_once()
            dist_export.assert_not_called()
            normal_export.assert_not_called()

    @parameterized.expand(
        [
            ("mixed_fp32", True, "", "", False, False),
            ("mixed_int8", True, "INT8", "", False, False),
            ("static_only_fp16", False, "", "", True, True),
            ("write_failure", True, "", "write", False, False),
            ("dense_failure", True, "", "dense", False, False),
        ],
        name_func=parameterized_name_func,
    )
    def test_export_sparse_to_feature_store_omits_local_sparse(
        self, _name, has_dynamic, quant, failure, static_fp16, via_export_model
    ):
        os.environ["DIST_QUANT"] = quant
        if not has_dynamic:
            feature = self.pipeline_config.feature_configs[0].id_feature
            feature.ClearField("dynamicemb")
            feature.num_buckets = 8
        if static_fp16:
            self.pipeline_config.feature_configs[1].id_feature.data_type = "FP16"
            self.pipeline_config.feature_configs[1].id_feature.num_buckets = 30000

        model = self._build_model(dynamic=has_dynamic)
        table_infos, _ = export_util._get_sparse_table_to_embedding_info(model)
        dynamic_names = {
            name
            for name, info in table_infos.items()
            if getattr(info, "use_dynamicemb", False)
        }
        expected_dynamic = self._write_dynamic_shards(table_infos)
        checkpoint_model = self._build_model(dynamic=False)
        init_parameters(checkpoint_model, torch.device("cpu"))
        checkpoint_state = checkpoint_model.state_dict()
        dist.init_process_group("gloo", store=dist.HashStore(), world_size=1, rank=0)
        self.addCleanup(dist.destroy_process_group)
        with mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False):
            checkpoint_util.save_model(self.checkpoint_dir, checkpoint_model)

        export_cfg = self.pipeline_config.export_config
        export_cfg.export_sparse_to_feature_store = True
        export_cfg.dynamic_embedding.read_chunk_size_mb = 1
        export_cfg.dynamic_embedding.upload_max_in_flight_batches = 2
        export_cfg.feature_store_config.region = "cn-beijing"
        export_cfg.feature_store_config.project_name = "test_project"
        export_cfg.feature_store_config.feature_view_name = "test_embeddings"
        export_cfg.feature_store_config.version = "full_sparse_1"

        batch = Batch(
            dense_features={
                BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                    keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                )
            },
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["cat_a", "cat_b"],
                    values=torch.tensor([2**60 + 1, -7, 3, 4]),
                    lengths=torch.tensor([1, 1, 1, 1]),
                )
            },
            labels={},
        )
        uploaded: Dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

        def capture_upload(name, keys, values):
            if failure == "write":
                raise RuntimeError("upload failed")
            uploaded.setdefault(name, []).append((keys.copy(), values.copy()))

        uploader = mock.Mock()
        uploader.write.side_effect = capture_upload
        real_dense_export = export_util.export_dense_model

        def guarded_dense_export(*args, **kwargs):
            self.assertFalse(os.path.exists(os.path.join(self.export_dir, "sparse")))
            uploader.start.assert_not_called()
            if failure == "dense":
                raise RuntimeError("dense export failed")
            real_dense_export(*args, **kwargs)

        def start_upload(*args, **kwargs):
            self.assertTrue(
                os.path.exists(os.path.join(self.export_dir, "scripted_model.pt"))
            )
            self.assertFalse(os.path.exists(os.path.join(self.export_dir, "sparse")))

        uploader.start.side_effect = start_upload

        if via_export_model:
            os.environ.pop("USE_DISTRIBUTED_EMBEDDING", None)
            os.environ.pop("INPUT_TILE", None)

        with (
            mock.patch.object(
                export_util, "FeatureStoreFullUploader", return_value=uploader
            ) as uploader_class,
            mock.patch.object(
                export_util, "create_dataloader", return_value=iter([batch])
            ),
            mock.patch.object(
                export_util,
                "export_dense_model",
                side_effect=guarded_dense_export,
            ),
        ):
            call_fn = (
                export_util.export_model
                if via_export_model
                else export_distributed_embedding
            )
            if failure:
                expected_err = (
                    "dense export failed" if failure == "dense" else "upload failed"
                )
                with self.assertRaisesRegex(RuntimeError, expected_err):
                    call_fn(
                        self.pipeline_config,
                        model,
                        self.checkpoint_dir,
                        self.export_dir,
                    )
            else:
                call_fn(
                    self.pipeline_config,
                    model,
                    self.checkpoint_dir,
                    self.export_dir,
                )

        self.assertFalse(os.path.exists(os.path.join(self.export_dir, "sparse")))
        if failure == "dense":
            uploader.start.assert_not_called()
            uploader.close.assert_not_called()
            return
        if failure == "write":
            uploader.close.assert_called_once_with(raise_on_error=False)
            return

        expected_dims = {
            checkpoint_util.remap_input_tile_user_key(name): info.embedding_dim
            for name, info in table_infos.items()
        }
        uploader_class.assert_called_once_with(
            export_cfg.feature_store_config,
            expected_dims,
            embedding_field_type="ARRAY<UINT8>" if quant else "ARRAY<FLOAT>",
            max_in_flight_batches=2,
        )
        static_names = set(expected_dims) - dynamic_names
        expected_total_records = sum(
            len(expected_dynamic[name][0]) for name in dynamic_names
        ) + sum(checkpoint_state[f"{name}.weight"].shape[0] for name in static_names)
        uploader.start.assert_called_once_with(total_records=expected_total_records)
        uploader.close.assert_called_once_with()
        self.assertEqual(set(uploaded), set(expected_dims))

        for name in static_names:
            expected_weight = (
                checkpoint_state[f"{name}.weight"].to(torch.float32).numpy()
            )
            if static_fp16 and expected_weight.shape == (30000, 16):
                self.assertEqual(
                    [len(chunk[0]) for chunk in uploaded[name]], [14563, 14563, 874]
                )
            actual_keys = np.concatenate([chunk[0] for chunk in uploaded[name]])
            actual_vals = np.concatenate([chunk[1] for chunk in uploaded[name]], axis=0)
            np.testing.assert_array_equal(
                actual_keys, np.arange(expected_weight.shape[0], dtype=np.int64)
            )
            if quant:
                self.assertEqual(actual_vals.dtype, np.uint8)
                np.testing.assert_allclose(
                    _dequant_quint8_rowwise_f16(actual_vals, expected_weight.shape[1]),
                    expected_weight,
                    atol=0.02,
                )
            else:
                self.assertEqual(actual_vals.dtype, np.float32)
                np.testing.assert_array_equal(actual_vals, expected_weight)

        for name in dynamic_names:
            keys, values, _ = expected_dynamic[name]
            actual_keys = np.concatenate([chunk[0] for chunk in uploaded[name]])
            actual_vals = np.concatenate([chunk[1] for chunk in uploaded[name]], axis=0)
            np.testing.assert_array_equal(actual_keys, keys)
            if quant:
                self.assertEqual(actual_vals.dtype, np.uint8)
                np.testing.assert_allclose(
                    _dequant_quint8_rowwise_f16(actual_vals, values.shape[1]),
                    values,
                    atol=0.02,
                )
            else:
                np.testing.assert_array_equal(actual_vals, values)

        for filename in (
            "scripted_model.pt",
            "dense_meta.json",
            "pipeline.config",
            "model_acc.json",
            "fg.json",
        ):
            self.assertTrue(
                os.path.isfile(os.path.join(self.export_dir, filename)),
                f"missing expected non-sparse export file: {filename}",
            )
        if via_export_model:
            with open(os.path.join(self.export_dir, "model_acc.json")) as f:
                self.assertEqual(json.load(f)["INPUT_TILE"], "3")
        scripted = torch.jit.load(
            os.path.join(self.export_dir, "scripted_model.pt"), map_location="cpu"
        )
        for name, value in scripted.state_dict().items():
            torch.testing.assert_close(value, checkpoint_state[name])

    def test_collect_static_sparse_specs_dedups_input_tile_user_twins(self):
        class TwinModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                cfg = EmbeddingBagConfig(
                    name="u_emb",
                    embedding_dim=4,
                    num_embeddings=6,
                    feature_names=["u_id"],
                )
                self.ebc_user = EmbeddingBagCollection(
                    [cfg], device=torch.device("cpu")
                )
                self.ebc = EmbeddingBagCollection([cfg], device=torch.device("cpu"))

        twin_model = TwinModel()
        canonical = "ebc.embedding_bags.u_emb"
        specs = export_util._collect_static_sparse_specs(
            twin_model,
            dimensions={canonical: 4},
            dynamic_names=set(),
            read_chunk_bytes=1024,
            quant_format="",
        )
        self.assertEqual(
            specs,
            {canonical: (f"{canonical}.weight", (6, 4), torch.float32)},
        )

    def test_export_sparse_to_feature_store_remote_upload_omits_sparse(self):
        self.pipeline_config.feature_configs[0].id_feature.ClearField("dynamicemb")
        self.pipeline_config.feature_configs[0].id_feature.num_buckets = 8
        model = self._build_model(dynamic=False)
        checkpoint_model = self._build_model(dynamic=False)
        init_parameters(checkpoint_model, torch.device("cpu"))
        dist.init_process_group("gloo", store=dist.HashStore(), world_size=1, rank=0)
        self.addCleanup(dist.destroy_process_group)
        with mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False):
            checkpoint_util.save_model(self.checkpoint_dir, checkpoint_model)

        export_cfg = self.pipeline_config.export_config
        export_cfg.export_sparse_to_feature_store = True
        export_cfg.feature_store_config.region = "cn-beijing"
        export_cfg.feature_store_config.project_name = "test_project"
        export_cfg.feature_store_config.feature_view_name = "test_embeddings"
        export_cfg.feature_store_config.version = "remote_full_1"

        batch = Batch(
            dense_features={
                BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                    keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
                )
            },
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["cat_a", "cat_b"],
                    values=torch.tensor([1, 2, 3, 4]),
                    lengths=torch.tensor([1, 1, 1, 1]),
                )
            },
            labels={},
        )
        remote_captured = os.path.join(self.test_dir, "remote_captured")
        fake_fs = mock.Mock()
        fake_fs.upload.side_effect = lambda local_path, _remote, **_kw: shutil.copytree(
            local_path, remote_captured
        )
        uploader = mock.Mock()
        with (
            mock.patch.object(
                export_util, "url_to_fs", return_value=(fake_fs, "bucket/export")
            ),
            mock.patch.object(
                export_util, "FeatureStoreFullUploader", return_value=uploader
            ),
            mock.patch.object(
                export_util, "create_dataloader", return_value=iter([batch])
            ),
        ):
            export_util.export_model(
                self.pipeline_config,
                model,
                self.checkpoint_dir,
                "oss://bucket/export",
            )
        fake_fs.upload.assert_called_once()
        uploader.start.assert_called_once_with(total_records=32)
        uploader.close.assert_called_once_with()
        self.assertFalse(os.path.exists(os.path.join(remote_captured, "sparse")))
        self.assertTrue(
            os.path.isfile(os.path.join(remote_captured, "scripted_model.pt"))
        )
        self.assertTrue(
            os.path.isfile(os.path.join(remote_captured, "pipeline.config"))
        )

    @parameterized.expand(
        [
            ("missing_fs_config", "export_config.feature_store_config"),
            ("conflicting_fs_config", "Conflicting feature_store_config"),
            ("zch_table", "does not support ZCH tables"),
            ("odd_static_int8", "even"),
            ("missing_dynamic_table", "dynamic embedding checkpoint is missing tables"),
            ("missing_static_spec", "static sparse export is missing tables"),
            ("rtp_mode", "USE_DISTRIBUTED_EMBEDDING=1 and a non-RTP export"),
            ("explicit_no_dist", "USE_DISTRIBUTED_EMBEDDING=1 and a non-RTP export"),
        ],
        name_func=parameterized_name_func,
    )
    def test_export_sparse_to_feature_store_validation(self, case, expected_error):
        export_cfg = self.pipeline_config.export_config
        export_cfg.export_sparse_to_feature_store = True
        if case != "missing_fs_config":
            export_cfg.feature_store_config.region = "cn-beijing"
            export_cfg.feature_store_config.project_name = "test_project"
            export_cfg.feature_store_config.feature_view_name = "test_embeddings"
            export_cfg.feature_store_config.version = "v1"
        if case == "conflicting_fs_config":
            export_cfg.dynamic_embedding.feature_store_config.CopyFrom(
                export_cfg.feature_store_config
            )
        elif case == "zch_table":
            self.pipeline_config.feature_configs[1].id_feature.zch.CopyFrom(
                feature_pb2.ZeroCollisionHash(
                    zch_size=8,
                    eviction_interval=5,
                    lfu=feature_pb2.LFU_EvictionPolicy(),
                )
            )
        elif case == "odd_static_int8":
            os.environ["DIST_QUANT"] = "INT8"
            self.pipeline_config.feature_configs[0].id_feature.ClearField("dynamicemb")
            self.pipeline_config.feature_configs[0].id_feature.num_buckets = 8
            self.pipeline_config.feature_configs[0].id_feature.embedding_dim = 15
            self.pipeline_config.feature_configs[1].id_feature.embedding_dim = 15
        elif case == "rtp_mode":
            os.environ["USE_RTP"] = "1"
        elif case == "explicit_no_dist":
            os.environ["USE_DISTRIBUTED_EMBEDDING"] = "0"

        model = self._build_model()
        table_infos, _ = export_util._get_sparse_table_to_embedding_info(model)
        if case != "missing_dynamic_table":
            self._write_dynamic_shards(table_infos)
        if case == "missing_static_spec":
            for module in model.modules():
                if (
                    isinstance(module, EmbeddingBagCollection)
                    and "cat_b_emb" in module.embedding_bags
                ):
                    module.embedding_bags["cat_b_emb"].weight = torch.nn.Parameter(
                        torch.zeros(8), requires_grad=False
                    )
        with (
            mock.patch.object(export_util, "FeatureStoreFullUploader"),
            mock.patch.object(export_util, "export_dense_model") as dense_export,
            self.assertRaisesRegex(ValueError, expected_error),
        ):
            export_util.export_model(
                self.pipeline_config,
                model,
                self.checkpoint_dir,
                self.export_dir,
            )
        dense_export.assert_not_called()
        self.assertFalse(os.path.exists(self.export_dir))

    def test_export_sparse_to_feature_store_missing_static_checkpoint_state(self):
        self.pipeline_config.feature_configs[0].id_feature.ClearField("dynamicemb")
        self.pipeline_config.feature_configs[0].id_feature.num_buckets = 8
        model = self._build_model(dynamic=False)
        checkpoint_model = self._build_model(dynamic=False)
        init_parameters(checkpoint_model, torch.device("cpu"))
        incomplete_state = {
            k: v
            for k, v in checkpoint_model.state_dict().items()
            if not k.endswith("cat_b_emb.weight")
        }
        checkpoint_util.save(
            incomplete_state,
            checkpoint_id=os.path.join(self.checkpoint_dir, "model"),
        )

        export_cfg = self.pipeline_config.export_config
        export_cfg.export_sparse_to_feature_store = True
        export_cfg.feature_store_config.region = "cn-beijing"
        export_cfg.feature_store_config.project_name = "test_project"
        export_cfg.feature_store_config.feature_view_name = "test_embeddings"
        export_cfg.feature_store_config.version = "missing_static_1"
        uploader = mock.Mock()
        with (
            mock.patch.object(
                export_util, "FeatureStoreFullUploader", return_value=uploader
            ),
            mock.patch.object(export_util, "export_dense_model"),
            self.assertRaisesRegex(
                RuntimeError, "sparse export checkpoint is missing states"
            ),
        ):
            export_distributed_embedding(
                self.pipeline_config,
                model,
                self.checkpoint_dir,
                self.export_dir,
            )
        uploader.start.assert_not_called()
        uploader.write.assert_not_called()

    def test_inactive_top_level_feature_store_config_is_ignored(self):
        export_cfg = self.pipeline_config.export_config
        export_cfg.export_sparse_to_feature_store = False
        export_cfg.feature_store_config.region = "cn-beijing"
        export_cfg.feature_store_config.project_name = "test_project"
        export_cfg.feature_store_config.feature_view_name = "test_embeddings"
        export_cfg.feature_store_config.version = "preset_v1"

        model = self._build_model()
        table_infos, _ = export_util._get_sparse_table_to_embedding_info(model)
        self._write_dynamic_shards(table_infos)
        with (
            mock.patch.object(
                export_util, "FeatureStoreFullUploader"
            ) as uploader_class,
            mock.patch.object(export_util, "_restore_export_sparse_state"),
            mock.patch.object(
                export_util,
                "_get_sparse_embedding_tensor",
                return_value=({}, {}, {}, {}),
            ),
            mock.patch.object(export_util, "export_dense_model"),
            mock.patch.object(export_util.logger, "info") as info_log,
        ):
            export_distributed_embedding(
                self.pipeline_config,
                model,
                self.checkpoint_dir,
                self.export_dir,
            )
        uploader_class.assert_not_called()
        info_log.assert_any_call(
            "Ignoring export_config.feature_store_config because "
            "export_config.export_sparse_to_feature_store is false."
        )
        self.assertTrue(os.path.isdir(os.path.join(self.export_dir, "sparse")))


class ExportScopeAndRemoteCacheTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self.ckpt_dir = os.path.join(self.test_dir, "model.ckpt-0")
        self.export_dir = os.path.join(self.test_dir, "export")

    def test_genrec_export_forces_input_tile_zero_and_rejects_explicit_tile(
        self,
    ) -> None:
        from tzrec.models.genrec_model import BaseGenRecModel, GenRecFrontEnd
        from tzrec.protos import prompt_pb2
        from tzrec.protos.models import genrec_model_pb2

        prompt_cfg = EasyRecConfig(prompt_config=prompt_pb2.PromptConfig())
        genrec_cfg = EasyRecConfig(
            model_config=model_pb2.ModelConfig(
                genrec_causal_lm_model=genrec_model_pb2.GenRecCausalLMModel()
            )
        )
        for name, cfg in (
            ("prompt_config", prompt_cfg),
            ("genrec_causal_lm_model", genrec_cfg),
        ):
            with self.subTest(cfg=name):
                with mock.patch.dict(
                    os.environ,
                    {"USE_DISTRIBUTED_EMBEDDING": "1", "INPUT_TILE": "0"},
                    clear=True,
                ):
                    use_dist, tile = (
                        export_util.ensure_input_tile_for_distributed_embedding(cfg)
                    )
                    self.assertTrue(use_dist)
                    self.assertEqual(tile, "0")
                for bad_tile in ("2", "3"):
                    with (
                        mock.patch.dict(
                            os.environ,
                            {
                                "USE_DISTRIBUTED_EMBEDDING": "1",
                                "INPUT_TILE": bad_tile,
                            },
                            clear=True,
                        ),
                        self.assertRaisesRegex(ValueError, "BaseGenRecModel"),
                    ):
                        export_util.ensure_input_tile_for_distributed_embedding(cfg)

        class _CustomGenRecModel(BaseGenRecModel):
            def __init__(self) -> None:
                torch.nn.Module.__init__(self)

        sub_genrec = _CustomGenRecModel()
        frontend = object.__new__(GenRecFrontEnd)
        torch.nn.Module.__init__(frontend)
        frontend._features = create_features(
            [
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="uid",
                        expression="user:uid",
                        num_buckets=8,
                        embedding_dim=4,
                    )
                )
            ]
        )
        wrapped_frontend = ScriptWrapper(frontend)
        for mod in (sub_genrec, frontend, wrapped_frontend):
            self.assertTrue(export_util._is_genrec_export(model=mod))

        with (
            acc_utils.export_env_scope(use_distributed_embedding=True, input_tile="0"),
            mock.patch.object(
                export_util.acc_utils,
                "export_acc_config",
                side_effect=lambda **kw: {
                    "INPUT_TILE": export_util.acc_utils.get_input_tile()
                },
            ),
        ):
            export_dir = os.path.join(self.test_dir, "genrec_meta")
            os.makedirs(export_dir, exist_ok=True)
            export_util._write_export_metadata(
                prompt_cfg,
                [],
                export_dir,
                assets=None,
                additional_export_config=None,
            )
            with open(os.path.join(export_dir, "model_acc.json")) as f:
                self.assertEqual(json.load(f)["INPUT_TILE"], "0")

    def test_user_only_tower_disables_input_tile_under_distributed_embedding(
        self,
    ) -> None:
        user_only_cfg = EasyRecConfig(
            feature_configs=[
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="u_id",
                        expression="user:u_id",
                        num_buckets=8,
                        embedding_dim=4,
                    )
                )
            ]
        )
        user_feats = create_features(list(user_only_cfg.feature_configs))
        with (
            mock.patch.dict(os.environ, {"USE_DISTRIBUTED_EMBEDDING": "1"}, clear=True),
            mock.patch.object(export_util.logger, "warning") as warn_log,
        ):
            use_dist, tile = export_util.ensure_input_tile_for_distributed_embedding(
                user_only_cfg, features=user_feats
            )
            self.assertTrue(use_dist)
            self.assertEqual(tile, "0")
            warn_log.assert_not_called()

        with (
            mock.patch.dict(
                os.environ,
                {"USE_DISTRIBUTED_EMBEDDING": "1", "INPUT_TILE": "3"},
                clear=True,
            ),
            mock.patch.object(export_util.logger, "warning") as warn_log,
        ):
            use_dist, tile = export_util.ensure_input_tile_for_distributed_embedding(
                user_only_cfg, features=user_feats
            )
            self.assertTrue(use_dist)
            self.assertEqual(tile, "0")
            warn_log.assert_called_once()

    def test_dataset_and_parser_snapshot_export_env_scope(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        from tzrec.datasets.csv_dataset import CsvDataset
        from tzrec.datasets.data_parser import DataParser
        from tzrec.datasets.parquet_dataset import ParquetDataset
        from tzrec.utils import dist_util

        feat_cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_id",
                    expression="user:u_id",
                    num_buckets=8,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="i_id",
                    expression="item:i_id",
                    num_buckets=8,
                    embedding_dim=4,
                )
            ),
        ]
        features = create_features(feat_cfgs)
        table = pa.table({"u_id": [1, 2], "i_id": [3, 4]})
        parquet_path = os.path.join(self.test_dir, "sample.parquet")
        pq.write_table(table, parquet_path)
        csv_path = os.path.join(self.test_dir, "sample.csv")
        with open(csv_path, "w") as f:
            f.write("1,3\n2,4\n")

        with (
            mock.patch.dict(
                os.environ,
                {"WORLD_SIZE": "4", "RANK": "2", "INPUT_TILE": "0"},
                clear=True,
            ),
            mock.patch("tzrec.utils.dist_util.dist.is_initialized", return_value=True),
            acc_utils.export_env_scope(
                use_distributed_embedding=True,
                input_tile="3",
                input_tile_3_online=True,
                world_size=1,
                rank=0,
            ),
        ):
            self.assertIsNone(dist_util.get_dataset_process_group())
            parser = DataParser(features)
            self.assertTrue(parser._is_input_tile_enabled)
            self.assertTrue(parser._is_input_tile_emb_enabled)
            self.assertTrue(parser._is_input_tile_3_online_enabled)
            self.assertTrue(parser._use_distributed_embedding_enabled)

            pq_ds = ParquetDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=2,
                    dataset_type=data_pb2.DatasetType.ParquetDataset,
                ),
                features=features,
                input_path=parquet_path,
            )
            self.assertEqual(pq_ds._reader._world_size, 1)
            self.assertEqual(pq_ds._reader._rank, 0)
            self.assertIsNone(pq_ds._reader._pg)
            self.assertEqual(pq_ds.get_worker_info(), (0, 1, 1))

            csv_ds = CsvDataset(
                data_config=data_pb2.DataConfig(
                    batch_size=2,
                    dataset_type=data_pb2.DatasetType.CsvDataset,
                    with_header=False,
                    input_fields=[
                        data_pb2.Field(
                            input_name="u_id", input_type=data_pb2.FieldType.INT64
                        ),
                        data_pb2.Field(
                            input_name="i_id", input_type=data_pb2.FieldType.INT64
                        ),
                    ],
                ),
                features=features,
                input_path=csv_path,
            )
            self.assertEqual(csv_ds._reader._world_size, 1)
            self.assertEqual(csv_ds._reader._rank, 0)
            self.assertEqual(csv_ds.get_worker_info(), (0, 1, 1))

    def test_remote_local_cache_dir_preserves_siblings_and_cleans_subdir(
        self,
    ) -> None:
        cache_root = os.path.join(self.test_dir, "shared_cache")
        os.makedirs(os.path.join(cache_root, "keep_dir"), exist_ok=True)
        keep_file = os.path.join(cache_root, "keep.txt")
        keep_nested = os.path.join(cache_root, "keep_dir", "file.txt")
        with open(keep_file, "w") as f:
            f.write("keep")
        with open(keep_nested, "w") as f:
            f.write("nested")

        vocab_path = os.path.join(self.test_dir, "vocab.txt")
        with open(vocab_path, "w") as f:
            f.write("a\nb\n")
        meta_cfg = EasyRecConfig()
        meta_cfg.feature_configs.append(
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="f_vocab",
                    expression="user:f_vocab",
                    vocab_file=vocab_path,
                    default_bucketize_value=0,
                    embedding_dim=4,
                )
            )
        )
        meta_feats = create_features(list(meta_cfg.feature_configs))

        seen_local_dirs = []
        fake_fs = mock.Mock()

        def _fake_export_normal(
            pipeline_config, model, checkpoint_path, save_dir, **kwargs
        ):
            seen_local_dirs.append(save_dir)
            self.assertTrue(os.path.basename(save_dir).startswith("tzrec_export_"))
            self.assertTrue(os.path.samefile(os.path.dirname(save_dir), cache_root))
            export_util._write_export_metadata(
                meta_cfg,
                meta_feats,
                save_dir,
                assets=[],
                additional_export_config=None,
                config_asset_dir=kwargs.get("config_asset_dir"),
            )
            loaded_meta = config_util.load_pipeline_config(
                os.path.join(save_dir, "pipeline.config")
            )
            self.assertEqual(
                loaded_meta.feature_configs[0].id_feature.asset_dir, cache_root
            )

        with (
            mock.patch.dict(
                os.environ, {"LOCAL_CACHE_DIR": cache_root, "USE_RTP": "0"}
            ),
            mock.patch.object(
                export_util, "url_to_fs", return_value=(fake_fs, "bucket/out")
            ),
            mock.patch.object(
                export_util, "export_model_normal", side_effect=_fake_export_normal
            ),
        ):
            export_util.export_model(
                EasyRecConfig(), mock.Mock(), "ckpt", "oss://bucket/out"
            )
            fake_fs.upload.assert_called_once()
            self.assertFalse(os.path.exists(seen_local_dirs[0]))
            self.assertTrue(os.path.exists(keep_file))
            self.assertTrue(os.path.exists(keep_nested))

            with (
                mock.patch.object(
                    export_util,
                    "export_model_normal",
                    side_effect=RuntimeError("boom"),
                ),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                export_util.export_model(
                    EasyRecConfig(), mock.Mock(), "ckpt", "oss://bucket/out"
                )
            self.assertTrue(os.path.exists(keep_file))
            self.assertTrue(os.path.exists(keep_nested))

    def test_remote_rtp_staging_precleans_and_preserves_barrier_on_upload_error(
        self,
    ) -> None:
        cache_root = os.path.join(self.test_dir, "rtp_cache")
        os.makedirs(cache_root, exist_ok=True)
        rtp_stage_dir = os.path.join(cache_root, f"tzrec_rtp_export_{os.getppid()}")
        os.makedirs(rtp_stage_dir, exist_ok=True)
        stale_file = os.path.join(rtp_stage_dir, "stale.safetensors")
        with open(stale_file, "w") as f:
            f.write("stale")

        fake_fs = mock.Mock()
        fake_fs.upload.side_effect = RuntimeError("oss timeout")

        def _fake_rtp_export(pipeline_config, model, checkpoint_path, save_dir, **_kw):
            self.assertFalse(os.path.exists(stale_file))
            self.assertEqual(save_dir, rtp_stage_dir)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "LOCAL_CACHE_DIR": cache_root,
                    "USE_RTP": "1",
                    "RANK": "1",
                    "LOCAL_RANK": "0",
                },
            ),
            mock.patch.object(
                export_util, "url_to_fs", return_value=(fake_fs, "bucket/rtp")
            ),
            mock.patch.object(
                export_util, "export_rtp_model", side_effect=_fake_rtp_export
            ),
            mock.patch.object(export_util.dist, "is_initialized", return_value=True),
            mock.patch.object(export_util.dist, "barrier") as barrier,
            self.assertRaisesRegex(RuntimeError, "oss timeout"),
        ):
            export_util.export_model(
                EasyRecConfig(), mock.Mock(), "ckpt", "oss://bucket/rtp"
            )
        # Upload happened on LOCAL_RANK=0 even with RANK=1, and all three barriers ran.
        fake_fs.upload.assert_called_once()
        self.assertEqual(barrier.call_count, 3)
        self.assertFalse(os.path.exists(rtp_stage_dir))

        # Non-zero local rank neither uploads nor removes node-shared rtp_stage_dir.
        os.makedirs(rtp_stage_dir, exist_ok=True)
        fake_fs.reset_mock()
        fake_fs.upload.side_effect = None
        with (
            mock.patch.dict(
                os.environ,
                {
                    "LOCAL_CACHE_DIR": cache_root,
                    "USE_RTP": "1",
                    "RANK": "1",
                    "LOCAL_RANK": "1",
                },
            ),
            mock.patch.object(
                export_util, "url_to_fs", return_value=(fake_fs, "bucket/rtp")
            ),
            mock.patch.object(export_util, "export_rtp_model"),
            mock.patch.object(export_util.dist, "is_initialized", return_value=True),
            mock.patch.object(export_util.dist, "barrier") as barrier,
        ):
            export_util.export_model(
                EasyRecConfig(), mock.Mock(), "ckpt", "oss://bucket/rtp"
            )
        fake_fs.upload.assert_not_called()
        self.assertEqual(barrier.call_count, 3)
        self.assertTrue(os.path.exists(rtp_stage_dir))


class DistributedEmbeddingAOTExportTest(unittest.TestCase):
    def setUp(self):
        self.test_dir = make_test_dir()
        self.addCleanup(shutil.rmtree, self.test_dir, ignore_errors=True)
        self.ckpt_dir = os.path.join(self.test_dir, "model.ckpt-0")
        self.export_dir = os.path.join(self.test_dir, "export")

    def test_acc_utils_and_batch_to_dict_contracts(self):
        with mock.patch.dict(
            os.environ,
            {
                "USE_DISTRIBUTED_EMBEDDING": "1",
                "INPUT_TILE": "3",
                "ENABLE_AOT": "1",
                "HARD_SEARCH_INPUT_TILE": "1",
            },
        ):
            self.assertTrue(acc_utils.is_hard_search_input_tile())
            acc_cfg = acc_utils.export_acc_config()
            self.assertEqual(acc_cfg["ENABLE_AOT"], "2")
            self.assertEqual(acc_cfg["DISTRIBUTED_EMBEDDING"], "1")

        # is_aot_predict reads ENABLE_AOT from model_acc.json while
        # is_unified_aot_predict still falls back when ENABLE_AOT is absent.
        aoti_only_dir = os.path.join(self.test_dir, "aoti_only")
        os.makedirs(os.path.join(aoti_only_dir, "aoti"), exist_ok=True)
        with open(os.path.join(aoti_only_dir, "aoti", "aoti_model.pt2"), "w") as f:
            f.write("stub")
        self.assertTrue(acc_utils.is_unified_aot_predict(aoti_only_dir))
        with open(os.path.join(aoti_only_dir, "model_acc.json"), "w") as f:
            json.dump({"DISTRIBUTED_EMBEDDING": "1"}, f)
        self.assertFalse(acc_utils.is_aot_predict(aoti_only_dir))
        self.assertTrue(acc_utils.is_distributed_embedding_predict(aoti_only_dir))
        with open(os.path.join(aoti_only_dir, "model_acc.json"), "w") as f:
            json.dump({"ENABLE_AOT": "2", "DISTRIBUTED_EMBEDDING": "1"}, f)
        self.assertTrue(acc_utils.is_aot_predict(aoti_only_dir))

        # SequenceDense lengths become int64 when batch_to_dict receives sparse_dtype.
        batch = Batch(
            sequence_dense_features={
                "seq_raw": JaggedTensor(
                    values=torch.ones((3, 2), dtype=torch.float32),
                    lengths=torch.tensor([1, 2], dtype=torch.int32),
                )
            }
        )
        as_dict = batch.to_dict(sparse_dtype=torch.int64)
        self.assertEqual(as_dict["seq_raw.lengths"].dtype, torch.int64)
        torch.testing.assert_close(
            as_dict["seq_raw.lengths"], torch.tensor([1, 2], dtype=torch.int64)
        )

    @parameterized.expand(
        [
            ("zero_user", 0, 3),
            ("item_lt_user", 2, 1),
            ("indivisible", 2, 5),
        ],
        name_func=parameterized_name_func,
    )
    def test_infer_tile_size_rejects_invalid_batch_dims(self, _name, u_bs, i_bs):
        with self.assertRaisesRegex(ValueError, "Invalid input-tile batch dims"):
            _infer_tile_size(torch.randn(i_bs, 2), torch.randn(u_bs, 2))

    def test_pad_hard_search_input_tile_lengths_rejects_short_inverse(self):
        with self.assertRaisesRegex(ValueError, "inverse_indices length"):
            _pad_hard_search_input_tile_lengths(
                torch.tensor([1, 2], dtype=torch.int64),
                torch.tensor([0], dtype=torch.int64),
            )

    def test_classify_serving_batch_node_and_verify_no_raw_sparse_keys(self):
        cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_id",
                    expression="user:u_id",
                    num_buckets=16,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="i_id",
                    expression="item:i_id",
                    num_buckets=16,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="u_dense", expression="user:u_dense", value_dim=2
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="i_dense", expression="item:i_dense", value_dim=2
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="u_seq",
                    sequence_length=4,
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="mv",
                                expression="user:u_mv",
                                num_buckets=16,
                                embedding_dim=4,
                                value_dim=0,
                            )
                        ),
                        feature_pb2.SeqFeatureConfig(
                            raw_feature=feature_pb2.RawFeature(
                                feature_name="raw",
                                expression="user:u_raw_seq",
                                value_dim=2,
                            )
                        ),
                    ],
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="hsk_seq",
                    sequence_length=4,
                    hard_search_key="item:i_id",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="id",
                                expression="item:hsk_seq_id",
                                num_buckets=16,
                                embedding_dim=4,
                            )
                        )
                    ],
                )
            ),
        ]
        features = create_features(cfgs, fg_mode=FgMode.FG_DAG)
        feat_by_name = {f.name: f for f in features}
        hsk_feats = {"hsk_seq__id"}
        expected = {
            "deep__ebc": "item",
            "deep__mc_ebc": "item",
            "deep__ebc_user": "user",
            "deep__mc_ebc_user": "user",
            "u_seq__mv__lengths": "user",
            "hsk_seq__id__lengths": None,
            "hsk_seq__inverse_indices": "item",
            "u_dense.values": "user",
            "i_dense.values": "item",
            "u_seq__raw.lengths": "user",
            "u_seq__raw.values": None,
            "u_seq__mv.lengths": "user",
            "u_id.lengths": None,
            "i_id.lengths": None,
            "batch_size": None,
        }
        for key, side in expected.items():
            with self.subTest(key=key):
                self.assertEqual(
                    export_util._classify_serving_batch_node(
                        key, feat_by_name, hsk_feats
                    ),
                    side,
                )

        class _AllowedMulvalMod(torch.nn.Module):
            def forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
                return data["u_seq__mv.lengths"]

        allowed_gm = torch.fx.symbolic_trace(_AllowedMulvalMod())
        allowed_in = next(n for n in allowed_gm.graph.nodes if n.op == "placeholder")
        export_util._verify_no_raw_sparse_keys(
            allowed_gm.graph, allowed_gm, allowed_in, features
        )

        class _LeakedRawMod(torch.nn.Module):
            def forward(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
                return data["u_id.lengths"] + data["u_seq__mv.values"]

        leaked_gm = torch.fx.symbolic_trace(_LeakedRawMod())
        leaked_in = next(n for n in leaked_gm.graph.nodes if n.op == "placeholder")
        with self.assertRaisesRegex(
            RuntimeError, "Unexpected raw sparse keys.*u_id.lengths, u_seq__mv.values"
        ):
            export_util._verify_no_raw_sparse_keys(
                leaked_gm.graph, leaked_gm, leaked_in, features
            )

    @parameterized.expand(
        [("offline_tile", "0"), ("online_tile", "1")],
        name_func=parameterized_name_func,
    )
    def test_create_dense_export_warmup_data_aot_clamps_and_duplicates_single_row(
        self, _name, online
    ):
        cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_id",
                    expression="user:u_id",
                    num_buckets=16,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="i_dense", expression="item:i_dense", value_dim=2
                )
            ),
        ]
        features = create_features(cfgs, fg_mode=FgMode.FG_DAG)
        fgs = [
            model_pb2.FeatureGroupConfig(
                group_name="deep",
                feature_names=["u_id", "i_dense"],
                group_type=model_pb2.DEEP,
            )
        ]

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = features
                self.feature_groups = fgs
                self.embedding_group = EmbeddingGroup(features, fgs)

        wrapped = ScriptWrapper(TinyModel())
        batch = Batch(
            dense_features={
                BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                    keys=["i_dense"], tensors=[torch.tensor([[0.5, -0.5]])]
                )
            },
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["u_id"],
                    values=torch.tensor([3, 7]),
                    lengths=torch.tensor([2]),
                )
            },
            additional_infos={"batch_size": torch.tensor(1, dtype=torch.int64)},
        )
        cfg = EasyRecConfig(
            train_input_path="dummy-path",
            data_config=data_pb2.DataConfig(batch_size=128),
        )
        with (
            mock.patch.dict(
                os.environ,
                {
                    "ENABLE_AOT": "2",
                    "USE_DISTRIBUTED_EMBEDDING": "1",
                    "INPUT_TILE": "3",
                    "INPUT_TILE_3_ONLINE": online,
                    "MAX_EXPORT_BATCH_SIZE": "8",
                },
            ),
            mock.patch.object(
                export_util, "create_dataloader", return_value=iter([batch])
            ) as mock_dl,
        ):
            data = create_dense_export_warmup_data(cfg, wrapped, torch.device("cpu"))
            mock_dl.assert_called_once()
            # DataConfig copy passed to create_dataloader has batch_size clamped <= 8.
            self.assertEqual(mock_dl.call_args.args[0].batch_size, 8)
            self.assertEqual(data["i_dense.values"].shape[0], 2)
            self.assertEqual(data["u_id.lengths"].numel(), 1 if online == "1" else 2)
            self.assertEqual(int(data["batch_size"]), 2 if online == "1" else 1)

    @parameterized.expand(
        [("offline_tile", "0"), ("online_tile", "1")],
        name_func=parameterized_name_func,
    )
    def test_create_dense_export_warmup_data_duplicates_hard_search_inverse_indices(
        self, _name, online
    ):
        cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_id",
                    expression="user:u_id",
                    num_buckets=16,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="i_dense", expression="item:i_dense", value_dim=2
                )
            ),
            feature_pb2.FeatureConfig(
                sequence_feature=feature_pb2.SequenceFeature(
                    sequence_name="click_seq",
                    sequence_length=4,
                    hard_search_key="item:cat",
                    features=[
                        feature_pb2.SeqFeatureConfig(
                            id_feature=feature_pb2.IdFeature(
                                feature_name="id",
                                expression="item:id",
                                num_buckets=16,
                                embedding_dim=4,
                            )
                        )
                    ],
                )
            ),
        ]
        fgs = [
            model_pb2.FeatureGroupConfig(
                group_name="deep",
                feature_names=["u_id", "i_dense"],
                group_type=model_pb2.DEEP,
            ),
            model_pb2.FeatureGroupConfig(
                group_name="seq",
                feature_names=["click_seq__id"],
                group_type=model_pb2.SEQUENCE,
            ),
        ]
        with mock.patch.dict(
            os.environ,
            {
                "ENABLE_AOT": "2",
                "USE_DISTRIBUTED_EMBEDDING": "1",
                "INPUT_TILE": "3",
                "INPUT_TILE_3_ONLINE": online,
                "HARD_SEARCH_INPUT_TILE": "1",
                "MAX_EXPORT_BATCH_SIZE": "8",
            },
        ):
            features = create_features(cfgs, fg_mode=FgMode.FG_DAG)

            class TinyHskModel(BaseModule):
                def __init__(self):
                    super().__init__()
                    self.features = features
                    self.feature_groups = fgs
                    self.embedding_group = EmbeddingGroup(features, fgs)

                def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
                    return self.embedding_group(batch)

            hsk_model = TinyHskModel()
            init_parameters(hsk_model, torch.device("cpu"))
            wrapped = ScriptWrapper(hsk_model)
            batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["i_dense"], tensors=[torch.tensor([[0.5, -0.5]])]
                    )
                },
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["u_id", "click_seq__id"],
                        values=torch.tensor([3, 5, 7]),
                        lengths=torch.tensor([1, 2]),
                    )
                },
                additional_infos={
                    "batch_size": torch.tensor(1, dtype=torch.int64),
                    "click_seq__id.lengths": torch.tensor([2], dtype=torch.int64),
                    "click_seq__inverse_indices": torch.tensor([0], dtype=torch.int64),
                },
            )
            cfg = EasyRecConfig(
                train_input_path="dummy-path",
                data_config=data_pb2.DataConfig(batch_size=128),
            )
            with mock.patch.object(
                export_util, "create_dataloader", return_value=iter([batch])
            ):
                data = create_dense_export_warmup_data(
                    cfg, wrapped, torch.device("cpu")
                )

            self.assertEqual(data["click_seq__inverse_indices"].tolist(), [0, 1])
            self.assertEqual(data["click_seq__id.lengths"].tolist(), [2, 2])
            compact = KeyedTensor(
                keys=["click_seq__id"],
                length_per_key=[1],
                values=torch.tensor([[10.0], [20.0]]),
            )
            expanded = _expand_hard_search_input_tile(
                compact,
                [(0, 1, "click_seq__inverse_indices")],
                data,
            )
            torch.testing.assert_close(
                expanded.values(), torch.tensor([[10.0], [20.0]])
            )
            out = wrapped(data)
            self.assertEqual(out["seq.sequence"].shape[0], 2)

    def test_export_dense_model_cpu_rejects_enable_aot(self):
        cfg = EasyRecConfig()
        with (
            mock.patch.dict(os.environ, {"ENABLE_AOT": "2"}),
            self.assertRaisesRegex(
                ValueError, "AOTI dense export requires a CUDA device"
            ),
        ):
            export_dense_model(
                pipeline_config=cfg,
                model=torch.nn.Identity(),
                checkpoint_path=os.path.join(self.test_dir, "ckpt"),
                save_dir=self.export_dir,
                device=torch.device("cpu"),
            )

    @parameterized.expand(
        [
            ("aot1_fp32", "1", "", ""),
            ("aot2_zch_int8_bf16", "2", "INT8", "BF16"),
        ],
        name_func=parameterized_name_func,
    )
    @mark_ci_scope("gpu")
    @unittest.skipIf(*gpu_unavailable)
    def test_export_distributed_embedding_aot_end_to_end(
        self, _name, enable_aot, dist_quant, mp
    ):
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            u_id_cfg = feature_pb2.IdFeature(
                feature_name="u_id",
                expression="user:u_id",
                embedding_dim=4,
            )
            u_id_cfg.zch.CopyFrom(
                feature_pb2.ZeroCollisionHash(
                    zch_size=8,
                    eviction_interval=5,
                    lfu=feature_pb2.LFU_EvictionPolicy(),
                )
            )
            cfgs = [
                feature_pb2.FeatureConfig(id_feature=u_id_cfg),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="i_id",
                        expression="item:i_id",
                        embedding_dim=4,
                        num_buckets=8,
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(
                        feature_name="i_dense", expression="item:i_dense", value_dim=2
                    )
                ),
                feature_pb2.FeatureConfig(
                    raw_feature=feature_pb2.RawFeature(
                        feature_name="u_dense", expression="user:u_dense", value_dim=2
                    )
                ),
                feature_pb2.FeatureConfig(
                    sequence_feature=feature_pb2.SequenceFeature(
                        sequence_name="u_seq",
                        sequence_length=4,
                        features=[
                            feature_pb2.SeqFeatureConfig(
                                id_feature=feature_pb2.IdFeature(
                                    feature_name="id",
                                    expression="user:u_seq__id",
                                    embedding_dim=4,
                                    num_buckets=8,
                                )
                            ),
                            feature_pb2.SeqFeatureConfig(
                                raw_feature=feature_pb2.RawFeature(
                                    feature_name="raw",
                                    expression="user:u_seq__raw",
                                    value_dim=2,
                                )
                            ),
                        ],
                    )
                ),
            ]
            fgs = [
                model_pb2.FeatureGroupConfig(
                    group_name="deep",
                    feature_names=["u_id", "i_id", "u_dense", "i_dense"],
                    group_type=model_pb2.DEEP,
                ),
                model_pb2.FeatureGroupConfig(
                    group_name="seq",
                    feature_names=["i_id", "u_seq__id", "u_seq__raw"],
                    group_type=model_pb2.SEQUENCE,
                ),
            ]
            pipeline_config = EasyRecConfig(
                train_input_path="mocked-train-input",
                feature_configs=cfgs,
                model_config=model_pb2.ModelConfig(
                    feature_groups=fgs,
                    multi_tower_din=rank_model_pb2.MultiTowerDIN(
                        towers=[
                            tower_pb2.Tower(
                                input="deep", mlp=module_pb2.MLP(hidden_units=[8])
                            )
                        ],
                        din_towers=[
                            tower_pb2.DINTower(
                                input="seq", attn_mlp=module_pb2.MLP(hidden_units=[8])
                            )
                        ],
                        final=module_pb2.MLP(hidden_units=[4]),
                    ),
                    losses=[
                        loss_pb2.LossConfig(
                            binary_cross_entropy=loss_pb2.BinaryCrossEntropy()
                        )
                    ],
                ),
            )
            if mp:
                pipeline_config.export_config.mixed_precision = mp

            def _build():
                feats = create_features(list(pipeline_config.feature_configs))
                inner = MultiTowerDIN(pipeline_config.model_config, feats, labels=[])
                init_parameters(inner, torch.device("cpu"))
                return ScriptWrapper(inner)

            dist.init_process_group(
                "gloo", store=dist.HashStore(), world_size=1, rank=0
            )
            self.addCleanup(dist.destroy_process_group)

            # Single-row batch exercises AOT warmup row duplication too.
            one_row_batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["u_dense", "i_dense"],
                        tensors=[
                            torch.tensor([[0.2, -0.1]]),
                            torch.tensor([[0.3, 0.4]]),
                        ],
                    )
                },
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["u_id", "i_id", "u_seq__id"],
                        values=torch.tensor([1, 2, 3]),
                        lengths=torch.tensor([1, 1, 1]),
                    )
                },
                sequence_dense_features={
                    "u_seq__raw": JaggedTensor(
                        values=torch.tensor([[0.1, 0.2]], dtype=torch.float32),
                        lengths=torch.tensor([1], dtype=torch.int32),
                    )
                },
                additional_infos={"batch_size": torch.tensor(1, dtype=torch.int64)},
            )
            captured_gms = []
            orig_finalize = export_util.finalize_dense_export

            def _capture_finalize(*args, **kwargs):
                res = orig_finalize(*args, **kwargs)
                captured_gms.append(res)
                return res

            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "ENABLE_AOT": enable_aot,
                        "USE_DISTRIBUTED_EMBEDDING": "1",
                        "INPUT_TILE": "3",
                        "INPUT_TILE_3_ONLINE": "0",
                        "DIST_QUANT": dist_quant,
                        "QUANT_EMB": "INT8" if dist_quant == "INT8" else "0",
                        "ENABLE_TRT": "0",
                        "USE_RTP": "0",
                        "UNIFIED_AOT": "0",
                    },
                ),
                mock.patch.object(
                    export_util, "create_dataloader", return_value=iter([one_row_batch])
                ),
                mock.patch.object(
                    export_util, "finalize_dense_export", side_effect=_capture_finalize
                ),
            ):
                ckpt_model = _build()
                with mock.patch("tzrec.utils.checkpoint_util.has_dynamicemb", False):
                    checkpoint_util.save_model(self.ckpt_dir, ckpt_model)
                model = _build()
                export_distributed_embedding(
                    pipeline_config, model, self.ckpt_dir, self.export_dir
                )

            with open(os.path.join(self.export_dir, "model_acc.json")) as f:
                acc_cfg = json.load(f)
            self.assertEqual(acc_cfg["ENABLE_AOT"], "2")
            self.assertEqual(acc_cfg["DISTRIBUTED_EMBEDDING"], "1")
            self.assertEqual(acc_cfg["INPUT_TILE"], "3")
            pt2_path = os.path.join(self.export_dir, "aoti", "aoti_model.pt2")
            self.assertTrue(os.path.exists(pt2_path))
            self.assertFalse(
                os.path.exists(os.path.join(self.export_dir, "scripted_model.pt"))
            )
            self.assertFalse(
                os.path.exists(
                    os.path.join(self.export_dir, "scripted_sparse_model.pt")
                )
            )
            self.assertTrue(acc_utils.is_aot_predict(self.export_dir))
            self.assertTrue(acc_utils.is_distributed_embedding_predict(self.export_dir))
            self.assertTrue(acc_utils.is_unified_aot_predict(self.export_dir))
            self.assertTrue(
                os.path.exists(
                    os.path.join(
                        self.export_dir, "sparse", "sparse_embeddings-00-of-01.npz"
                    )
                )
            )
            if dist_quant == "INT8":
                with np.load(
                    os.path.join(
                        self.export_dir, "sparse", "sparse_embeddings-00-of-01.npz"
                    )
                ) as npz:
                    for key in npz.files:
                        self.assertEqual(npz[key].dtype, np.uint8)

            with open(os.path.join(self.export_dir, "gm_dense.code")) as f:
                gm_code = f.read()
            aoti_model = torch._inductor.aoti_load_package(pt2_path)
            in_spec = treespec_loads(aoti_model.loader.get_call_spec()[0])
            key_order = list(in_spec.child(0).child(0).context)
            spec_keys = set(key_order)
            for raw_key in (
                "u_id.values",
                "u_id.lengths",
                "i_id.values",
                "i_id.lengths",
                "u_seq__id.values",
                "u_seq__id.lengths",
            ):
                self.assertNotIn(raw_key, gm_code)
                self.assertNotIn(raw_key, spec_keys)

            with open(os.path.join(self.export_dir, "dense_meta.json")) as f:
                dense_meta = json.load(f)
            ebc_item_key = next(
                k for k in dense_meta if k != "sequence__ec" and not k.endswith("_user")
            )
            ebc_user_key = next(k for k in dense_meta if k.endswith("_user"))
            device = torch.device("cuda:0")
            gm_eval = captured_gms[0].to(device).eval()
            tol = (
                {"atol": 2e-2, "rtol": 2e-2}
                if mp == "BF16"
                else {"atol": 1e-5, "rtol": 1e-5}
            )
            for user_bs, item_bs, seq_lens in (
                (1, 4, [2]),
                (3, 3, [2, 0, 1]),
                (1, 4, [0]),
            ):
                total_steps = sum(seq_lens)
                serving_inputs = {
                    ebc_item_key: torch.randn(item_bs, 4, device=device),
                    ebc_user_key: torch.randn(user_bs, 4, device=device),
                    "u_dense.values": torch.randn(user_bs, 2, device=device),
                    "i_dense.values": torch.randn(item_bs, 2, device=device),
                    "i_id": torch.randn(item_bs, 4, device=device),
                    "i_id__lengths": torch.ones(
                        item_bs, dtype=torch.int32, device=device
                    ),
                    "u_seq__id": torch.randn(total_steps, 4, device=device),
                    "u_seq__id__lengths": torch.tensor(
                        seq_lens, dtype=torch.int32, device=device
                    ),
                    "u_seq__raw.values": torch.randn(total_steps, 2, device=device),
                    "u_seq__raw.lengths": torch.tensor(
                        seq_lens, dtype=torch.int64, device=device
                    ),
                    "batch_size": torch.tensor(
                        item_bs // user_bs, dtype=torch.int64, device=device
                    ),
                }
                serving_inputs = {k: serving_inputs[k] for k in key_order}
                with torch.no_grad():
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=(mp == "BF16"),
                    ):
                        expected = gm_eval(serving_inputs, device)
                    actual = aoti_model(serving_inputs)
                self.assertIn("probs", expected)
                for k, val in expected.items():
                    torch.testing.assert_close(actual[k], val, **tol)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    @mark_ci_scope("gpu")
    @unittest.skipIf(*gpu_unavailable)
    def test_single_tower_match_fallback_export_aot(self):
        # Zero features on user side falls back cleanly to _tile_size(batch_size).
        cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="i_id",
                    expression="item:i_id",
                    num_buckets=16,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="i_dense", expression="item:i_dense", value_dim=2
                )
            ),
        ]
        fgs = [
            model_pb2.FeatureGroupConfig(
                group_name="deep",
                feature_names=["i_id", "i_dense"],
                group_type=model_pb2.DEEP,
            )
        ]
        mc = model_pb2.ModelConfig(
            feature_groups=fgs,
            multi_tower=rank_model_pb2.MultiTower(
                towers=[
                    tower_pb2.Tower(input="deep", mlp=module_pb2.MLP(hidden_units=[8]))
                ],
                final=module_pb2.MLP(hidden_units=[4]),
            ),
            losses=[
                loss_pb2.LossConfig(binary_cross_entropy=loss_pb2.BinaryCrossEntropy())
            ],
        )
        feats = create_features(cfgs, fg_mode=FgMode.FG_DAG)
        inner = MultiTower(mc, feats, labels=[])
        device = torch.device("cuda:0")
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            init_parameters(inner, device)
            wrapped = ScriptWrapper(inner).to(device).eval()

            with mock.patch.dict(
                os.environ,
                {
                    "ENABLE_AOT": "2",
                    "USE_DISTRIBUTED_EMBEDDING": "1",
                    "INPUT_TILE": "3",
                    "INPUT_TILE_3_ONLINE": "0",
                },
            ):
                data = {
                    "batch_size": torch.tensor(2, dtype=torch.int64, device=device),
                    "i_id.values": torch.zeros(2, dtype=torch.int64, device=device),
                    "i_id.lengths": torch.tensor(
                        [1, 1], dtype=torch.int64, device=device
                    ),
                    "i_dense.values": torch.randn(2, 2, device=device),
                }
                gm, full_graph, cfg = build_dense_graph_module(wrapped, data, device)
                finalize_dense_export(
                    wrapped,
                    full_graph,
                    gm,
                    data,
                    device,
                    self.export_dir,
                    cfg,
                )
                pt2_path = os.path.join(self.export_dir, "aoti", "aoti_model.pt2")
                self.assertTrue(os.path.exists(pt2_path))
                aoti_model = torch._inductor.aoti_load_package(pt2_path)
                in_spec = treespec_loads(aoti_model.loader.get_call_spec()[0])
                key_order = list(in_spec.child(0).child(0).context)
                self.assertNotIn("i_id.values", key_order)
                self.assertNotIn("i_id.lengths", key_order)
                ebc_key = next(k for k in key_order if k != "i_dense.values")
                test_in = {
                    ebc_key: torch.randn(5, 4, device=device),
                    "i_dense.values": torch.randn(5, 2, device=device),
                }
                test_in = {k: test_in[k] for k in key_order}
                gm_eval = gm.to(device).eval()
                with torch.no_grad():
                    expected = gm_eval(test_in, device)
                    actual = aoti_model(test_in)
                for k, val in expected.items():
                    torch.testing.assert_close(actual[k], val, atol=1e-5, rtol=1e-5)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    def test_rewrite_tile_size_nodes_infer_vs_batch_size_fallback(self):
        cfgs = [
            feature_pb2.FeatureConfig(
                id_feature=feature_pb2.IdFeature(
                    feature_name="u_id",
                    expression="user:u_id",
                    num_buckets=16,
                    embedding_dim=4,
                )
            ),
            feature_pb2.FeatureConfig(
                raw_feature=feature_pb2.RawFeature(
                    feature_name="i_dense", expression="item:i_dense", value_dim=2
                )
            ),
        ]
        feats = create_features(cfgs, fg_mode=FgMode.FG_DAG)
        device = torch.device("cpu")

        class BothSidesModel(BaseModule):
            def __init__(self):
                super().__init__()
                self.features = feats
                self.embedding_group = EmbeddingGroup(
                    feats,
                    [
                        model_pb2.FeatureGroupConfig(
                            group_name="deep",
                            feature_names=["u_id", "i_dense"],
                            group_type=model_pb2.DEEP,
                        )
                    ],
                )

            def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
                out = self.embedding_group(batch)
                return {"probs": out["deep"]}

        class UserOnlyConsumerModel(BaseModule):
            def __init__(self):
                super().__init__()
                # Carry both user and item features so input-tile stays enabled,
                # while only consuming u_id so item inputs are DCE-pruned.
                self.features = feats
                self.embedding_group = EmbeddingGroup(
                    feats,
                    [
                        model_pb2.FeatureGroupConfig(
                            group_name="deep",
                            feature_names=["u_id"],
                            group_type=model_pb2.DEEP,
                        )
                    ],
                )

            def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
                out = self.embedding_group(batch)
                return {"probs": out["deep"]}

        data = {
            "batch_size": torch.tensor(2, dtype=torch.int64, device=device),
            "u_id.values": torch.zeros(2, dtype=torch.int64, device=device),
            "u_id.lengths": torch.ones(2, dtype=torch.int64, device=device),
            "i_dense.values": torch.randn(4, 2, device=device),
        }

        with mock.patch.dict(
            os.environ,
            {
                "USE_DISTRIBUTED_EMBEDDING": "1",
                "INPUT_TILE": "3",
                "INPUT_TILE_3_ONLINE": "1",
            },
        ):
            both = BothSidesModel()
            init_parameters(both, device)
            gm_both, _, cfg_both = build_dense_graph_module(
                ScriptWrapper(both), data, device
            )
            self.assertIn("_infer_tile_size(", gm_both.code)
            self.assertNotIn("data_parser__tile_size(", gm_both.code)
            self.assertNotIn("batch_size", gm_both.code)
            ebc_user_key = next(k for k in cfg_both if k.endswith("_user"))
            out_both = gm_both(
                {
                    ebc_user_key: torch.randn(2, 4, device=device),
                    "i_dense.values": torch.randn(6, 2, device=device),
                    "batch_size": torch.tensor(99, dtype=torch.int64, device=device),
                }
            )
            self.assertEqual(out_both["probs"].shape[0], 6)

        with mock.patch.dict(
            os.environ,
            {
                "USE_DISTRIBUTED_EMBEDDING": "1",
                "INPUT_TILE": "3",
                "INPUT_TILE_3_ONLINE": "0",
            },
        ):
            user_only = UserOnlyConsumerModel()
            init_parameters(user_only, device)
            gm_fb, _, cfg_fb = build_dense_graph_module(
                ScriptWrapper(user_only), data, device
            )
            self.assertIn("_tile_size", gm_fb.code)
            self.assertIn("batch_size", gm_fb.code)
            ebc_user_key = next(k for k in cfg_fb if k.endswith("_user"))
            out_fb = gm_fb(
                {
                    ebc_user_key: torch.randn(1, 4, device=device),
                    "batch_size": torch.tensor(3, dtype=torch.int64, device=device),
                }
            )
            self.assertEqual(out_fb["probs"].shape[0], 3)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "USE_DISTRIBUTED_EMBEDDING": "1",
                    "INPUT_TILE": "3",
                    "INPUT_TILE_3_ONLINE": "1",
                },
            ),
            self.assertRaisesRegex(ValueError, "INPUT_TILE_3_ONLINE=1"),
        ):
            user_only_online = UserOnlyConsumerModel()
            init_parameters(user_only_online, device)
            build_dense_graph_module(ScriptWrapper(user_only_online), data, device)

    def test_match_user_tower_disables_input_tile_and_skips_tile_rewrite(self) -> None:
        user_only_cfg = EasyRecConfig(
            feature_configs=[
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="u_id",
                        expression="user:u_id",
                        num_buckets=8,
                        embedding_dim=4,
                    )
                )
            ]
        )
        user_feats = create_features(list(user_only_cfg.feature_configs))
        with mock.patch.dict(
            os.environ,
            {"USE_DISTRIBUTED_EMBEDDING": "1", "INPUT_TILE": "0"},
            clear=True,
        ):
            use_dist, tile = export_util.ensure_input_tile_for_distributed_embedding(
                user_only_cfg, features=user_feats
            )
            self.assertTrue(use_dist)
            self.assertEqual(tile, "0")

        # Compare against a candidate-bearing config: distributed embedding uses "3".
        cand_cfg = EasyRecConfig(
            feature_configs=[
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="u_id",
                        expression="user:u_id",
                        num_buckets=8,
                        embedding_dim=4,
                    )
                ),
                feature_pb2.FeatureConfig(
                    id_feature=feature_pb2.IdFeature(
                        feature_name="i_id",
                        expression="item:i_id",
                        num_buckets=8,
                        embedding_dim=4,
                    )
                ),
            ]
        )
        cand_feats = create_features(list(cand_cfg.feature_configs))
        with mock.patch.dict(
            os.environ,
            {"USE_DISTRIBUTED_EMBEDDING": "1", "INPUT_TILE": "0"},
            clear=True,
        ):
            use_dist, tile = export_util.ensure_input_tile_for_distributed_embedding(
                cand_cfg, features=cand_feats
            )
            self.assertTrue(use_dist)
            self.assertEqual(tile, "3")

        class _UserTowerMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = user_feats
                self.proj = torch.nn.Linear(4, 4)

            def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
                bs = export_util._tile_size(data["batch_size"])
                return {"emb": self.proj(data["user__ebc"]) + bs}

        user_mod = _UserTowerMod()
        traced = export_util.symbolic_trace(user_mod)
        rewritten, dense_cfg = export_util._rewrite_dense_serving_graph(
            traced.graph,
            user_mod,
            {},
            torch.device("cpu"),
        )
        self.assertEqual(dense_cfg, {"sequence__ec": []})
        self.assertNotIn("tile", rewritten.code)


if __name__ == "__main__":
    unittest.main()
