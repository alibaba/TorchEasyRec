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

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyfg
import torch
from torchrec import JaggedTensor, KeyedJaggedTensor, KeyedTensor
from torchrec.modules.embedding_configs import PoolingType

from tzrec.acc.utils import (
    get_rank,
    is_cuda_export,
    is_input_tile,
    is_input_tile_3_online,
    is_input_tile_emb,
    is_unified_aot,
    use_distributed_embedding,
)
from tzrec.constant import Mode
from tzrec.datasets.loader_buffers import SparseBufferPool
from tzrec.datasets.utils import (
    CAND_POS_LENGTHS,
    HARD_NEG_INDICES,
    Batch,
    DenseData,
    SequenceDenseData,
    SequenceSparseData,
    SparseData,
)
from tzrec.features.feature import (
    BaseFeature,
    FgMode,
    _trim_empty_sequence_placeholders,
    create_fg_json,
    get_hard_search_input_tile_features,
    get_hard_search_inputs,
)
from tzrec.utils import env_util
from tzrec.utils.logging_util import logger


def _to_tensor(x: npt.NDArray) -> torch.Tensor:
    if not x.flags.writeable:
        x = np.array(x)
    return torch.from_numpy(x)


def _normalize_weight(weight: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Normalize weight of each bag to sum to one.

    Mean pooling of a weighted feature is expressed as a sum pooling over
    weights normalized per bag, so that the pooled result does not depend on
    whether the divisor of the underlying kernel is the bag length or the sum
    of the weights.

    Args:
        weight (torch.Tensor): per value weight.
        lengths (torch.Tensor): value count of each bag.

    Returns:
        per value weight normalized by the weight sum of its bag.
    """
    weight_sum = torch.segment_reduce(weight, "sum", lengths=lengths)
    weight_sum = torch.where(weight_sum == 0, torch.ones_like(weight_sum), weight_sum)
    return weight / torch.repeat_interleave(
        weight_sum, lengths.long(), output_size=weight.numel()
    )


@torch.fx.wrap
def _tile_size(x: torch.Tensor) -> int:
    """Extract the scalar tile factor with a compiler-safe positivity check."""
    tile_size = x.item()
    if not torch.jit.is_scripting() and torch.compiler.is_compiling():
        torch._check(tile_size >= 1)
    # pyre-ignore [7]
    return tile_size


@torch.fx.wrap
def _infer_tile_size(item_t: torch.Tensor, user_t: torch.Tensor) -> int:
    """Infer the tile factor from candidate and user batch dimensions."""
    item_bs = item_t.size(0)
    user_bs = user_t.size(0)
    if not torch.jit.is_scripting() and torch.compiler.is_compiling():
        torch._check(user_bs >= 1)
        tile_size = item_bs // user_bs
        torch._check(tile_size >= 1)
        torch._check(user_bs * tile_size == item_bs)
        return tile_size
    if user_bs <= 0 or item_bs < user_bs or item_bs % user_bs != 0:
        raise ValueError(
            f"Invalid input-tile batch dims: item_bs={item_bs}, user_bs={user_bs}."
        )
    return item_bs // user_bs


@torch.fx.wrap
def _pad_hard_search_input_tile_lengths(
    lengths: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Pad compact rows without repeating values for fixed-stride TorchRec inputs."""
    if not torch.jit.is_scripting():
        if torch.compiler.is_compiling():
            torch._check(indices.numel() >= lengths.numel())
        elif indices.numel() < lengths.numel():
            raise ValueError(
                f"inverse_indices length ({indices.numel()}) must be >= "
                f"compact feature lengths ({lengths.numel()})."
            )
    return torch.nn.functional.pad(lengths, (0, indices.numel() - lengths.numel()))


class DataParser:
    """Input Data Parser.

    Args:
        features (list): a list of features.
        labels (list, optional): a list of label names.
        sample_weights (list, optional): a list of sample weights.
        mode (Mode): train or eval or predict.
        fg_threads (int): fg thread number.
        force_base_data_group (bool): force padding data into same
            data group with same batch_size.
        sampler_type: (str): negative sampler type
    """

    def __init__(
        self,
        features: List[BaseFeature],
        labels: Optional[List[str]] = None,
        sample_weights: Optional[List[str]] = None,
        mode: Mode = Mode.EVAL,
        fg_threads: int = 1,
        force_base_data_group: bool = False,
        sampler_type: Optional[str] = None,
    ) -> None:
        self._features = features
        self.sparse_pool: Optional[SparseBufferPool] = None
        self._is_input_tile_enabled = is_input_tile()
        self._is_input_tile_emb_enabled = is_input_tile_emb()
        self._is_input_tile_3_online_enabled = is_input_tile_3_online()
        self._use_distributed_embedding_enabled = use_distributed_embedding()
        hard_search_input_tile_features = get_hard_search_input_tile_features(features)
        self._hard_search_input_tile_features = {
            f.name: hard_search_input_tile_features[f.name]
            for f in features
            if not f.stub_type and f.name in hard_search_input_tile_features
        }
        self._labels = labels or []
        self._sample_weights = sample_weights or []
        self._mode = mode
        self._is_training = mode == Mode.TRAIN
        self._force_base_data_group = force_base_data_group

        self._fg_mode = features[0].fg_mode
        self._fg_threads = fg_threads
        self._fg_handler = None

        self._use_rtp = env_util.use_rtp()
        if self._use_rtp:
            self._build_fg_name_mapping()

        self.dense_keys = defaultdict(list)
        self.dense_length_per_key = defaultdict(list)
        self.sparse_keys = defaultdict(list)
        self._passthrough_groups: Dict[str, str] = {}
        self.sequence_mulval_sparse_keys = defaultdict(set)
        self.sequence_dense_keys = []
        self.has_weight_keys = defaultdict(set)
        self.mean_pooling_keys = defaultdict(set)

        self.sampler_type = sampler_type
        sequence_keys = set()

        for feature in self._features:
            if feature.stub_type:
                continue
            if feature.is_sparse:
                dg = feature.data_group
                if feature.is_passthrough:
                    dg += "_passthrough"
                    self._passthrough_groups[dg] = feature.data_group
                self.sparse_keys[dg].append(feature.name)
                if feature.is_sequence:
                    sequence_keys.add(feature.name)
                if feature.is_sequence and feature.value_dim != 1:
                    self.sequence_mulval_sparse_keys[dg].add(feature.name)
                if feature.is_passthrough:
                    continue
            elif feature.is_sequence:
                self.sequence_dense_keys.append(feature.name)
            else:
                self.dense_keys[feature.data_group].append(feature.name)
                self.dense_length_per_key[feature.data_group].append(feature.value_dim)
            if feature.use_weight:
                self.has_weight_keys[feature.data_group].add(feature.name)
            if (
                feature.is_sparse
                and (not feature.is_sequence or feature.use_weight)
                and feature.pooling_type == PoolingType.MEAN
            ):
                self.mean_pooling_keys[feature.data_group].add(feature.name)

        self._sequence_keys = sequence_keys
        self._weighted_sequence_groups = set()
        for dg, keys in self.sparse_keys.items():
            dg_has_weight_keys = self.has_weight_keys[dg]
            if not dg_has_weight_keys.isdisjoint(sequence_keys):
                self._weighted_sequence_groups.add(dg)
                # EBC slices the non-sequence features from the start of each KJT.
                keys.sort(
                    key=lambda key: (key in dg_has_weight_keys, key in sequence_keys)
                )

        if self._fg_mode in [FgMode.FG_DAG, FgMode.FG_BUCKETIZE]:
            self._init_fg_hander()

        self.feature_input_names = set()
        if self._fg_mode == FgMode.FG_DAG:
            self.feature_input_names = (
                self._fg_handler.user_inputs()
                | self._fg_handler.item_inputs()
                | self._fg_handler.context_inputs()
            ) - set(self._fg_handler.sequence_feature_pks().values())
            self.feature_input_names = set(
                [self._to_real_input_name(x) for x in self.feature_input_names]
            )
        elif self._fg_mode == FgMode.FG_NORMAL:
            for feature in features:
                assert not feature.stub_type, (
                    f"feature[{feature.name}]: fg_mode=FG_NORMAL not "
                    "support stub_type=True now."
                )
                self.feature_input_names |= set(feature.inputs)
        else:
            for feature in features:
                if feature.stub_type:
                    continue
                self.feature_input_names |= set(feature.inputs)

        self.user_inputs = set()
        self.user_feats = set()
        self._tile_keys: Optional[Tuple[str, str]] = None
        self._warned_tile_fallback: bool = False
        if self._is_input_tile_enabled:
            self._init_fg_hander()
            hs_inputs = get_hard_search_inputs(self._features, self._fg_handler)
            self.user_inputs = {
                self._to_real_input_name(x)
                for x in self._fg_handler.user_inputs()
                | set(self._fg_handler.sequence_input_to_name().keys())
            } - {self._to_real_input_name(x) for x in hs_inputs}
            self.user_feats = set([x.name for x in self._features if x.is_user_feat])
            if is_unified_aot():
                self._tile_keys = self._find_tile_keys()
            is_rank_zero = get_rank() == 0
            if is_rank_zero:
                logger.info(f"self.user_feats: {self.user_feats}")
                logger.info(f"self.user_inputs: {self.user_inputs}")

        if is_cuda_export():
            logger.info(f"self.sparse_keys: {self.sparse_keys}")
            logger.info(f"self.dense_keys: {self.dense_keys}")
            logger.info(f"self.sequence_dense_keys: {self.sequence_dense_keys}")

    def _init_fg_hander(self) -> None:
        """Init pyfg dag handler."""
        if not self._fg_handler:
            fg_json = create_fg_json(self._features)
            bucketize_only = self._fg_mode == FgMode.FG_BUCKETIZE
            # pyre-ignore [16]
            self._fg_handler = pyfg.FgArrowHandler(
                fg_json, self._fg_threads, bucketize_only=bucketize_only
            )

    def parse(self, input_data: Dict[str, pa.Array]) -> Dict[str, torch.Tensor]:
        """Parse input data dict and build batch.

        Args:
            input_data (dict): raw input data.

        Return:
            output_data (dict): parsed feature data.
        """
        output_data = {}
        if self._is_input_tile_enabled:
            if self._is_input_tile_3_online_enabled:
                # When INPUT_TILE_3_ONLINE=1, the sequential tensor (seq_t) is retrieved
                # via jt.values() rather than jt.to_padded_dense(seq_len) in
                # embedding.py. Setting tile_size to 1 would result in an incorrect
                # output shape of [1, sum(seq_len), dim]. so we use v.take([0])
                # instead of setting tile_size to 1
                # User inputs may already have one row, regardless of column order.
                output_data["batch_size"] = torch.tensor(
                    max(len(v) for v in input_data.values())
                )
                for k, v in input_data.items():
                    if self._fg_mode in (FgMode.FG_NONE, FgMode.FG_BUCKETIZE):
                        if k in self.user_feats:
                            input_data[k] = v.take([0])
                    else:
                        if k in self.user_inputs:
                            input_data[k] = v.take([0])
            else:
                # For offline predict, len(data) is batch_size, tile_size need set to 1.
                output_data["batch_size"] = torch.tensor(1)

        if self._fg_mode in (FgMode.FG_DAG, FgMode.FG_BUCKETIZE):
            self._parse_feature_fg_handler(input_data, output_data)
        else:
            self._parse_feature_normal(input_data, output_data)

        for label_name in self._labels:
            label = input_data[label_name]
            if pa.types.is_floating(label.type):
                output_data[label_name] = _to_tensor(
                    label.cast(pa.float32(), safe=False).to_numpy()
                )
            elif pa.types.is_integer(label.type):
                output_data[label_name] = _to_tensor(
                    label.cast(pa.int64(), safe=False).to_numpy()
                )
            elif pa.types.is_list(label.type) and pa.types.is_floating(
                label.values.type
            ):
                output_data[f"{label_name}.values"] = _to_tensor(
                    label.values.cast(pa.float32(), safe=False).to_numpy()
                )
                offsets = label.offsets.to_numpy()
                output_data[f"{label_name}.lengths"] = _to_tensor(
                    offsets[1:] - offsets[:-1]
                )
            elif pa.types.is_list(label.type) and pa.types.is_integer(
                label.values.type
            ):
                output_data[f"{label_name}.values"] = _to_tensor(
                    label.values.cast(pa.int64(), safe=False).to_numpy()
                )
                offsets = label.offsets.to_numpy()
                output_data[f"{label_name}.lengths"] = _to_tensor(
                    offsets[1:] - offsets[:-1]
                )
            else:
                raise ValueError(
                    f"label column [{label_name}] only support "
                    "int | float | list<int> | list<float> dtype now."
                )

        for weight_name in self._sample_weights:
            weight = input_data[weight_name]
            if pa.types.is_list(weight.type) and pa.types.is_floating(
                weight.type.value_type
            ):
                # A multi-task parser does not know which weight belongs to which label.
                if len(self._labels) == 1 and len(self._sample_weights) == 1:
                    label = self._labels[0]
                    label_lengths = output_data.get(f"{label}.lengths")
                    if label_lengths is not None and not np.array_equal(
                        pc.list_value_length(weight).fill_null(0).to_numpy(),
                        label_lengths.numpy(),
                    ):
                        raise ValueError(
                            f"sample weight [{weight_name}] and label [{label}] "
                            "lengths differ"
                        )
                weight = pc.list_flatten(weight)
            if pa.types.is_floating(weight.type):
                output_data[weight_name] = _to_tensor(
                    weight.cast(pa.float32(), safe=False).to_numpy()
                )
            else:
                raise ValueError(
                    f"sample weight column [{weight_name}] should be float dtype."
                )

        for sequence in sorted(set(self._hard_search_input_tile_features.values())):
            feature = next(
                f
                for f in self._features
                if not f.stub_type
                and self._hard_search_input_tile_features.get(f.name) == sequence
            )
            rows = (
                output_data[f"{feature.name}.lengths"].numel()
                if feature.is_sparse or feature.is_sequence
                else output_data[f"{feature.name}.values"].size(0)
            )
            output_data[f"{sequence}__inverse_indices"] = torch.arange(
                rows, dtype=torch.int64
            )

        if HARD_NEG_INDICES in input_data.keys():
            flat = pc.list_flatten(input_data[HARD_NEG_INDICES]).to_numpy()
            output_data[HARD_NEG_INDICES] = _to_tensor(
                flat.astype(np.int32, copy=False).reshape(-1, 2)
            )
        if CAND_POS_LENGTHS in input_data.keys():
            output_data[CAND_POS_LENGTHS] = _to_tensor(
                input_data[CAND_POS_LENGTHS].to_numpy()
            )
        return output_data

    def _parse_feature_normal(
        self, input_data: Dict[str, pa.Array], output_data: Dict[str, torch.Tensor]
    ) -> None:
        # when mode = predict, we will not do negative sampling, so that we should not
        # pad parsed features.
        pad_to_max_bs = self._mode != Mode.PREDICT and self._force_base_data_group
        max_batch_size = (
            max([len(v) for v in input_data.values()]) if pad_to_max_bs else 0
        )

        for feature in self._features:
            feat_data = feature.parse(input_data, is_training=self._is_training)

            if isinstance(feat_data, SequenceSparseData):
                output_data[f"{feature.name}.values"] = _to_tensor(feat_data.values)
                if pad_to_max_bs:
                    feat_data.seq_lengths = np.pad(
                        feat_data.seq_lengths,
                        (0, max_batch_size - len(feat_data.seq_lengths)),
                    )
                output_data[f"{feature.name}.lengths"] = _to_tensor(
                    feat_data.seq_lengths
                )
                if feat_data.weights is not None:
                    output_data[f"{feature.name}.weights"] = _to_tensor(
                        feat_data.weights
                    )
                if feature.value_dim != 1:
                    output_data[f"{feature.name}.key_lengths"] = _to_tensor(
                        feat_data.key_lengths
                    )
            elif isinstance(feat_data, SequenceDenseData):
                output_data[f"{feature.name}.values"] = _to_tensor(feat_data.values)
                if pad_to_max_bs:
                    feat_data.seq_lengths = np.pad(
                        feat_data.seq_lengths,
                        (0, max_batch_size - len(feat_data.seq_lengths)),
                    )
                output_data[f"{feature.name}.lengths"] = _to_tensor(
                    feat_data.seq_lengths
                )
            elif isinstance(feat_data, SparseData):
                output_data[f"{feature.name}.values"] = _to_tensor(feat_data.values)
                if pad_to_max_bs:
                    feat_data.lengths = np.pad(
                        feat_data.lengths, (0, max_batch_size - len(feat_data.lengths))
                    )
                output_data[f"{feature.name}.lengths"] = _to_tensor(feat_data.lengths)
                if feat_data.weights is not None:
                    output_data[f"{feature.name}.weights"] = _to_tensor(
                        feat_data.weights
                    )
            elif isinstance(feat_data, DenseData):
                if pad_to_max_bs:
                    feat_data.values = np.pad(
                        feat_data.values,
                        ((0, max_batch_size - len(feat_data.values)), (0, 0)),
                    )
                output_data[f"{feature.name}.values"] = _to_tensor(feat_data.values)

    def _parse_feature_fg_handler(
        self, input_data: Dict[str, pa.Array], output_data: Dict[str, torch.Tensor]
    ) -> None:
        # when mode = predict, we will not do negative sampling, so that we should not
        # pad parsed features.
        pad_to_max_bs = self._mode != Mode.PREDICT and self._force_base_data_group
        max_batch_size = (
            max([len(v) for v in input_data.values()]) if pad_to_max_bs else 0
        )

        input_data_fg = {
            self._to_pyfg_input_name(k): v
            for k, v in input_data.items()
            if k in self.feature_input_names
        }
        fg_output, status = self._fg_handler.process_arrow(input_data_fg)
        assert status.ok(), status.message()
        for feature in self._features:
            if feature.stub_type:
                continue
            feat_name = feature.name
            feat_data = fg_output[self._to_pyfg_feat_name(feat_name)]
            if feature.is_sequence:
                if feature.is_sparse:
                    feat_lengths = feat_data.np_lengths
                    key_lengths = None
                    if feature.has_empty_sequence_default:
                        key_lengths, feat_lengths = _trim_empty_sequence_placeholders(
                            feat_data.np_key_lengths, feat_lengths
                        )
                    output_data[f"{feat_name}.values"] = _to_tensor(feat_data.np_values)
                    if pad_to_max_bs:
                        feat_lengths = np.pad(
                            feat_lengths, (0, max_batch_size - len(feat_lengths))
                        )
                    output_data[f"{feat_name}.lengths"] = _to_tensor(feat_lengths)
                    if feature.use_weight:
                        output_data[f"{feat_name}.weights"] = _to_tensor(
                            feat_data.np_weights
                        )
                    if feature.value_dim != 1:
                        output_data[f"{feature.name}.key_lengths"] = _to_tensor(
                            feat_data.np_key_lengths
                            if key_lengths is None
                            else key_lengths
                        )
                else:
                    output_data[f"{feat_name}.values"] = _to_tensor(
                        feat_data.dense_values
                    )
                    feat_lengths = feat_data.np_lengths
                    if pad_to_max_bs:
                        feat_lengths = np.pad(
                            feat_lengths, (0, max_batch_size - len(feat_lengths))
                        )
                    output_data[f"{feat_name}.lengths"] = _to_tensor(feat_lengths)
            else:
                if feature.is_sparse:
                    output_data[f"{feat_name}.values"] = _to_tensor(feat_data.np_values)
                    feat_lengths = feat_data.np_lengths
                    if pad_to_max_bs:
                        feat_lengths = np.pad(
                            feat_lengths, (0, max_batch_size - len(feat_lengths))
                        )
                    output_data[f"{feat_name}.lengths"] = _to_tensor(feat_lengths)
                    if feature.use_weight:
                        output_data[f"{feat_name}.weights"] = _to_tensor(
                            feat_data.np_weights
                        )
                else:
                    dense_values = feat_data.dense_values
                    if pad_to_max_bs:
                        dense_values = np.pad(
                            dense_values,
                            ((0, max_batch_size - len(dense_values)), (0, 0)),
                        )
                    output_data[f"{feat_name}.values"] = _to_tensor(dense_values)

    def _find_tile_keys(self) -> Optional[Tuple[str, str]]:
        """Identify candidate and user tensor keys for backed tile-size inference."""
        item_key: Optional[str] = None
        user_key: Optional[str] = None
        hsk_feats = self._hard_search_input_tile_features

        for keys in self.sparse_keys.values():
            for k in keys:
                if k in hsk_feats:
                    continue
                if k in self.user_feats:
                    user_key = user_key or f"{k}.lengths"
                else:
                    item_key = item_key or f"{k}.lengths"
        for keys in self.dense_keys.values():
            for k in keys:
                if k in hsk_feats:
                    continue
                if k in self.user_feats:
                    user_key = user_key or f"{k}.values"
                else:
                    item_key = item_key or f"{k}.values"
        for k in self.sequence_dense_keys:
            if k in hsk_feats:
                continue
            if k in self.user_feats:
                user_key = user_key or f"{k}.lengths"
            else:
                item_key = item_key or f"{k}.lengths"
        if item_key is None and hsk_feats:
            item_key = f"{min(hsk_feats.values())}__inverse_indices"
        if item_key is not None and user_key is not None:
            return item_key, user_key
        return None

    def _resolve_tile_size(self, input_data: Dict[str, torch.Tensor]) -> int:
        """Resolve user-to-candidate tile factor.

        Unified AOT infers it from backed batch dims; other paths read batch_size.
        """
        if self._tile_keys is not None:
            item_key, user_key = self._tile_keys
            return _infer_tile_size(input_data[item_key], input_data[user_key])
        if is_unified_aot() and not self._warned_tile_fallback:
            self._warned_tile_fallback = True
            logger.warning(
                "Cannot identify both non-hard-search user and candidate keys "
                "for INPUT_TILE; falling back to batch_size.item()."
            )
        return _tile_size(input_data["batch_size"])

    def to_batch(
        self, input_data: Dict[str, torch.Tensor], force_no_tile: bool = False
    ) -> Batch:
        """Convert input data dict to Batch.

        Args:
            input_data (dict): input tensor dict.
            force_no_tile (bool): force no tile sparse features when INPUT_TILE=2.

        Returns:
            an instance of Batch.
        """
        input_tile = self._is_input_tile_enabled
        input_tile_emb = self._is_input_tile_emb_enabled

        tile_size = -1
        if input_tile:
            tile_size = self._resolve_tile_size(input_data)

        if input_tile_emb:
            # For INPUT_TILE = 3 mode, batch_size of user features for sparse and dense
            # are all equal to 1, we tile it after embedding lookup in EmbeddingGroup
            dense_features = self._to_dense_features_user1_itemb(input_data)
            sparse_features, sequence_mulval_lengths = (
                self._to_sparse_features_user1_itemb(input_data)
            )
        elif input_tile:
            # For INPUT_TILE = 2 mode,
            # batch_size of user features for sparse are all equal to 1, we tile it
            #   here to B and do not tile in EmbeddingGroup
            # batch_size of item features for dense are all equal to 1, we tile it
            #   in EmbeddingGroup
            dense_features = self._to_dense_features_user1_itemb(input_data)
            if force_no_tile:
                # we prevent tile twice in PREDICT mode.
                sparse_features, sequence_mulval_lengths = (
                    self._to_sparse_features_user1_itemb(input_data)
                )
            else:
                sparse_features, sequence_mulval_lengths = (
                    self._to_sparse_features_user1tile_itemb(
                        input_data, tile_size=tile_size
                    )
                )
        else:
            dense_features = self._to_dense_features(input_data)
            sparse_features, sequence_mulval_lengths = self._to_sparse_features(
                input_data
            )

        # Keep the second-order lengths separate from lookup inputs for FX pruning.
        passthrough_features = {}
        for group, dg in self._passthrough_groups.items():
            for suffix in ("", "_user"):
                if group + suffix in sparse_features:
                    passthrough_features[dg + suffix] = sparse_features.pop(
                        group + suffix
                    )

        sequence_dense_features = {}
        for key in self.sequence_dense_keys:
            sequence_dense_feature = JaggedTensor(
                values=input_data[f"{key}.values"],
                lengths=input_data[f"{key}.lengths"],
            )
            sequence_dense_features[key] = sequence_dense_feature

        labels = {}
        jagged_labels = {}
        for label_name in self._labels:
            if label_name in input_data:
                labels[label_name] = input_data[label_name]
            else:
                jagged_labels[label_name] = JaggedTensor(
                    values=input_data[f"{label_name}.values"],
                    lengths=input_data[f"{label_name}.lengths"],
                )

        sample_weights = {}
        for weight in self._sample_weights:
            sample_weights[weight] = input_data[weight]

        additional_infos = {}
        for feature in self._features:
            if feature.name in self._hard_search_input_tile_features:
                if feature.is_sparse:
                    key = f"{feature.name}.lengths"
                    additional_infos[key] = input_data[key]
                elif not feature.is_sequence:
                    key = f"{feature.name}.values"
                    additional_infos[key] = input_data[key]
        for sequence in sorted(set(self._hard_search_input_tile_features.values())):
            key = f"{sequence}__inverse_indices"
            additional_infos[key] = input_data[key]
        if self.sampler_type in ["hard_negative_sampler", "hard_negative_sampler_v2"]:
            try:
                additional_infos[HARD_NEG_INDICES] = input_data[HARD_NEG_INDICES]
            except KeyError:
                logger.warning("No hard negative samples exist in the batch.")
        # Gate by sampler_type so torch.fx.symbolic_trace (unified AOT export)
        # doesn't bake `cand_pos_lengths` into the graph when no sampler is
        # configured.
        if self.sampler_type is not None:
            try:
                additional_infos[CAND_POS_LENGTHS] = input_data[CAND_POS_LENGTHS]
            except KeyError:
                pass

        batch = Batch(
            dense_features=dense_features,
            sparse_features=sparse_features,
            passthrough_features=passthrough_features,
            sequence_mulval_lengths=sequence_mulval_lengths,
            sequence_dense_features=sequence_dense_features,
            labels=labels,
            jagged_labels=jagged_labels,
            sample_weights=sample_weights,
            tile_size=tile_size,
            additional_infos=additional_infos,
        )

        return batch

    def _to_dense_features(
        self, input_data: Dict[str, torch.Tensor]
    ) -> Dict[str, KeyedTensor]:
        """Convert input data dict to batch dense features.

        Args:
            input_data (dict): input tensor dict.

        Returns:
            a dict of KeyedTensor.
        """
        dense_features = {}
        for dg, keys in self.dense_keys.items():
            values = []
            for key in keys:
                values.append(input_data[f"{key}.values"])
            dense_feature = KeyedTensor(
                keys=keys,
                length_per_key=self.dense_length_per_key[dg],
                values=torch.cat(values, dim=-1),
            )
            dense_features[dg] = dense_feature
        return dense_features

    def _get_sparse_weight(
        self, input_data: Dict[str, torch.Tensor], dg: str, key: str
    ) -> Optional[torch.Tensor]:
        """Normalize each bag before tiling and keep ordinary weighted KJTs intact."""
        if key in self.has_weight_keys[dg]:
            weight = input_data[f"{key}.weights"]
        elif dg in self._weighted_sequence_groups:
            return None
        else:
            weight = torch.ones_like(input_data[f"{key}.values"], dtype=torch.float32)
        if key not in self.mean_pooling_keys[dg]:
            return weight
        if key in self.sequence_mulval_sparse_keys[dg]:
            lengths = input_data[f"{key}.key_lengths"]
        elif key in self._sequence_keys:
            lengths = torch.ones_like(weight, dtype=torch.int32)
        else:
            return _normalize_weight(weight, input_data[f"{key}.lengths"])
        # A trailing empty bag keeps segment_reduce valid for zero-step batches.
        return _normalize_weight(weight, torch.nn.functional.pad(lengths, (0, 1)))

    def _pack_sparse_features(
        self,
        dg: str,
        keys: List[str],
        values: List[torch.Tensor],
        lengths: List[torch.Tensor],
        weights: List[torch.Tensor],
        suffix: str = "",
    ) -> Dict[str, KeyedJaggedTensor]:
        """Split weighted IDs only for groups with weighted sequence features."""
        result = {}
        split = len(keys) - len(weights)
        if split:
            ids = torch.cat(values[:split])
            if (
                self.sparse_pool is not None
                and dg not in self._passthrough_groups
                and not self._is_input_tile_enabled
                and not self._is_input_tile_emb_enabled
                and not suffix
                and not weights
            ):
                ids = self.sparse_pool.stage(dg, ids)
            result[dg + suffix] = KeyedJaggedTensor(
                keys=keys[:split],
                values=ids,
                lengths=torch.cat(lengths[:split]),
                stride=lengths[0].size(0),
                length_per_key=[x.numel() for x in values[:split]],
            )
        if weights:
            name = dg + "_weighted" if dg in self._weighted_sequence_groups else dg
            result[name + suffix] = KeyedJaggedTensor(
                keys=keys[split:],
                values=torch.cat(values[split:]),
                lengths=torch.cat(lengths[split:]),
                weights=torch.cat(weights),
                stride=lengths[split].size(0),
                length_per_key=[x.numel() for x in values[split:]],
            )
        return result

    def _to_sparse_features(
        self, input_data: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, KeyedJaggedTensor], Dict[str, KeyedJaggedTensor]]:
        """Convert to batch sparse features.

        Args:
            input_data (dict): input tensor dict.

        Returns:
            sparse_features: a dict of KeyedJaggedTensor .
            sequence_mulval_lengths: a dict of KeyedJaggedTensor,
                kjt.values is key_lengths, kjt.lengths is seq_lengths.
        """
        sparse_features = {}
        sequence_mulval_lengths = {}
        for dg, keys in self.sparse_keys.items():
            values = []
            lengths = []
            weights = []
            mulval_keys = []
            mulval_seq_lengths = []
            mulval_key_lengths = []

            dg_has_weight_keys = self.has_weight_keys[dg]
            dg_sequence_mulval_sparse_keys = self.sequence_mulval_sparse_keys[dg]
            for key in keys:
                values.append(input_data[f"{key}.values"])
                length = input_data[f"{key}.lengths"]
                if key in self._hard_search_input_tile_features:
                    sequence = self._hard_search_input_tile_features[key]
                    length = _pad_hard_search_input_tile_lengths(
                        length, input_data[f"{sequence}__inverse_indices"]
                    )
                if key in dg_sequence_mulval_sparse_keys:
                    # for multi-value sequence we flatten the sequence first
                    seq_length = length
                    key_length = input_data[f"{key}.key_lengths"]
                    # TODO: remove to_float when segment_reduce support int values
                    length = torch.segment_reduce(
                        key_length.float(), "sum", lengths=seq_length
                    ).to(length.dtype)
                    mulval_keys.append(key)
                    mulval_seq_lengths.append(seq_length)
                    mulval_key_lengths.append(key_length)
                lengths.append(length)
                if dg_has_weight_keys:
                    weight = self._get_sparse_weight(input_data, dg, key)
                    if weight is None:
                        continue
                    weights.append(weight)

            sparse_features.update(
                self._pack_sparse_features(dg, keys, values, lengths, weights)
            )
            if len(mulval_keys) > 0:
                sequence_mulval_length = KeyedJaggedTensor(
                    keys=mulval_keys,
                    values=torch.cat(mulval_key_lengths, dim=-1),
                    lengths=torch.cat(mulval_seq_lengths, dim=-1),
                    stride=mulval_seq_lengths[0].size(0),
                    length_per_key=[x.numel() for x in mulval_key_lengths],
                )
                sequence_mulval_lengths[dg] = sequence_mulval_length
        return sparse_features, sequence_mulval_lengths

    def _to_dense_features_user1_itemb(
        self, input_data: Dict[str, torch.Tensor]
    ) -> Dict[str, KeyedTensor]:
        """Convert to batch dense features user_bs = 1 and item_bs = B.

        User feature and item feature use separate KeyedTensor because
            user and item with different batch_size.
        User feature use batch_size = 1 with suffix _user.
        Item feature use batch_size = actual batch size with suffix _item.

        Args:
            input_data (dict): input tensor dict.

        Returns:
            a dict of KeyedTensor.
        """
        dense_features = {}
        for dg, keys in self.dense_keys.items():
            values_item = []
            keys_item = []
            length_per_key_item = []
            values_user = []
            keys_user = []
            length_per_key_user = []
            for index, key in enumerate(keys):
                if key in self.user_feats:
                    values_user.append(input_data[f"{key}.values"])
                    keys_user.append(key)
                    length_per_key_user.append(self.dense_length_per_key[dg][index])
                else:
                    value = input_data[f"{key}.values"]
                    if key in self._hard_search_input_tile_features:
                        sequence = self._hard_search_input_tile_features[key]
                        value = value.index_select(
                            0, input_data[f"{sequence}__inverse_indices"]
                        )
                    values_item.append(value)
                    keys_item.append(key)
                    length_per_key_item.append(self.dense_length_per_key[dg][index])
            if len(keys_user) > 0:
                dense_feature_user = KeyedTensor(
                    keys=keys_user,
                    length_per_key=length_per_key_user,
                    values=torch.cat(values_user, dim=-1),
                )
                dense_features[dg + "_user"] = dense_feature_user
            if len(keys_item) > 0:
                dense_feature_item = KeyedTensor(
                    keys=keys_item,
                    length_per_key=length_per_key_item,
                    values=torch.cat(values_item, dim=-1),
                )
                dense_features[dg] = dense_feature_item
        return dense_features

    def _to_sparse_features_user1tile_itemb(
        self,
        input_data: Dict[str, torch.Tensor],
        tile_size: int,
    ) -> Tuple[Dict[str, KeyedJaggedTensor], Dict[str, KeyedJaggedTensor]]:
        """Convert batch sparse features user_bs = 1 then tile and item_bs = B.

        User feature and item feature use one KeyedJaggedTensor.
        In input data, batch_size of **user** features = **1**, we **tile** it with
        batch_size and combine it with item features into one KeyedJaggedTensor.

        Args:
            input_data (dict): input tensor dict.
            tile_size (int): pre-resolved tile factor.

        Returns:
            sparse_features: a dict of KeyedJaggedTensor .
            sequence_mulval_lengths: a dict of KeyedJaggedTensor,
                kjt.values is key_lengths, kjt.lengths is seq_lengths.
        """
        sparse_features = {}
        sequence_mulval_lengths = {}

        for dg, keys in self.sparse_keys.items():
            values = []
            lengths = []
            weights = []
            mulval_keys = []
            mulval_seq_lengths = []
            mulval_key_lengths = []

            dg_has_weight_keys = self.has_weight_keys[dg]
            dg_sequence_mulval_sparse_keys = self.sequence_mulval_sparse_keys[dg]

            for key in keys:
                value = input_data[f"{key}.values"]
                length = input_data[f"{key}.lengths"]
                if key in self._hard_search_input_tile_features:
                    sequence = self._hard_search_input_tile_features[key]
                    length = _pad_hard_search_input_tile_lengths(
                        length, input_data[f"{sequence}__inverse_indices"]
                    )
                if key in dg_sequence_mulval_sparse_keys:
                    seq_length = length
                    key_length = input_data[f"{key}.key_lengths"]
                    # TODO: remove to_float when segment_reduce support int values
                    length = torch.segment_reduce(
                        key_length.float(), "sum", lengths=seq_length
                    ).to(length.dtype)
                    if key in self.user_feats:
                        seq_length = seq_length.tile(tile_size)
                        key_length = key_length.tile(tile_size)
                    mulval_keys.append(key)
                    mulval_seq_lengths.append(seq_length)
                    mulval_key_lengths.append(key_length)
                if key in self.user_feats:
                    value = value.tile(tile_size)
                    length = length.tile(tile_size)

                values.append(value)
                lengths.append(length)

                if dg_has_weight_keys:
                    weight = self._get_sparse_weight(input_data, dg, key)
                    if weight is None:
                        continue
                    if key in self.user_feats:
                        weight = weight.tile(tile_size)
                    weights.append(weight)

            sparse_features.update(
                self._pack_sparse_features(dg, keys, values, lengths, weights)
            )
            if len(mulval_keys) > 0:
                sequence_mulval_length = KeyedJaggedTensor(
                    keys=mulval_keys,
                    values=torch.cat(mulval_key_lengths, dim=-1),
                    lengths=torch.cat(mulval_seq_lengths, dim=-1),
                    stride=mulval_seq_lengths[0].size(0),
                    length_per_key=[x.numel() for x in mulval_key_lengths],
                )
                sequence_mulval_lengths[dg] = sequence_mulval_length
        return sparse_features, sequence_mulval_lengths

    def _to_sparse_features_user1_itemb(
        self, input_data: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, KeyedJaggedTensor], Dict[str, KeyedJaggedTensor]]:
        """Convert to batch sparse features user_bs = 1 and item_bs = B.

        User feature and item feature use separate KeyedJaggedTensor.  because
            user and item with different batch_size.
        User feature use batch_size = 1 with suffix _user.
        Item feature use batch_size = actual batch size with suffix _item.

        Args:
            input_data (dict): input tensor dict.

        Returns:
            sparse_features: a dict of KeyedJaggedTensor .
            sequence_mulval_lengths: a dict of KeyedJaggedTensor,
                kjt.values is key_lengths, kjt.lengths is seq_lengths.
        """
        sparse_features = {}
        sequence_mulval_lengths = {}

        for dg, keys in self.sparse_keys.items():
            values_item = []
            lengths_item = []
            weights_item = []
            keys_item = []
            mulval_keys_item = []
            mulval_seq_lengths_item = []
            mulval_key_lengths_item = []

            values_user = []
            lengths_user = []
            weights_user = []
            keys_user = []
            mulval_keys_user = []
            mulval_seq_lengths_user = []
            mulval_key_lengths_user = []

            dg_has_weight_keys = self.has_weight_keys[dg]
            dg_sequence_mulval_sparse_keys = self.sequence_mulval_sparse_keys[dg]
            for key in keys:
                value = input_data[f"{key}.values"]
                length = input_data[f"{key}.lengths"]
                if key in self._hard_search_input_tile_features:
                    sequence = self._hard_search_input_tile_features[key]
                    length = _pad_hard_search_input_tile_lengths(
                        length, input_data[f"{sequence}__inverse_indices"]
                    )
                if key in dg_sequence_mulval_sparse_keys:
                    # for multi-value sequence we flatten the sequence first
                    seq_length = length
                    key_length = input_data[f"{key}.key_lengths"]
                    # TODO: remove to_float when segment_reduce support int values
                    length = torch.segment_reduce(
                        key_length.float(), "sum", lengths=seq_length
                    ).to(length.dtype)
                if key in self.user_feats:
                    values_user.append(value)
                    lengths_user.append(length)
                    keys_user.append(key)
                    if key in dg_sequence_mulval_sparse_keys:
                        mulval_keys_user.append(key)
                        # pyre-ignore [61]
                        mulval_seq_lengths_user.append(seq_length)
                        # pyre-ignore [61]
                        mulval_key_lengths_user.append(key_length)
                else:
                    values_item.append(value)
                    lengths_item.append(length)
                    keys_item.append(key)
                    if key in dg_sequence_mulval_sparse_keys:
                        mulval_keys_item.append(key)
                        # pyre-ignore [61]
                        mulval_seq_lengths_item.append(seq_length)
                        # pyre-ignore [61]
                        mulval_key_lengths_item.append(key_length)

                if dg_has_weight_keys:
                    weight = self._get_sparse_weight(input_data, dg, key)
                    if weight is None:
                        continue
                    if key in self.user_feats:
                        weights_user.append(weight)
                    else:
                        weights_item.append(weight)

            if len(keys_user) > 0:
                sparse_features.update(
                    self._pack_sparse_features(
                        dg, keys_user, values_user, lengths_user, weights_user, "_user"
                    )
                )
            if len(keys_item) > 0:
                sparse_features.update(
                    self._pack_sparse_features(
                        dg, keys_item, values_item, lengths_item, weights_item
                    )
                )
            if len(mulval_keys_user) > 0:
                sequence_mulval_length_user = KeyedJaggedTensor(
                    keys=mulval_keys_user,
                    values=torch.cat(mulval_key_lengths_user, dim=-1),
                    lengths=torch.cat(mulval_seq_lengths_user, dim=-1),
                    stride=mulval_seq_lengths_user[0].size(0),
                    length_per_key=[x.numel() for x in mulval_key_lengths_user],
                )
                sequence_mulval_lengths[dg + "_user"] = sequence_mulval_length_user
            if len(mulval_keys_item) > 0:
                sequence_mulval_length_item = KeyedJaggedTensor(
                    keys=mulval_keys_item,
                    values=torch.cat(mulval_key_lengths_item, dim=-1),
                    lengths=torch.cat(mulval_seq_lengths_item, dim=-1),
                    stride=mulval_seq_lengths_item[0].size(0),
                    length_per_key=[x.numel() for x in mulval_key_lengths_item],
                )
                sequence_mulval_lengths[dg] = sequence_mulval_length_item

        return sparse_features, sequence_mulval_lengths

    def dump_parsed_inputs(self, input_data: Dict[str, torch.Tensor]) -> pa.Array:
        """Dump parsed inputs for debug."""
        feature_rows = defaultdict(dict)
        for f in self._features:
            if f.stub_type:
                continue
            if f.is_sparse:
                if f.is_sequence:
                    lengths = input_data[f"{f.name}.lengths"]
                    values = input_data[f"{f.name}.values"].cpu().numpy().astype(str)
                    if f.use_weight:
                        weights = (
                            input_data[f"{f.name}.weights"].cpu().numpy().astype(str)
                        )
                        values = np.char.add(np.char.add(values, ":"), weights)
                    if f.value_dim != 1:
                        key_lengths = input_data[f"{f.name}.key_lengths"].cpu().numpy()
                    else:
                        key_lengths = np.ones_like(values, dtype=np.int32)
                    kl_cnt = 0
                    cnt = 0
                    for i, ll in enumerate(lengths):
                        if ll > 0:
                            cur_kl_cumsum = np.cumsum(key_lengths[kl_cnt : kl_cnt + ll])
                            cur_kl_sum = cur_kl_cumsum[-1]
                            cur_v = map(
                                ",".join,
                                np.split(
                                    values[cnt : cnt + cur_kl_sum], cur_kl_cumsum[:-1]
                                ),
                            )
                            kl_cnt += ll
                            cnt += cur_kl_sum
                        else:
                            cur_v = []
                        # pyre-ignore [16]
                        feature_rows[i][f.name] = f.sequence_delim.join(cur_v)
                else:
                    lengths = input_data[f"{f.name}.lengths"]
                    values = input_data[f"{f.name}.values"].cpu().numpy().astype(str)
                    weights = None
                    if f.use_weight:
                        weights = (
                            input_data[f"{f.name}.weights"].cpu().numpy().astype(str)
                        )
                    cnt = 0
                    for i, ll in enumerate(lengths):
                        cur_v = values[cnt : cnt + ll]
                        if weights is not None:
                            cur_w = weights[cnt : cnt + ll]
                            cur_v = sorted(
                                map(lambda x: f"{x[0]}:{x[1]}", zip(cur_v, cur_w))
                            )
                        cnt += ll
                        feature_rows[i][f.name] = ",".join(cur_v)
            else:
                if f.is_sequence:
                    lengths = input_data[f"{f.name}.lengths"]
                    values = input_data[f"{f.name}.values"].cpu().numpy().astype(str)
                    cnt = 0
                    for i, ll in enumerate(lengths):
                        cur_v = values[cnt : cnt + ll]
                        cnt += ll
                        feature_rows[i][f.name] = f.sequence_delim.join(
                            map(",".join, cur_v)
                        )
                else:
                    values = input_data[f"{f.name}.values"].cpu().numpy().astype(str)
                    for i, cur_v in enumerate(values):
                        feature_rows[i][f.name] = ",".join(cur_v)

        result = []
        for i in range(len(feature_rows)):
            result.append(" | ".join([f"{k}:{v}" for k, v in feature_rows[i].items()]))
        return pa.array(result)

    def _build_fg_name_mapping(self) -> None:
        """Build fg name mapping for RTP FG Compatible."""
        self._rtpfg_to_pyfg_feat_name = {}
        self._rtpfg_to_pyfg_input_name = {}
        self._pyfg_to_rtpfg_input_name = {}
        for feature in self._features:
            if feature.is_grouped_sequence:
                # RTP FG sequence {sequence_name}_{feature_name}
                # Aliyun FG sequence {sequence_name}__{feature_name}
                # We should mapping table input from RTP FG style to Aliyun PyFG style
                # before use pyfg and remapping pyfg outputs to rtp style
                feat_name = feature.name
                fg_feat_name = (
                    feature.sequence_name
                    + "__"
                    + feat_name.removeprefix(f"{feature.sequence_name}_")
                )
                self._rtpfg_to_pyfg_feat_name[feat_name] = fg_feat_name
                for i_name in feature.inputs:
                    fg_i_name = (
                        feature.sequence_name
                        + "__"
                        + i_name.removeprefix(f"{feature.sequence_name}_")
                    )
                    self._rtpfg_to_pyfg_input_name[i_name] = fg_i_name
                    self._pyfg_to_rtpfg_input_name[fg_i_name] = i_name

    def _to_real_input_name(self, x: str) -> str:
        """Mapping input name from PyFG to RTPFG when needed."""
        if self._use_rtp:
            return self._pyfg_to_rtpfg_input_name.get(x, x)
        else:
            return x

    def _to_pyfg_input_name(self, x: str) -> str:
        """Mapping input name from RTPFG to PyFG when needed."""
        if self._use_rtp:
            return self._rtpfg_to_pyfg_input_name.get(x, x)
        else:
            return x

    def _to_pyfg_feat_name(self, x: str) -> str:
        """Mapping feature name from RTPFG to PyFG when needed."""
        if self._use_rtp:
            return self._rtpfg_to_pyfg_feat_name.get(x, x)
        else:
            return x

    def __del__(self) -> None:
        if self._fg_handler:
            self._fg_handler.reset_executor()
