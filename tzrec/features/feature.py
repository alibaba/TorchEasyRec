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

import hashlib
import os
import re
import shutil
from collections import OrderedDict
from copy import copy
from functools import partial
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pyarrow as pa
import pyfg
import torch
from torch import nn
from torchrec.distributed.planner.types import ParameterConstraints
from torchrec.modules.embedding_configs import (
    BaseEmbeddingConfig,
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.mc_modules import (
    DistanceLFU_EvictionPolicy,
    LFU_EvictionPolicy,
    LRU_EvictionPolicy,
    ManagedCollisionModule,
    MCHManagedCollisionModule,
    average_threshold_filter,
    dynamic_threshold_filter,
    probabilistic_threshold_filter,
)
from torchrec.types import DataType

from tzrec.acc.utils import is_hard_search_input_tile
from tzrec.datasets.utils import (
    BASE_DATA_GROUP,
    C_NEG_SAMPLE_MASK,
    C_SAMPLE_MASK,
    NEG_DATA_GROUP,
    DenseData,
    ParsedData,
    SequenceDenseData,
    SequenceSparseData,
    SparseData,
)
from tzrec.modules.dense_embedding_collection import (
    AutoDisEmbeddingConfig,
    DenseEmbeddingConfig,
    MLPDenseEmbeddingConfig,
)
from tzrec.protos import feature_pb2
from tzrec.protos.data_pb2 import FgMode
from tzrec.protos.feature_pb2 import FeatureConfig, SequenceFeature
from tzrec.utils import config_util, dynamicemb_util, env_util, init_util
from tzrec.utils.load_class import get_register_class_meta
from tzrec.utils.logging_util import logger

_FEATURE_CLASS_MAP = {}
_meta_cls = get_register_class_meta(_FEATURE_CLASS_MAP)


MAX_HASH_BUCKET_SIZE = 2**63 - 1
# combiners fg implements. gap_min/gap_max parse but are never accumulated,
# and fg falls back to sum for any other value without warning.
FG_COMBINERS = frozenset({"sum", "mean", "avg", "min", "max", "count"})
SINGLE_INPUT_FEATURE_CLASSES = [
    "IdFeature",
    "RawFeature",
    "TokenizeFeature",
    "CombineFeature",
    "RegexReplaceFeature",
]


def _parse_fg_encoded_sparse_feature_impl(
    name: str,
    feat: pa.Array,
    multival_sep: str = chr(3),
    default_value: Optional[List[int]] = None,
    is_weighted: bool = False,
    use_weight: bool = False,
    is_sequence: bool = False,
    default_weight: float = 0.0,
) -> SparseData:
    """Parse fg encoded sparse feature.

    Args:
        name (str): feature name.
        feat (pa.Array): input feature data.
        multival_sep (str): string separator for multi-val data.
        default_value (list): default value.
        is_weighted (bool): input feature is weighted or not.
        use_weight (bool): output weight of the weighted feature or not.
        is_sequence (bool): validate encoded ID-weight pairs for each step.
        default_weight (float): weight assigned to each filled default ID.

    Returns:
        an instance of SparseData.
    """
    weight_values = None
    if (
        pa.types.is_string(feat.type)
        or pa.types.is_list(feat.type)
        or pa.types.is_map(feat.type)
    ):
        weight = None
        if pa.types.is_string(feat.type) or pa.types.is_list(feat.type):
            if pa.types.is_string(feat.type):
                # dtype = string
                is_empty = pa.compute.equal(feat, pa.scalar(""))
                nulls = pa.nulls(len(feat))
                feat = pa.compute.if_else(is_empty, nulls, feat)
                feat = pa.compute.split_pattern(feat, multival_sep)
            elif pa.types.is_list(feat.type):
                # dtype = list<int> or others can cast to list<int>
                if default_value is not None:
                    is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
                    nulls = pa.nulls(len(feat))
                    feat = pa.compute.if_else(is_empty, nulls, feat)
            if is_weighted:
                assert pa.types.is_string(feat.values.type)
                fw = pa.compute.split_pattern(feat.values, ":")
                if is_sequence and np.any(
                    pa.compute.list_value_length(fw).to_numpy() != 2
                ):
                    raise ValueError(f"{name} expects one ID:weight pair per value.")
                weight = pa.ListArray.from_arrays(
                    feat.offsets, fw.values[1::2], mask=feat.is_null()
                )
                feat = pa.ListArray.from_arrays(
                    feat.offsets, fw.values[::2], mask=feat.is_null()
                )
        else:
            # dtype = map<int,float> or others can cast to map<int,float>
            if is_weighted:
                weight = pa.ListArray.from_arrays(
                    feat.offsets, feat.items, mask=feat.is_null()
                )
            feat = pa.ListArray.from_arrays(
                feat.offsets, feat.keys, mask=feat.is_null()
            )

        if not use_weight:
            weight = None

        feat = feat.cast(pa.list_(pa.int64()), safe=False)
        if weight is not None:
            weight = weight.cast(pa.list_(pa.float32()), safe=False)

        if default_value is not None:
            feat = feat.fill_null(default_value)
            if weight is not None:
                weight = weight.fill_null([default_weight] * len(default_value))

        feat_values = feat.values.to_numpy()
        feat_offsets = feat.offsets.to_numpy()
        feat_lengths = feat_offsets[1:] - feat_offsets[:-1]
        if weight is not None:
            weight_values = weight.values.to_numpy()
    elif pa.types.is_integer(feat.type):
        assert not is_weighted
        # dtype = int
        if default_value is not None:
            feat = feat.cast(pa.int64()).fill_null(default_value[0])
            feat_values = feat.to_numpy()
            feat_lengths = np.ones_like(feat_values, np.int32)
        else:
            feat_values = feat.drop_null().cast(pa.int64()).to_numpy()
            feat_lengths = 1 - feat.is_null().cast(pa.int32()).to_numpy()
    else:
        raise ValueError(
            f"{name} only support str|int|list<int>|map<int,double> dtype input, "
            f"but get {feat.type}."
        )
    return SparseData(name, feat_values, feat_lengths, weights=weight_values)


def _parse_fg_encoded_dense_feature_impl(
    name: str,
    feat: pa.Array,
    multival_sep: str = chr(3),
    default_value: Optional[List[float]] = None,
) -> DenseData:
    """Parse fg encoded dense feature.

    Args:
        name (str): feature name.
        feat (npt.NDArray): input feature data.
        multival_sep (str): string separator for multi-val data.
        default_value (list): default value.

    Returns:
        an instance of DenseData.
    """
    if pa.types.is_string(feat.type):
        # dtype = string
        if default_value is not None:
            is_empty = pa.compute.equal(feat, pa.scalar(""))
            feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
            feat = feat.fill_null(multival_sep.join(map(str, default_value)))
        list_feat = pa.compute.split_pattern(feat, multival_sep)
        list_feat = list_feat.cast(pa.list_(pa.float32()), safe=False)
        feat_values = np.stack(list_feat.to_numpy(zero_copy_only=False))
    elif pa.types.is_list(feat.type):
        # dtype = list<float> or others can cast to list<float>
        feat = feat.cast(pa.list_(pa.float32()), safe=False)
        if default_value is not None:
            is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
            feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
            feat = feat.fill_null(default_value)
        feat_values = np.stack(feat.to_numpy(zero_copy_only=False))
    elif pa.types.is_integer(feat.type) or pa.types.is_floating(feat.type):
        # dtype = int or float
        feat = feat.cast(pa.float32(), safe=False)
        if default_value is not None:
            feat = feat.fill_null(default_value[0])
        feat_values = feat.to_numpy()[:, np.newaxis]
    else:
        raise ValueError(
            f"{name} only support str|int|float|list<float> dtype input,"
            f" but get {feat.type}."
        )
    return DenseData(name, feat_values)


def _trim_empty_sequence_placeholders(
    key_lengths: np.ndarray, seq_lengths: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop the zero-length placeholder items pyfg emits for empty values.

    With an empty default value pyfg can emit one zero key length for an empty
    row placeholder or for an empty item. The values buffer already omits them,
    so key lengths and row lengths are realigned.

    Args:
        key_lengths: per-item value counts from pyfg.
        seq_lengths: per-row item counts from pyfg.

    Returns:
        Tuple of trimmed ``(key_lengths, seq_lengths)``.
    """
    if key_lengths.size == 0:
        return key_lengths, seq_lengths
    positive = key_lengths > 0
    if bool(np.all(positive)):
        return key_lengths, seq_lengths
    # newer pyfg stores one key length per item; older layouts pad empty rows
    counts = np.maximum(seq_lengths, 1)
    if key_lengths.size == int(seq_lengths.sum()):
        counts = seq_lengths
    row_ids = np.repeat(np.arange(seq_lengths.size), counts)
    trimmed_seq_lengths = np.bincount(
        row_ids[positive], minlength=seq_lengths.size
    ).astype(seq_lengths.dtype, copy=False)
    return key_lengths[positive], trimmed_seq_lengths


def _parse_fg_encoded_sequence_sparse_feature_impl(
    name: str,
    feat: pa.Array,
    sequence_delim: str = ";",
    multival_sep: str = chr(3),
    default_value: Optional[List[int]] = None,
    is_weighted: bool = False,
    use_weight: bool = False,
    value_dim: int = 0,
    default_weight: float = 0.0,
) -> SequenceSparseData:
    """Parse fg encoded sequence sparse feature.

    Args:
        name (str): feature name.
        feat (pa.Array): input feature data.
        sequence_delim (str): sequence delimiter.
        multival_sep (str): string separator for multi-val data.
        default_value (list): default IDs.
        is_weighted (bool): parse a map or ID-weight pairs for each sequence element.
        use_weight (bool): keep weights for pooling.
        value_dim (int): a value of one requires exactly one ID per step.
        default_weight (float): weight assigned to each filled default ID.

    Returns:
        an instance of SequenceSparseFeature.
    """
    if is_weighted:
        if pa.types.is_string(feat.type):
            feat = pa.compute.split_pattern(
                pa.compute.if_else(pa.compute.equal(feat, ""), None, feat),
                sequence_delim,
            )
        if not pa.types.is_list(feat.type):
            raise ValueError(f"{name} expects a list of weighted bags.")
        if default_value is not None:
            is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
            feat = pa.compute.if_else(is_empty, None, feat).fill_null([None])
        list_feat = pa.compute.list_flatten(feat)
        if value_dim == 1 and default_value and pa.types.is_map(list_feat.type):
            offsets = list_feat.offsets
            empty = pa.compute.equal(offsets[1:], offsets[:-1])
            list_feat = pa.compute.if_else(empty, None, list_feat)
        parsed_feat = _parse_fg_encoded_sparse_feature_impl(
            name,
            list_feat,
            multival_sep=multival_sep,
            default_value=default_value,
            is_weighted=True,
            use_weight=use_weight,
            default_weight=default_weight,
            is_sequence=True,
        )
        if value_dim == 1 and np.any(parsed_feat.lengths != 1):
            raise ValueError(
                f"{name} expects one ID per step. "
                "Set value_dim: 0 for multi-value or empty bags."
            )
        return SequenceSparseData(
            name,
            parsed_feat.values,
            parsed_feat.lengths,
            pa.compute.list_value_length(feat).fill_null(0).to_numpy(),
            parsed_feat.weights,
        )
    if pa.types.is_string(feat.type):
        # dtype = string
        is_empty = pa.compute.equal(feat, pa.scalar(""))
        feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
        if default_value is not None:
            feat = feat.fill_null(multival_sep.join(map(str, default_value)))
        list_seq_feat = pa.compute.split_pattern(feat, sequence_delim)
        list_feat = pa.compute.split_pattern(list_seq_feat.values, multival_sep)
        seq_offsets = list_seq_feat.offsets.to_numpy()
        seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
        feat_values = list_feat.values.cast(pa.int64()).to_numpy()
        feat_offsets = list_feat.offsets.to_numpy()
        feat_lengths = feat_offsets[1:] - feat_offsets[:-1]
    elif pa.types.is_list(feat.type):
        if pa.types.is_list(feat.type.value_type):
            # dtype = list<list<int>> or others can cast to list<list<int>>
            feat = feat.cast(pa.list_(pa.list_(pa.int64())), safe=False)
            if default_value is not None:
                is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
                feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
                feat = feat.fill_null([default_value])
            seq_offsets = feat.offsets.to_numpy()
            seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
            feat_values = feat.values.values.to_numpy()
            feat_offsets = feat.values.offsets.to_numpy()
            feat_lengths = feat_offsets[1:] - feat_offsets[:-1]
        else:
            # dtype = list<int> or others can cast to list<int>
            feat = feat.cast(pa.list_(pa.int64()), safe=False)
            if default_value is not None:
                is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
                feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
                feat = feat.fill_null(default_value)
            seq_offsets = feat.offsets.to_numpy()
            seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
            feat_values = feat.values.to_numpy()
            feat_lengths = np.ones_like(feat_values, dtype=np.int32)
    else:
        raise ValueError(
            f"{name} only support str|list<int>|list<list<int>> dtype input,"
            f" but get {feat.type}."
        )
    return SequenceSparseData(name, feat_values, feat_lengths, seq_lengths)


def _parse_fg_encoded_sequence_dense_feature_impl(
    name: str,
    feat: pa.Array,
    sequence_delim: str = ";",
    multival_sep: str = chr(3),
    value_dim: int = 1,
    default_value: Optional[List[float]] = None,
) -> SequenceDenseData:
    """Parse fg encoded sequence dense feature.

    Args:
        name (str): feature name.
        feat (pa.Array): input feature data.
        sequence_delim (str): sequence delimiter.
        multival_sep (str): string separator for multi-val data.
        value_dtype (pa.DataType): value dtype.
        value_dim (int): value dimension.
        default_value (list): default value.

    Returns:
        an instance of SequenceSparseFeature.
    """
    if pa.types.is_string(feat.type):
        is_empty = pa.compute.equal(feat, pa.scalar(""))
        feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
        if default_value is not None:
            feat = feat.fill_null(multival_sep.join(map(str, default_value)))
        list_seq_feat = pa.compute.split_pattern(feat, sequence_delim)
        list_feat = pa.compute.split_pattern(list_seq_feat.values, multival_sep)
        seq_offsets = list_seq_feat.offsets.to_numpy()
        seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
        feat_values = (
            list_feat.values.cast(pa.float32(), safe=False)
            .to_numpy()
            .reshape(-1, value_dim)
        )
    elif pa.types.is_list(feat.type):
        if pa.types.is_list(feat.type.value_type):
            # dtype = list<list<float>> or others can cast to list<list<float>>
            feat = feat.cast(pa.list_(pa.list_(pa.float32())), safe=False)
            if default_value is not None:
                is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
                feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
                feat = feat.fill_null([default_value])
            seq_offsets = feat.offsets.to_numpy()
            seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
            feat_values = feat.values.values.to_numpy().reshape(-1, value_dim)
        else:
            # dtype = list<float> or others can cast to list<float>
            feat = feat.cast(pa.list_(pa.float32()), safe=False)
            if default_value is not None:
                is_empty = pa.compute.equal(pa.compute.list_value_length(feat), 0)
                feat = pa.compute.if_else(is_empty, pa.nulls(len(feat)), feat)
                feat = feat.fill_null(default_value)
            seq_offsets = feat.offsets.to_numpy()
            seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
            feat_values = feat.values.to_numpy().reshape(-1, value_dim)
    else:
        raise ValueError(
            f"{name} only support str|list<float>|list<float<float>> dtype input,"
            f" but get {feat.type}."
        )
    return SequenceDenseData(name, feat_values, seq_lengths)


def _dtype_str_to_data_type(data_type_str: str) -> DataType:
    if data_type_str == "FP32":
        data_type = DataType.FP32
    elif data_type_str == "FP16":
        data_type = DataType.FP16
    else:
        raise ValueError(
            "Embedding only support FP32 and FP16 now, "
            f"[{data_type_str}] is not supported."
        )
    return data_type


def build_embedding_constraints(
    constraints_cfg: feature_pb2.ParameterConstraints,
) -> ParameterConstraints:
    """Build ParameterConstraints for embedding parameter."""
    constraints = ParameterConstraints(
        sharding_types=list(constraints_cfg.sharding_types)
        if len(constraints_cfg.sharding_types) > 0
        else None,
        compute_kernels=list(constraints_cfg.compute_kernels)
        if len(constraints_cfg.compute_kernels) > 0
        else None,
    )
    if constraints_cfg.HasField("pooling_factor"):
        constraints.pooling_factors = [constraints_cfg.pooling_factor]
    if constraints_cfg.HasField("unique_id_factor"):
        constraints.unique_id_factor = constraints_cfg.unique_id_factor
    return constraints


class InvalidFgInputError(Exception):
    """Invalid Feature side inputs exception."""

    pass


class BaseFeature(object, metaclass=_meta_cls):
    """Base feature class.

    Args:
        feature_config (FeatureConfig): a instance of feature config.
        fg_mode (FgMode): input data fg mode.
        fg_encoded_multival_sep (str, optional): multival_sep when fg_mode=FG_NONE
        sequence_name (str): sequence group name.
        sequence_delim (str): separator for sequence feature.
        sequence_length (int): max sequence length.
        sequence_pk (str): sequence primary key name for serving.
        sequence_entity (str, optional): FeatureStore entity for serving.
        hard_search_key (str, optional): Candidate item field for sequence filtering.
    """

    def __init__(
        self,
        feature_config: FeatureConfig,
        fg_mode: FgMode = FgMode.FG_NONE,
        fg_encoded_multival_sep: Optional[str] = None,
        is_sequence: bool = False,
        sequence_name: Optional[str] = None,
        sequence_delim: Optional[str] = None,
        sequence_length: Optional[int] = None,
        sequence_pk: Optional[str] = None,
        sequence_entity: Optional[str] = None,
        hard_search_key: Optional[str] = None,
        **kwargs,
    ) -> None:
        fc_type = feature_config.WhichOneof("feature")
        self._feature_config = feature_config
        self.config = getattr(self._feature_config, fc_type)

        self.fg_mode = fg_mode

        self._fg_op = None
        self._is_neg = False
        self._is_sparse = None
        self._is_weighted = False
        self._use_weight = False
        self._in_weighted_group = False
        self._is_user_feat = None
        self._is_hard_search_feat = hard_search_key is not None
        self._data_group = BASE_DATA_GROUP
        self._inputs = None
        self._side_inputs = None
        self._vocab_list = None
        self._vocab_dict = None
        self._default_value: Optional[str] = None
        self._is_sequence = is_sequence
        self._is_grouped_seq = False

        # for sequence feature
        self._underline = "_" if env_util.use_rtp() else "__"
        self.sequence_name: Optional[str] = None
        self.sequence_delim: Optional[str] = None
        self.sequence_length: Optional[int] = None
        self.sequence_pk: Optional[str] = None
        self.sequence_entity: Optional[str] = None
        self.hard_search_key = hard_search_key
        if is_sequence:
            if sequence_name is None:
                self.sequence_delim = self.config.sequence_delim
                self.sequence_length = self.config.sequence_length
            else:
                self._is_sequence = True
                self._is_grouped_seq = True
                self.sequence_name = sequence_name
                self.sequence_delim = sequence_delim
                self.sequence_length = sequence_length
                if not sequence_pk:
                    self.sequence_pk = f"user:{sequence_name}"
                else:
                    self.sequence_pk = sequence_pk
                if sequence_entity == "":
                    raise ValueError(
                        f"sequence_entity for {sequence_name} must be non-empty."
                    )
                self.sequence_entity = sequence_entity

        if is_sequence and (
            self.sequence_length is None or not 0 <= self.sequence_length <= 2**31 - 1
        ):
            raise ValueError(
                f"Sequence feature {self.name} requires a nonnegative int32 "
                "sequence_length."
            )

        if hard_search_key is not None:
            if not self._is_grouped_seq or not self.sequence_name:
                raise ValueError(
                    "hard_search_key is only supported on a sequence group."
                )
            if env_util.use_rtp():
                raise ValueError("hard_search_key is not supported with USE_RTP=1.")
            if re.fullmatch(r"item:[^:\s]+", hard_search_key) is None:
                raise ValueError(
                    f"hard_search_key for {self.sequence_name} must be item:<field>."
                )
            if self.sequence_length == 0:
                raise ValueError(
                    f"hard_search_key for {self.sequence_name} requires a positive "
                    "sequence_length."
                )

        # for fg encoded data
        self._fg_encoded_kwargs = {}
        self._fg_encoded_multival_sep = fg_encoded_multival_sep or chr(3)
        if self.fg_mode == FgMode.FG_NONE:
            if self.config.HasField("fg_encoded_default_value"):
                self._fg_encoded_kwargs["default_value"] = (
                    self.fg_encoded_default_value()
                )
            elif self.config.use_mask:
                try:
                    self._fg_encoded_kwargs["default_value"] = (
                        self.fg_encoded_default_value()
                    )
                except Exception:
                    raise RuntimeError(
                        f"when use mask, you should set fg_encoded_default_value"
                        f" for {self.name}"
                    ) from None
            self._fg_encoded_kwargs["multival_sep"] = self._fg_encoded_multival_sep

        if self.fg_mode == FgMode.FG_NORMAL:
            self.init_fg()

    @property
    def name(self) -> str:
        """Feature name."""
        return f"{self.grouped_sequence_prefix}{self.config.feature_name}"

    @property
    def is_neg(self) -> bool:
        """Feature is negative sampled or not."""
        return self._is_neg

    @is_neg.setter
    def is_neg(self, value: bool) -> None:
        """Feature is negative sampled or not."""
        self._is_neg = value
        self._data_group = NEG_DATA_GROUP

    @property
    def data_group(self) -> str:
        """Data group for the feature."""
        return self._data_group

    @data_group.setter
    def data_group(self, data_group: str) -> None:
        """Data group for the feature."""
        self._data_group = data_group

    @property
    def feature_config(self) -> FeatureConfig:
        """Feature config for the feature."""
        return self._feature_config

    @feature_config.setter
    def feature_config(self, feature_config: FeatureConfig) -> None:
        """Feature config for the feature."""
        fc_type = feature_config.WhichOneof("feature")
        self._feature_config = feature_config
        self.config = getattr(self._feature_config, fc_type)

    @property
    def is_hard_search_feat(self) -> bool:
        """Whether the feature depends on a candidate-specific hard-search sequence."""
        return self._is_hard_search_feat

    @property
    def is_user_feat(self) -> bool:
        """Feature is user side or not."""
        if self.is_hard_search_feat:
            return False
        if self._is_user_feat is None:
            # legacy without dag, we may not set is_user_feat
            if self.is_grouped_sequence:
                try:
                    side_inputs = self.side_inputs
                except InvalidFgInputError:
                    return True
                return all(
                    side in ("user", "const") or self._is_sequence_input(side, name)
                    for side, name in side_inputs
                )
            for side, _ in self.side_inputs:
                if side != "user":
                    return False
            return True
        else:
            return self._is_user_feat

    @is_user_feat.setter
    def is_user_feat(self, value: bool) -> None:
        """Feature is user side or not."""
        self._is_user_feat = value

    @property
    def value_dim(self) -> int:
        """Fg value dimension of the feature."""
        raise NotImplementedError

    @property
    def output_dim(self) -> int:
        """Output dimension of the feature after embedding."""
        raise NotImplementedError

    @property
    def is_sparse(self) -> bool:
        """Feature is sparse or dense."""
        if self._is_sparse is None:
            self._is_sparse = False
        return self._is_sparse

    @property
    def is_sequence(self) -> bool:
        """Feature is sequence or not."""
        return self._is_sequence

    @property
    def _allows_empty_sequence_default(self) -> bool:
        """Whether this sequence feature may keep an empty default value."""
        return self.is_sequence and self.is_passthrough and not self.stub_type

    @property
    def has_empty_sequence_default(self) -> bool:
        """Whether an empty sequence value parses as zero-length rows."""
        return self._allows_empty_sequence_default and not self.default_value

    @property
    def default_value(self) -> str:
        """Effective default value for the feature."""
        default_value = self._default_value
        if default_value is None:
            val = getattr(self.config, "default_value", "0")
            if self.is_sequence and not val:
                if self._allows_empty_sequence_default:
                    default_value = val
                else:
                    logger.warning(
                        f"Sequence{self.__class__.__name__}[{self.name}] "
                        "not support empty default value now. reset to zero."
                    )
                    default_value = "0"
            else:
                default_value = val
            self._default_value = default_value
        return default_value

    @property
    def is_grouped_sequence(self) -> bool:
        """Feature is grouped sequence or not."""
        return self._is_grouped_seq

    @property
    def grouped_sequence_prefix(self) -> str:
        """Flatten prefix ``<sequence_name><_underline>``; empty if not grouped."""
        return f"{self.sequence_name}{self._underline}" if self._is_grouped_seq else ""

    @property
    def is_weighted(self) -> bool:
        """Feature is weighted id feature or not."""
        return self._is_weighted

    @property
    def use_weight(self) -> bool:
        """Weight of the weighted id feature is used in embedding or not."""
        return self._use_weight

    @property
    def has_embedding(self) -> bool:
        """Feature has embedding or not."""
        if self.is_sparse:
            return True
        else:
            return self._dense_emb_type is not None

    @property
    def is_passthrough(self) -> bool:
        """Whether the model consumes the integer FG output without a lookup."""
        return self.is_sparse and not self.has_embedding

    @property
    def pooling_type(self) -> PoolingType:
        """Get embedding pooling type."""
        pooling_type = self.config.pooling.upper()
        assert pooling_type in {"SUM", "MEAN"}, "available pooling type is SUM | MEAN"
        return getattr(PoolingType, pooling_type)

    @property
    def num_embeddings(self) -> int:
        """Get embedding row count."""
        raise NotImplementedError

    @property
    def _embedding_dim(self) -> int:
        if self.has_embedding:
            assert self.config.embedding_dim > 0, (
                f"embedding_dim of {self.__class__.__name__}[{self.name}] "
                "should be greater than 0."
            )
        return self.config.embedding_dim

    @property
    def _dense_emb_type(self) -> Optional[str]:
        return None

    @property
    def emb_bag_config(self) -> Optional[EmbeddingBagConfig]:
        """Get EmbeddingBagConfig of the feature."""
        if self.is_sparse and self.has_embedding:
            embedding_name = self.config.embedding_name or f"{self.name}_emb"
            init_fn = None
            if self.config.HasField("init_fn"):
                init_fn = init_util.create_init_fn(self.config.init_fn)
            pooling = self.pooling_type
            need_weight = self._use_weight
            if self._in_weighted_group and pooling == PoolingType.MEAN:
                # DataParser normalizes the per-sample weights of a mean pooled
                # feature to sum to one per bag, so mean is done by sum pooling
                # over them. eager EmbeddingBag does not support per_sample_weights
                # with mean, and the mean divisor of the training and the inference
                # kernel differ, so keeping mean would make them disagree.
                pooling = PoolingType.SUM
                need_weight = True
            emb_bag_config = EmbeddingBagConfig(
                num_embeddings=self.num_embeddings,
                embedding_dim=self._embedding_dim,
                name=embedding_name,
                feature_names=[self.name],
                pooling=pooling,
                init_fn=init_fn,
                data_type=_dtype_str_to_data_type(self.config.data_type),
            )
            # pyre-ignore [16]
            emb_bag_config.trainable = self.config.trainable
            # pyre-ignore [16]
            emb_bag_config.use_dynamicemb = hasattr(
                self.config, "dynamicemb"
            ) and self.config.HasField("dynamicemb")
            # pyre-ignore [16]
            emb_bag_config.is_weighted = need_weight
            return emb_bag_config
        else:
            return None

    @property
    def emb_config(self) -> Optional[EmbeddingConfig]:
        """Get EmbeddingConfig of the feature."""
        if self.is_sparse and self.has_embedding:
            embedding_name = self.config.embedding_name or f"{self.name}_emb"
            init_fn = None
            if self.config.HasField("init_fn"):
                init_fn = init_util.create_init_fn(self.config.init_fn)
            emb_config = EmbeddingConfig(
                num_embeddings=self.num_embeddings,
                embedding_dim=self._embedding_dim,
                name=embedding_name,
                feature_names=[self.name],
                init_fn=init_fn,
                data_type=_dtype_str_to_data_type(self.config.data_type),
            )
            # pyre-ignore [16]
            emb_config.trainable = self.config.trainable
            # pyre-ignore [16]
            emb_config.use_dynamicemb = hasattr(
                self.config, "dynamicemb"
            ) and self.config.HasField("dynamicemb")
            return emb_config
        else:
            return None

    @property
    def dense_emb_config(
        self,
    ) -> Optional[DenseEmbeddingConfig]:
        """Get DenseEmbeddingConfig of the feature."""
        if self._dense_emb_type:
            dense_emb_config = getattr(self.config, self._dense_emb_type)

            if self._dense_emb_type == "autodis":
                assert self.value_dim <= 1, (
                    "autodis embedding do not support"
                    f" feature [{self.name}] with value_dim > 1 now."
                )
                return AutoDisEmbeddingConfig(
                    embedding_dim=self._embedding_dim,
                    n_channels=dense_emb_config.num_channels,
                    temperature=dense_emb_config.temperature,
                    keep_prob=dense_emb_config.keep_prob,
                    feature_names=[self.name],
                )
            elif self._dense_emb_type == "mlp":
                return MLPDenseEmbeddingConfig(
                    embedding_dim=self._embedding_dim,
                    feature_names=[self.name],
                    value_dim=self.value_dim,
                )

        return None

    def mc_module(self, device: torch.device) -> Optional[ManagedCollisionModule]:
        """Get ManagedCollisionModule."""
        if self.is_sparse and self.has_embedding:
            if hasattr(self.config, "zch") and self.config.HasField("zch"):
                evict_type = self.config.zch.WhichOneof("eviction_policy")
                evict_config = getattr(self.config.zch, evict_type)
                threshold_filtering_func = None
                if self.config.zch.HasField("threshold_filtering_func"):
                    threshold_filtering_func = eval(
                        self.config.zch.threshold_filtering_func,
                        {
                            "partial": partial,
                            "nn": nn,
                            "torch": torch,
                            "average_threshold_filter": average_threshold_filter,
                            "dynamic_threshold_filter": dynamic_threshold_filter,
                            "probabilistic_threshold_filter": (
                                probabilistic_threshold_filter
                            ),
                        },
                    )
                if evict_type == "lfu":
                    eviction_policy = LFU_EvictionPolicy(
                        threshold_filtering_func=threshold_filtering_func
                    )
                elif evict_type == "lru":
                    eviction_policy = LRU_EvictionPolicy(
                        decay_exponent=evict_config.decay_exponent,
                        threshold_filtering_func=threshold_filtering_func,
                    )
                elif evict_type == "distance_lfu":
                    eviction_policy = DistanceLFU_EvictionPolicy(
                        decay_exponent=evict_config.decay_exponent,
                        threshold_filtering_func=threshold_filtering_func,
                    )
                else:
                    raise ValueError("Unknown evict policy type: {evict_type}")
                return MCHManagedCollisionModule(
                    zch_size=self.config.zch.zch_size,
                    device=device,
                    eviction_interval=self.config.zch.eviction_interval,
                    eviction_policy=eviction_policy,
                )
        return None

    @property
    def inputs(self) -> List[str]:
        """Input field names."""
        if not self._inputs:
            if self.fg_mode in [FgMode.FG_NONE, FgMode.FG_BUCKETIZE]:
                self._inputs = [self.name]
            else:
                self._inputs = [v for _, v in self.side_inputs]
        return self._inputs

    def _is_sequence_input(self, side: str, name: str) -> bool:
        """Whether an input is sequence-typed at the FG handler interface.

        Rule: explicit ``sequence_fields`` wins; else single-input class
        auto-marks (with ``side != 'feature'``); else multi-input
        item-side default.

        ``name`` may be either the raw input name or its grouped-sequence
        prefixed form; the prefix is stripped internally.
        """
        if not self.is_sequence:
            return False
        if self._is_grouped_seq and self.sequence_name:
            prefix = self.grouped_sequence_prefix
            if name.startswith(prefix):
                name = name[len(prefix) :]
        if (
            hasattr(self.config, "sequence_fields")
            and len(self.config.sequence_fields) > 0
        ):
            return name in self.config.sequence_fields
        if self.__class__.__name__ in SINGLE_INPUT_FEATURE_CLASSES:
            return side != "feature"
        return side == "item"

    def _need_seq_prefix(self, side: str, name: str) -> bool:
        """Check input fields should add prefix of group sequence or not."""
        return self._is_grouped_seq and self._is_sequence_input(side, name)

    @property
    def side_inputs(self) -> List[Tuple[str, str]]:
        """Input field names with side."""
        if self._side_inputs is None:
            side_inputs = self._build_side_inputs()
            if not side_inputs:
                raise InvalidFgInputError(
                    f"{self.__class__.__name__}[{self.name}] must have fg "
                    f"input names, e.g., item:cat_a."
                )
            self._side_inputs = []
            for x in side_inputs:
                if not (
                    len(x) == 2
                    and x[0] in ["user", "item", "context", "feature", "const"]
                ):
                    raise InvalidFgInputError(
                        f"{self.__class__.__name__}[{self.name}] must have valid fg "
                        f"input names, e.g., item:cat_a, but got {x}."
                    )
                side, name = x[0], x[1]
                seq_prefix = (
                    self.grouped_sequence_prefix
                    if self._need_seq_prefix(side, name)
                    else ""
                )
                self._side_inputs.append((side, f"{seq_prefix}{name}"))
        return self._side_inputs

    @property
    def sequence_input_names(self) -> List[str]:
        """A subset of ``self.inputs`` that are sequence inputs at the FG handler.

        Returns ``[self.name]`` for ``FG_NONE`` / ``FG_BUCKETIZE``; the
        grouped-sequence-prefixed names that satisfy
        ``_is_sequence_input`` for ``FG_DAG`` / ``FG_NORMAL``. Empty for
        non-sequence features.
        """
        if not self.is_sequence:
            return []
        if self.fg_mode in (FgMode.FG_NONE, FgMode.FG_BUCKETIZE):
            return [self.name]
        return [
            full_name
            for side, full_name in self.side_inputs
            if self._is_sequence_input(side, full_name)
        ]

    @property
    def stub_type(self) -> bool:
        """Only used as fg dag intermediate result or not."""
        if hasattr(self.config, "stub_type") and self.config.HasField("stub_type"):
            return self.config.stub_type
        return False

    def parameter_constraints(
        self, emb_config: Optional[BaseEmbeddingConfig]
    ) -> Optional[ParameterConstraints]:
        """Embedding parameter constraints."""
        const = None
        if self.config.HasField("embedding_constraints"):
            const = build_embedding_constraints(self.config.embedding_constraints)
            # the batch name, like the table config's own feature list
            const.feature_names = [self.name]
        if not (
            hasattr(self.config, "dynamicemb") and self.config.HasField("dynamicemb")
        ):
            return const
        if const is not None and (const.sharding_types or const.compute_kernels):
            raise ValueError(
                f"feature [{self.name}] uses dynamicemb, which fixes its "
                "sharding type and compute kernel; of embedding_constraints "
                "only pooling_factor and unique_id_factor may be set."
            )
        emb_config = emb_config if emb_config is not None else self.emb_config
        assert emb_config is not None
        const = dynamicemb_util.build_dynamicemb_constraints(
            self.config.dynamicemb, emb_config
        )
        if self.config.HasField("embedding_constraints"):
            constraints_cfg = self.config.embedding_constraints
            if constraints_cfg.HasField("pooling_factor"):
                const.pooling_factors = [constraints_cfg.pooling_factor]
            if constraints_cfg.HasField("unique_id_factor"):
                const.unique_id_factor = constraints_cfg.unique_id_factor
        if const is not None:
            # None means a test stands in for an absent dynamicemb
            const.feature_names = [self.name]
        return const

    def _build_side_inputs(self) -> Optional[List[Tuple[str, str]]]:
        """Build input field names with side."""
        return NotImplemented

    def parse(
        self, input_data: Dict[str, pa.Array], is_training: bool = False
    ) -> ParsedData:
        """Parse input data for the feature.

        Args:
            input_data (dict): raw input feature data.
            is_training (bool): is training or not.

        Return:
            parsed feature data.
        """
        if is_training and self.config.use_mask:
            t_input_data = {}
            i = 0
            for name in self.inputs:
                data = input_data[name]
                if i == 0 and not pa.types.is_map(data.type):
                    mask = (
                        input_data[C_NEG_SAMPLE_MASK]
                        if self.is_neg
                        else input_data[C_SAMPLE_MASK]
                    )
                    data = pa.compute.if_else(mask, pa.nulls(len(data)), data)
                    i += 1
                t_input_data[name] = data
        else:
            t_input_data = input_data

        # filter output bool type inputs (masks), PyFgArrowHandler not support it.
        t_input_data = {
            k: v for k, v in t_input_data.items() if not pa.types.is_boolean(v.type)
        }
        parsed_data = self._parse(t_input_data)
        return parsed_data

    def _parse(self, input_data: Dict[str, pa.Array]) -> ParsedData:
        """Parse input data for the feature impl.

        Args:
            input_data (dict): raw input feature data.

        Return:
            parsed feature data.
        """
        if self.fg_mode == FgMode.FG_NONE:
            # input feature is already lookuped
            feat = input_data[self.name]
            if self.is_sequence:
                # Arrow .values includes the backing rows outside a list slice.
                if pa.types.is_list(feat.type) and (
                    feat.offset
                    or feat.values.offset
                    or feat.offsets[-1].as_py() != len(feat.values)
                ):
                    feat = pa.concat_arrays([feat])
                if self.is_sparse:
                    parsed_feat = _parse_fg_encoded_sequence_sparse_feature_impl(
                        self.name,
                        feat,
                        sequence_delim=self.sequence_delim,
                        is_weighted=self._is_weighted,
                        use_weight=self._use_weight,
                        value_dim=self.value_dim,
                        **self._fg_encoded_kwargs,
                    )
                else:
                    parsed_feat = _parse_fg_encoded_sequence_dense_feature_impl(
                        self.name,
                        feat,
                        sequence_delim=self.sequence_delim,
                        value_dim=self.config.value_dim,
                        **self._fg_encoded_kwargs,
                    )
            else:
                if self.is_sparse:
                    parsed_feat = _parse_fg_encoded_sparse_feature_impl(
                        self.name,
                        feat,
                        is_weighted=self._is_weighted,
                        use_weight=self._use_weight,
                        **self._fg_encoded_kwargs,
                    )
                else:
                    parsed_feat = _parse_fg_encoded_dense_feature_impl(
                        self.name, feat, **self._fg_encoded_kwargs
                    )
        elif self.fg_mode == FgMode.FG_NORMAL:
            fgout, status = self._fg_op.process_arrow(input_data)
            assert status.ok(), status.message()
            feat_data = fgout[self.name]
            if self.is_sequence:
                if self.is_sparse:
                    key_lengths = feat_data.np_key_lengths
                    seq_lengths = feat_data.np_lengths
                    if self.has_empty_sequence_default:
                        key_lengths, seq_lengths = _trim_empty_sequence_placeholders(
                            key_lengths, seq_lengths
                        )
                    parsed_feat = SequenceSparseData(
                        name=self.name,
                        values=feat_data.np_values,
                        key_lengths=key_lengths,
                        seq_lengths=seq_lengths,
                        weights=feat_data.np_weights if self._use_weight else None,
                    )
                else:
                    parsed_feat = SequenceDenseData(
                        name=self.name,
                        values=feat_data.dense_values,
                        seq_lengths=feat_data.np_lengths,
                    )
            else:
                if self.is_sparse:
                    parsed_feat = SparseData(
                        name=self.name,
                        values=feat_data.np_values,
                        lengths=feat_data.np_lengths,
                        weights=feat_data.np_weights if self._use_weight else None,
                    )
                else:
                    parsed_feat = DenseData(
                        name=self.name, values=feat_data.dense_values
                    )
        else:
            raise ValueError(
                f"fg_mode: {self.fg_mode} is not supported without fg handler."
            )
        return parsed_feat

    def init_fg(self) -> None:
        """Init fg op."""
        if self._fg_op is None:
            cfgs = self.fg_json()
            if self._is_grouped_seq:
                sequence_cfg = {
                    "sequence_name": self.sequence_name,
                    "sequence_length": self.sequence_length,
                    "sequence_delim": self.sequence_delim,
                    "sequence_pk": self.sequence_pk,
                    "features": cfgs,
                }
                if self.sequence_entity is not None:
                    sequence_cfg["sequence_entity"] = self.sequence_entity
                if self.hard_search_key is not None:
                    sequence_cfg["hard_search_key"] = self.hard_search_key
                self._fg_op = pyfg.FgArrowHandler({"features": [sequence_cfg]}, 1)
            else:
                # pyre-ignore [16]
                self._fg_op = pyfg.FgArrowHandler({"features": cfgs}, 1)

    def fg_json(self) -> List[Dict[str, Any]]:
        """Get fg json config."""
        fg_cfgs = self._fg_json()
        if self.is_sequence:
            for fg_cfg in fg_cfgs:
                # defensive: sub-feature entries (e.g. text_normalizer in
                # TokenizeFeature) may not have default_value in their dict,
                # pyfg asserts non-empty default_value for sequence features.
                if not fg_cfg.get("default_value"):
                    fg_cfg["default_value"] = self.default_value
                if not self._is_grouped_seq:
                    fg_cfg["sequence_delim"] = self.sequence_delim
                    fg_cfg["sequence_length"] = self.sequence_length
                    fg_cfg["feature_type"] = f"sequence_{fg_cfg['feature_type']}"
        return fg_cfgs

    def _fg_json(self) -> List[Dict[str, Any]]:
        """Get fg json config impl."""
        raise NotImplementedError

    def fg_encoded_default_value(self) -> Optional[Union[List[int], List[float]]]:
        """Get fg encoded default value."""
        if self.config.HasField("fg_encoded_default_value"):
            if self.config.fg_encoded_default_value == "":
                return None
            if self.is_sparse:
                return list(
                    map(
                        int,
                        self.config.fg_encoded_default_value.split(
                            self._fg_encoded_multival_sep
                        ),
                    )
                )
            else:
                return list(
                    map(
                        float,
                        self.config.fg_encoded_default_value.split(
                            self._fg_encoded_multival_sep
                        ),
                    )
                )
        else:
            # we try to initialize fg to get fg_encoded_default_value
            self.init_fg()
            # pyre-ignore [16]
            output, status = self._fg_op({x: [None] for _, x in self.side_inputs})
            assert status.ok(), status.message()
            default_value = output[self.name][0]
            self._fg_op.reset_executor()
            # Extract the IDs from the default map before assigning fill weights.
            if isinstance(default_value, dict):
                return list(default_value)
            if (
                self.is_sequence
                and isinstance(default_value, list)
                and default_value
                and isinstance(default_value[0], dict)
            ):
                return list(default_value[0])
            return default_value

    @property
    def vocab_list(self) -> List[str]:
        """Vocab list."""
        if self._vocab_list is None:
            if len(self.config.vocab_list) > 0:
                if self.config.HasField("default_bucketize_value"):
                    # when set default_bucketize_value, we do not add additional
                    # `default_value` and <OOV> vocab to vocab_list
                    assert self.config.default_bucketize_value < len(
                        self.config.vocab_list
                    ), (
                        "default_bucketize_value should be less than len(vocab_list) "
                        f"in {self.__class__.__name__}[{self.name}]"
                    )
                    self._vocab_list = list(self.config.vocab_list)
                else:
                    vocab_list = list(self.config.vocab_list)
                    if self.default_value in vocab_list:
                        logger.warning(
                            f"default_value of {self.__class__.__name__}[{self.name}] "
                            f"will be mapped to {vocab_list.index(self.default_value) + 2} rather than 0"  # NOQA
                        )
                    self._vocab_list = [self.default_value, "<OOV>"] + vocab_list
            else:
                self._vocab_list = []
        return self._vocab_list

    @property
    def vocab_dict(self) -> Dict[str, int]:
        """Vocab dict."""
        if self._vocab_dict is None:
            if len(self.config.vocab_dict) > 0:
                vocab_dict = OrderedDict(self.config.vocab_dict.items())
                if self.config.HasField("default_bucketize_value"):
                    # when set default_bucketize_value, we do not add additional
                    # `default_value` and <OOV> vocab to vocab_dict
                    self._vocab_dict = vocab_dict
                else:
                    is_rank_zero = os.environ.get("RANK", "0") == "0"
                    if min(list(self.config.vocab_dict.values())) <= 1 and is_rank_zero:
                        logger.warning(
                            "min index of vocab_dict in "
                            f"{self.__class__.__name__}[{self.name}] should "
                            "start from 2. index0 is default_value, index1 is <OOV>."
                        )
                    if self.default_value:
                        if self.default_value in vocab_dict:
                            logger.warning(
                                f"{self.default_value} of {self.__class__.__name__}[{self.name}] "  # NOQA
                                f"will be mapped to 0 rather than {vocab_dict[self.default_value]}"  # NOQA
                            )
                        vocab_dict[self.default_value] = 0
                    self._vocab_dict = vocab_dict
            else:
                self._vocab_dict = {}
        return self._vocab_dict

    @property
    def vocab_file(self) -> str:
        """Vocab file."""
        if self.config.HasField("vocab_file"):
            if not self.config.HasField("default_bucketize_value"):
                raise ValueError(
                    "default_bucketize_value must be set when use vocab_file."
                )
            vocab_file = self.config.vocab_file
            if self.config.HasField("asset_dir"):
                vocab_file = os.path.join(self.config.asset_dir, vocab_file)
            return vocab_file
        else:
            return ""

    @property
    def vocab_file_size(self) -> int:
        """Vocab file size."""
        if len(self.vocab_file) > 0:
            vocab_dict = dict()
            has_value = False
            with open(self.vocab_file) as f:
                for line in f.readlines():
                    tokens = line.strip().split(maxsplit=1)
                    if len(tokens) > 1:
                        vocab_dict[tokens[0]] = int(tokens[1])
                        has_value = True
                    else:
                        vocab_dict[tokens[0]] = 0
            if has_value:
                return max(list(vocab_dict.values())) + 1
            else:
                return len(vocab_dict)
        else:
            return 0

    @property
    def default_bucketize_value(self) -> int:
        """Default bucketize value."""
        if self.config.HasField("default_bucketize_value"):
            return self.config.default_bucketize_value
        else:
            return 1

    def assets(self) -> Dict[str, str]:
        """Asset file paths."""
        return {}

    def odps_assets(self) -> Dict[str, str]:
        """Asset file paths for odps fg."""
        return self.assets()

    def odps_fg_json(self) -> List[Dict[str, Any]]:
        """Get fg json config for odps fg."""
        return self.fg_json()

    def __del__(self) -> None:
        # pyre-ignore [16]
        if self._fg_op and isinstance(self._fg_op, pyfg.FgArrowHandler):
            self._fg_op.reset_executor()


def _set_user_features(
    features: List[BaseFeature], fg_handler: pyfg.FgArrowHandler
) -> None:
    """Set ``is_user_feat`` across a feature DAG."""
    user_raw_inputs = fg_handler.user_inputs() | set(
        fg_handler.sequence_input_to_name().keys()
    )
    user_feats = fg_handler.user_features() | set(
        fg_handler.sequence_feature_to_name().keys()
    )
    by_name = {f.name: f for f in features}
    memo: Dict[str, bool] = {}

    def _is_user(name: str) -> bool:
        if name not in memo:
            if name not in user_feats or name not in by_name:
                memo[name] = False
            else:
                try:
                    side_inputs = by_name[name].side_inputs
                except InvalidFgInputError:
                    memo[name] = True
                else:
                    memo[name] = all(
                        _is_user(inp)
                        if side == "feature"
                        else (side == "const" or inp in user_raw_inputs)
                        for side, inp in side_inputs
                    )
        return memo[name]

    for feature in features:
        feature.is_user_feat = _is_user(feature.name)


def get_hard_search_inputs(
    features: List[BaseFeature], fg_handler: pyfg.FgArrowHandler
) -> Set[str]:
    """Return raw hard-search sequence columns in the FG input namespace.

    Intersect sequence inputs with direct raw inputs to exclude feature edges.
    Processor requires all returned columns to carry their sequence prefix.
    """
    sequence_names = {
        feature.sequence_name
        for feature in features
        if feature.hard_search_key is not None
    }
    raw_inputs = {name: set() for name in sequence_names}
    for name, sequence in fg_handler.sequence_feature_to_name().items():
        if sequence in sequence_names:
            # get_inputs() returns <side>__<name>; preserve prefixes in <name>.
            raw_inputs[sequence].update(
                value.split("__", 1)[1] for value in fg_handler.get_inputs(name)
            )
    inputs = set()
    for name, values in fg_handler.sequence_feature_inputs().items():
        if name in sequence_names:
            sequence_inputs = values & raw_inputs[name]
            invalid_inputs = sorted(
                value for value in sequence_inputs if not value.startswith(f"{name}__")
            )
            if invalid_inputs:
                raise ValueError(
                    f"hard-search sequence {name} requires sequence-prefixed raw "
                    f"inputs, got {invalid_inputs}."
                )
            inputs.update(sequence_inputs)
    return inputs


def _set_hard_search_features(
    features: List[BaseFeature], fg_handler: pyfg.FgArrowHandler
) -> None:
    """Mark hard-search features and their downstream feature dependencies."""
    inputs = get_hard_search_inputs(features, fg_handler)
    candidates = {feature.name for feature in features if feature.is_hard_search_feat}
    dependencies = {}
    for feature in features:
        if any(
            value.split("__", 1)[1] in inputs
            for value in fg_handler.get_inputs(feature.name)
        ):
            candidates.add(feature.name)
        try:
            dependencies[feature.name] = {
                name for side, name in feature.side_inputs if side == "feature"
            }
        except InvalidFgInputError:
            dependencies[feature.name] = set()
    while True:
        derived = {
            name for name, sources in dependencies.items() if sources & candidates
        } - candidates
        if not derived:
            break
        candidates.update(derived)
    for feature in features:
        feature._is_hard_search_feat = feature.name in candidates


def get_hard_search_input_tile_features(features: List[BaseFeature]) -> Dict[str, str]:
    """Resolve compact feature rows to their sole hard-search sequence source.

    Compact serving shares history-side computation within one request. Features
    combining different histories or candidate inputs cannot share those rows.
    """
    if not is_hard_search_input_tile():
        return {}
    sequences = {f.sequence_name for f in features if f.hard_search_key is not None}
    if not sequences:
        return {}
    raw_sources = {}
    side_inputs = {}
    for feature in features:
        try:
            side_inputs[feature.name] = feature.side_inputs
        except InvalidFgInputError:
            side_inputs[feature.name] = []
        if feature.hard_search_key is not None:
            for side, name in side_inputs[feature.name]:
                if side not in ("feature", "const"):
                    raw_sources[name] = feature.sequence_name

    resolved: Dict[str, Tuple[Set[str], bool]] = {}
    pending = {f.name: f for f in features}
    while pending:
        progressed = []
        for name, feature in pending.items():
            inputs = side_inputs[name]
            if any(
                side == "feature" and source not in resolved for side, source in inputs
            ):
                continue
            sources = (
                {feature.sequence_name}
                if feature.hard_search_key is not None
                else set()
            )
            candidate = False
            for side, source in inputs:
                if side == "feature":
                    dependency_sources, dependency_candidate = resolved[source]
                    sources.update(dependency_sources)
                    candidate |= dependency_candidate
                elif side != "const":
                    if source in raw_sources:
                        sources.add(raw_sources[source])
                    elif side != "user":
                        candidate = True
            resolved[name] = (sources, candidate)
            progressed.append(name)
        if not progressed:
            raise ValueError("Cannot resolve hard-search feature dependencies.")
        for name in progressed:
            del pending[name]
    result = {}
    for name, (sources, candidate) in resolved.items():
        if not sources:
            continue
        if len(sources) != 1 or candidate:
            raise ValueError(
                f"HARD_SEARCH_INPUT_TILE feature {name!r} must depend on one "
                "hard-search sequence and shared user/constant inputs only."
            )
        result[name] = next(iter(sources))
    return result


def create_features(
    feature_configs: List[FeatureConfig],
    fg_mode: FgMode = FgMode.FG_NONE,
    neg_fields: Optional[List[str]] = None,
    fg_encoded_multival_sep: Optional[str] = None,
    force_base_data_group: bool = False,
) -> List[BaseFeature]:
    """Build feature list from feature config.

    Args:
        feature_configs (list): list of feature_config.
        fg_mode (FgMode): input data fg mode.
        neg_fields (list, optional): negative sampled input fields.
        fg_encoded_multival_sep (str, optional): multival_sep when fg_mode=FG_NONE
        force_base_data_group (bool): force padding data into same
            data group with same batch_size.

    Return:
        features: list of Feature.
    """
    features = []
    for feat_config in feature_configs:
        feat_type = feat_config.WhichOneof("feature")
        oneof_feat_config = getattr(feat_config, feat_type)
        feat_cls_name = oneof_feat_config.__class__.__name__
        if feat_cls_name == "SequenceFeature":
            sequence_name = oneof_feat_config.sequence_name
            sequence_delim = oneof_feat_config.sequence_delim
            sequence_length = oneof_feat_config.sequence_length
            sequence_pk = oneof_feat_config.sequence_pk
            sequence_entity = (
                oneof_feat_config.sequence_entity
                if oneof_feat_config.HasField("sequence_entity")
                else None
            )
            hard_search_key = (
                oneof_feat_config.hard_search_key
                if oneof_feat_config.HasField("hard_search_key")
                else None
            )
            if hard_search_key is not None and not oneof_feat_config.features:
                raise ValueError(
                    f"hard-search sequence {sequence_name} requires sub-features."
                )
            for sub_feat_config in oneof_feat_config.features:
                sub_feat_cls_name = config_util.which_msg(sub_feat_config, "feature")
                # pyre-ignore [16]
                feature = BaseFeature.create_class(sub_feat_cls_name)(
                    sub_feat_config,
                    fg_mode=fg_mode,
                    fg_encoded_multival_sep=fg_encoded_multival_sep,
                    is_sequence=True,
                    sequence_name=sequence_name,
                    sequence_delim=sequence_delim,
                    sequence_length=sequence_length,
                    sequence_pk=sequence_pk,
                    sequence_entity=sequence_entity,
                    hard_search_key=hard_search_key,
                )
                features.append(feature)
        else:
            feature = BaseFeature.create_class(feat_cls_name)(
                feat_config,
                fg_mode=fg_mode,
                fg_encoded_multival_sep=fg_encoded_multival_sep,
                is_sequence=feat_type.startswith("sequence_"),
            )
            features.append(feature)

    has_dag = False
    for feature in features:
        if neg_fields:
            if len(set(feature.inputs) & set(neg_fields)):
                feature.is_neg = True
        if force_base_data_group:
            feature.data_group = BASE_DATA_GROUP
        try:
            side_inputs = feature.side_inputs
            for k, _ in side_inputs:
                if k == "feature":
                    has_dag = True
                    break
        except InvalidFgInputError:
            pass

    weighted_data_groups = {
        x.data_group
        for x in features
        if x.use_weight and not x.is_sequence and not x.stub_type
    }
    for feature in features:
        feature._in_weighted_group = feature.data_group in weighted_data_groups

    has_hard_search = any(feature.hard_search_key is not None for feature in features)
    if has_hard_search:
        sequence_pks = {
            feature.sequence_name: feature.sequence_pk.split(":", 1)[-1]
            for feature in features
            if feature.is_grouped_sequence
        }
        raw_inputs = set()
        for feature in features:
            try:
                raw_inputs.update(
                    name
                    for side, name in feature.side_inputs
                    if side not in ("feature", "const")
                )
            except InvalidFgInputError:
                pass
        for feature in features:
            if feature.hard_search_key is None:
                continue
            pk = sequence_pks[feature.sequence_name]
            if pk in raw_inputs or any(
                other != feature.sequence_name and other_pk == pk
                for other, other_pk in sequence_pks.items()
            ):
                raise ValueError(
                    f"hard-search sequence {feature.sequence_name} has conflicting "
                    f"sequence_pk {pk}."
                )
    if has_dag or has_hard_search:
        fg_json = create_fg_json(features)
        # pyre-ignore [16]
        fg_handler = pyfg.FgArrowHandler(fg_json, 1)
        if has_dag:
            _set_user_features(features, fg_handler)
        if has_hard_search:
            _set_hard_search_features(features, fg_handler)

    return features


def project_grouped_sequence_feature_to_scalar(
    feature: BaseFeature,
) -> feature_pb2.FeatureConfig:
    """Return a scalar export FeatureConfig for a grouped sequence sub-feature.

    Rewraps the inner ``SeqFeatureConfig`` as a top-level ``FeatureConfig``
    and materializes the source's effective ``default_value`` / ``value_dim``
    so the exported scalar feature matches the training sub-feature
    (otherwise scalar mode defaults differ from sequence mode).

    Args:
        feature: a grouped sequence sub-feature.

    Returns:
        a fresh FeatureConfig for ``create_features()`` to build as scalar.
    """
    if not feature.is_grouped_sequence:
        raise ValueError(
            "project_grouped_sequence_feature_to_scalar only accepts grouped "
            f"sequence sub-features; got {feature.name} "
            "(is_grouped_sequence=False)"
        )
    src_cfg = feature.feature_config  # SeqFeatureConfig
    feat_type = src_cfg.WhichOneof("feature")
    src_msg = getattr(src_cfg, feat_type)

    scalar_cfg = feature_pb2.FeatureConfig()
    dst_msg = getattr(scalar_cfg, feat_type)
    dst_msg.CopyFrom(src_msg)

    if hasattr(dst_msg, "default_value") and not dst_msg.default_value:
        dst_msg.default_value = feature.default_value
    if hasattr(dst_msg, "value_dim") and not dst_msg.HasField("value_dim"):
        dst_msg.value_dim = feature.value_dim
    return scalar_cfg


def _copy_assets(
    feature: BaseFeature,
    asset_dir: Optional[str] = None,
    use_relative_asset_dir: bool = False,
    for_odps: bool = False,
) -> BaseFeature:
    assets = feature.odps_assets() if for_odps else feature.assets()
    if asset_dir and len(assets) > 0:
        # deepcopy feature config
        feature_config = type(feature.feature_config)()
        feature_config.CopyFrom(feature.feature_config)
        feature = copy(feature)
        feature.feature_config = feature_config
        for k, v in assets.items():
            with open(v, "rb") as f:
                fhash = hashlib.md5(f.read()).hexdigest()
            fprefix, fext = os.path.splitext(os.path.basename(v))
            fname = f"{fprefix}_{fhash}{fext}"
            fpath = os.path.join(asset_dir, fname)
            if not os.path.exists(fpath):
                shutil.copy(v, fpath)
            config_util.edit_config(feature.config, {k: fname})
            if not use_relative_asset_dir:
                feature.config.asset_dir = asset_dir
            else:
                feature.config.ClearField("asset_dir")
    return feature


def _remove_one_feature_bucketizer(fg_json: Dict[str, Any]) -> Dict[str, Any]:
    fg_json.pop("hash_bucket_size", None)
    fg_json.pop("vocab_dict", None)
    fg_json.pop("vocab_list", None)
    fg_json.pop("boundaries", None)
    fg_json.pop("num_buckets", None)
    if not fg_json["feature_type"].endswith("tokenize_feature"):
        fg_json.pop("vocab_file", None)
    return fg_json


def _remove_bucketizer(
    feature: BaseFeature,
    fg_jsons: List[Dict[str, Any]],
    referenced_names: Set[str],
) -> List[Dict[str, Any]]:
    """Remove bucketizer params in fg jsons of one feature.

    Bucketizer params of fg dag intermediates are kept, and a feature used by
    other features as `feature:xxx` can not have a bucketizer.
    """
    is_referenced = feature.name in referenced_names
    results = []
    for fg_json in fg_jsons:
        # a stub feature and the intermediate fg jsons of a feature, e.g. the
        # lookup of a multi-value LookupFeature, are not output as columns, and
        # downstream features consume their bucketized value.
        if feature.stub_type or fg_json.get("stub_type", False):
            results.append(fg_json)
            continue
        no_bucketizer_fg_json = _remove_one_feature_bucketizer(dict(fg_json))
        if is_referenced and no_bucketizer_fg_json != fg_json:
            raise ValueError(
                f"feature[{feature.name}] is used by other features as "
                f"feature:{feature.name} and has a bucketizer, which is not "
                "supported when remove bucketizer, because the value used by "
                "downstream features is bucketized. Please set stub_type=true "
                f"on [{feature.name}] if it is only a fg dag intermediate "
                "result, or add another feature with the bucketizer for the "
                "model to use."
            )
        results.append(no_bucketizer_fg_json)
    return results


def create_fg_json(
    features: List[BaseFeature],
    asset_dir: Optional[str] = None,
    remove_bucketizer: bool = False,
    for_odps: bool = False,
) -> Dict[str, Any]:
    """Create feature generate config for features.

    Args:
        features (list): list of features.
        asset_dir (str, optional): directory to copy asset files into.
        remove_bucketizer (bool): remove bucketizer params in fg json or not.
        for_odps (bool): create fg json for odps fg or not. official pyfg operator
            libs are supplied by odps fg, we neither copy nor rename them.

    Return:
        fg json config.
    """
    referenced_names = set()
    if remove_bucketizer:
        for feature in features:
            try:
                referenced_names |= {
                    name for side, name in feature.side_inputs if side == "feature"
                }
            except InvalidFgInputError:
                pass

    results = []
    seq_to_idx = {}
    for feature in features:
        feature = _copy_assets(
            feature, asset_dir, use_relative_asset_dir=True, for_odps=for_odps
        )
        fg_json = feature.odps_fg_json() if for_odps else feature.fg_json()
        if remove_bucketizer:
            fg_json = _remove_bucketizer(feature, fg_json, referenced_names)
        if feature.is_grouped_sequence:
            # pyre-ignore [16]
            if feature.sequence_name not in seq_to_idx:
                results.append(
                    {
                        "sequence_name": feature.sequence_name,
                        "sequence_length": feature.sequence_length,  # pyre-ignore [16]
                        "sequence_delim": feature.sequence_delim,  # pyre-ignore [16]
                        "sequence_pk": feature.sequence_pk,  # pyre-ignore [16]
                        "features": [],
                    }
                )
                if feature.sequence_entity is not None:
                    results[-1]["sequence_entity"] = feature.sequence_entity
                if feature.hard_search_key is not None:
                    results[-1]["hard_search_key"] = feature.hard_search_key
                seq_to_idx[feature.sequence_name] = len(results) - 1
            idx = seq_to_idx[feature.sequence_name]
            results[idx]["features"].extend(fg_json)
        else:
            results.extend(fg_json)
    return {"features": results}


def create_feature_configs(
    features: List[BaseFeature], asset_dir: Optional[str] = None
) -> List[FeatureConfig]:
    """Create feature configs for features."""
    results = OrderedDict()
    for feature in features:
        feature = _copy_assets(feature, asset_dir)
        if feature.is_grouped_sequence:
            # pyre-ignore [16]
            if feature.sequence_name not in results:
                results[feature.sequence_name] = FeatureConfig(
                    sequence_feature=SequenceFeature(
                        sequence_name=feature.sequence_name,
                        sequence_length=feature.sequence_length,  # pyre-ignore [16]
                        sequence_delim=feature.sequence_delim,  # pyre-ignore [16]
                        sequence_pk=feature.sequence_pk,  # pyre-ignore [16]
                        sequence_entity=feature.sequence_entity,
                        hard_search_key=feature.hard_search_key,
                    )
                )
            results[feature.sequence_name].sequence_feature.features.append(
                feature.feature_config
            )
        else:
            results[feature.name] = feature.feature_config
    return list(results.values())
