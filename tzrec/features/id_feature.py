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

from typing import Any, Dict, List, Optional, Tuple

from tzrec.features.feature import (
    MAX_HASH_BUCKET_SIZE,
    BaseFeature,
)
from tzrec.protos import feature_pb2
from tzrec.protos.feature_pb2 import FeatureConfig


class IdFeature(BaseFeature):
    """IdFeature class.

    Args:
        feature_config (FeatureConfig): a instance of feature config.
    """

    def __init__(
        self,
        feature_config: FeatureConfig,
        **kwargs,
    ) -> None:
        super().__init__(feature_config, **kwargs)

        if isinstance(self.config, feature_pb2.IdFeature):
            self._is_weighted = self.config.weighted or self.config.HasField(
                "weight_expression"
            )
            self._use_weight = self._is_weighted and self.config.use_weight
            if self._use_weight and self.config.HasField("default_weight"):
                self._fg_encoded_kwargs["default_weight"] = self.config.default_weight

            if (
                self._is_weighted
                and self.is_sequence
                and not self.is_grouped_sequence
                and feature_config.HasField("id_feature")
            ):
                raise ValueError(
                    f"{self.name} requires sequence_id_feature or a sequence group "
                    "for weighted sequence inputs."
                )

            if self.is_passthrough and (
                self.config.HasField("zch")
                or self.config.HasField("dynamicemb")
                or self.config.use_weight
            ):
                raise ValueError(
                    f"Passthrough feature {self.name} cannot use zch, dynamicemb "
                    "or use_weight."
                )

    @property
    def value_dim(self) -> int:
        """Fg value dimension of the feature."""
        if self.config.HasField("value_dim"):
            return self.config.value_dim
        elif self.is_sequence:
            # for sequence, single value is default setting.
            return 1
        else:
            return 0

    @property
    def has_embedding(self) -> bool:
        """ID and token features may omit their embedding table."""
        if isinstance(
            self.config, (feature_pb2.IdFeature, feature_pb2.TokenizeFeature)
        ):
            return self.config.HasField("embedding_dim")
        return super().has_embedding

    @property
    def output_dim(self) -> int:
        """Output width of the embedding or the fixed-width IDs."""
        return self.config.embedding_dim if self.has_embedding else self.value_dim

    @property
    def is_sparse(self) -> bool:
        """Feature is sparse or dense."""
        if self._is_sparse is None:
            self._is_sparse = True
        return self._is_sparse

    @property
    def num_embeddings(self) -> int:
        """Get embedding row count."""
        if self.config.HasField("zch"):
            num_embeddings = self.config.zch.zch_size
        elif self.config.HasField("dynamicemb"):
            num_embeddings = self.config.dynamicemb.max_capacity
        elif self.config.HasField("hash_bucket_size"):
            num_embeddings = self.config.hash_bucket_size
        elif self.config.HasField("num_buckets"):
            num_embeddings = self.config.num_buckets
        elif len(self.vocab_list) > 0:
            num_embeddings = len(self.vocab_list)
        elif len(self.vocab_dict) > 0:
            num_embeddings = max(list(self.vocab_dict.values())) + 1
        elif len(self.vocab_file) > 0:
            self.init_fg()
            num_embeddings = self.vocab_file_size
        else:
            raise ValueError(
                f"{self.__class__.__name__}[{self.name}] must set hash_bucket_size"
                " or num_buckets or vocab_list or vocab_dict or zch.zch_size"
            )
        return num_embeddings

    def _build_side_inputs(self) -> Optional[List[Tuple[str, str]]]:
        """Input field names with side."""
        if self.config.HasField("expression"):
            side_inputs = [tuple(self.config.expression.split(":"))]
            if isinstance(self.config, feature_pb2.IdFeature) and self.config.HasField(
                "weight_expression"
            ):
                side_inputs.append(tuple(self.config.weight_expression.split(":")))
            return side_inputs
        else:
            return None

    def _fg_json(self) -> List[Dict[str, Any]]:
        """Get fg json config impl."""
        fg_cfg = {
            "feature_type": "id_feature",
            "feature_name": self.config.feature_name,
            "default_value": self.default_value,
            "expression": self.config.expression,
            "value_type": "string",
            "need_prefix": False,
        }
        if self.config.separator != "\x1d":
            fg_cfg["separator"] = self.config.separator
        if self.config.HasField("zch") or self.config.HasField("dynamicemb"):
            fg_cfg["hash_bucket_size"] = MAX_HASH_BUCKET_SIZE
        elif self.config.HasField("hash_bucket_size"):
            fg_cfg["hash_bucket_size"] = self.config.hash_bucket_size
        elif len(self.vocab_list) > 0:
            fg_cfg["vocab_list"] = self.vocab_list
            fg_cfg["default_bucketize_value"] = self.default_bucketize_value
        elif len(self.vocab_dict) > 0:
            fg_cfg["vocab_dict"] = self.vocab_dict
            fg_cfg["default_bucketize_value"] = self.default_bucketize_value
        elif len(self.vocab_file) > 0:
            fg_cfg["vocab_file"] = self.vocab_file
            fg_cfg["default_bucketize_value"] = self.default_bucketize_value
        elif self.config.HasField("num_buckets"):
            fg_cfg["num_buckets"] = self.config.num_buckets
        if self.config.weighted:
            fg_cfg["weighted"] = True
        if self.config.HasField("weight_expression"):
            # fg implies weighted when weight_expression is set
            fg_cfg["weight_expression"] = self.config.weight_expression
        if self.config.HasField("default_weight"):
            fg_cfg["default_weight"] = self.config.default_weight
        fg_cfg["value_dim"] = self.value_dim
        if self.config.HasField("fg_value_type"):
            fg_cfg["value_type"] = self.config.fg_value_type
        if self.config.HasField("stub_type"):
            fg_cfg["stub_type"] = self.config.stub_type

        if self.is_grouped_sequence and len(self.config.sequence_fields) > 0:
            fg_cfg["sequence_fields"] = list(self.config.sequence_fields)
        return [fg_cfg]

    def assets(self) -> Dict[str, str]:
        """Asset file paths."""
        assets = {}
        if len(self.vocab_file) > 0:
            assets["vocab_file"] = self.vocab_file
        return assets
