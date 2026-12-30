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


from typing import Any, Dict, List, Optional

import torch
from torch.autograd.profiler import record_function
from torchrec import JaggedTensor

from tzrec.datasets.utils import Batch
from tzrec.features.feature import BaseFeature
from tzrec.models.rank_model import (
    TARGET_REPEAT_INTERLEAVE_KEY,
    RankModel,
    _is_classification_loss,
)
from tzrec.modules.gr.hstu_transducer import HSTUTransducer
from tzrec.modules.norm import LayerNorm, SwishLayerNorm
from tzrec.modules.task_tower import FusionMTLTower
from tzrec.modules.utils import (
    init_linear_xavier_weights_zero_bias,
)
from tzrec.ops.utils import set_static_max_seq_lens
from tzrec.protos import model_pb2
from tzrec.protos.model_pb2 import ModelConfig
from tzrec.protos.models import multi_task_rank_pb2
from tzrec.protos.tower_pb2 import FusionSubTaskConfig
from tzrec.utils.config_util import config_to_kwargs
from tzrec.utils.fx_util import (
    fx_avg_counts,
    fx_flip_tensor_dict,
    fx_int_item,
    fx_numel,
)

torch.fx.wrap(fx_avg_counts)
torch.fx.wrap(fx_flip_tensor_dict)
torch.fx.wrap(fx_int_item)
torch.fx.wrap(fx_numel)


@torch.fx.wrap
def _fx_construct_payload(
    payload_features: Dict[str, torch.Tensor],
    contextual_seq_embeddings: Dict[str, JaggedTensor],
    uih_seq_embeddings: Dict[str, JaggedTensor],
    candidate_seq_embeddings: Dict[str, JaggedTensor],
) -> Dict[str, torch.Tensor]:
    results: Dict[str, torch.Tensor] = {}
    for k, v in contextual_seq_embeddings.items():
        results[k] = v.values()
        results[k + "_offsets"] = v.offsets()
    for k, v in uih_seq_embeddings.items():
        results[k] = v.values()
    for k, v in candidate_seq_embeddings.items():
        results[k] = v.values()
    results.update(payload_features)
    return results


class DlrmHSTU(RankModel):
    """DLRM HSTU model.

    Args:
        model_config (ModelConfig): an instance of ModelConfig.
        features (list): list of features.
        labels (list): list of label names.
        sample_weights (list): sample weight names.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        features: List[BaseFeature],
        labels: List[str],
        sample_weights: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_config, features, labels, sample_weights, **kwargs)
        assert model_config.WhichOneof("model") == "dlrm_hstu", (
            "invalid model config: %s" % self._model_config.WhichOneof("model")
        )
        assert isinstance(self._model_config, multi_task_rank_pb2.DlrmHSTU)
        self._init()

    def _init(self) -> None:
        """Post-model-type-assert init; reused by UltraHSTU subclass."""
        set_static_max_seq_lens([self._model_config.max_seq_len])

        self.init_input()

        contextual_group_type = self.embedding_group.group_type("contextual")
        if contextual_group_type == model_pb2.SEQUENCE:
            # When contextual uses the SEQUENCE group_type, it can share embeddings
            # with uih/candidate sequences
            self._contextual_group_name = "contextual.query"
        elif contextual_group_type == model_pb2.DEEP:
            self._contextual_group_name = "contextual"
        else:
            raise ValueError(
                "contextual feature cannot be group type: "
                f"{model_pb2.FeatureGroupType.Name(contextual_group_type)} now."
            )
        contextual_feature_dims = self.embedding_group.group_dims(
            self._contextual_group_name
        )
        if self._model_config.concat_contextual_features:
            contextual_feature_dim = sum(contextual_feature_dims)
            max_contextual_seq_len = 1
        else:
            if len(set(contextual_feature_dims)) > 1:
                raise ValueError(
                    "output_dim of features in contextual features_group must be "
                    f"same, but now {set(contextual_feature_dims)}."
                )
            contextual_feature_dim = contextual_feature_dims[0]
            max_contextual_seq_len = len(contextual_feature_dims)

        self._task_configs = self._model_config.fusion_mtl_tower.task_configs
        action_weights = []
        for task_cfg in self._task_configs:
            if task_cfg.HasField("task_bitmask"):
                action_weights.append(task_cfg.task_bitmask)

        # construct HSTU. Pin the attention-output scaling divisor to the
        # configured max_seq_len so that attention output is invariant to
        # batch-level seq-length.
        self._hstu_transducer: torch.nn.Module = self._build_transducer(
            contextual_feature_dim, max_contextual_seq_len
        )

        # item embeddings
        self._build_output_modules(self._stu_embedding_dim())

    def _build_output_modules(self, stu_embedding_dim: int) -> None:
        """Subclass hook: modules turning STU output into per-task logits.

        Kept separate from the rest of ``_init`` so a subclass that scores
        differently does not have to register these parameters -- DDP
        errors out on parameters that never receive a gradient.
        """
        self._item_embedding_mlp: torch.nn.Module = torch.nn.Sequential(
            torch.nn.Linear(
                in_features=self.embedding_group.group_total_dim("candidate"),
                out_features=self._model_config.item_embedding_hidden_dim,
            ),
            SwishLayerNorm(self._model_config.item_embedding_hidden_dim),
            torch.nn.Linear(
                in_features=self._model_config.item_embedding_hidden_dim,
                out_features=stu_embedding_dim,
            ),
            LayerNorm(stu_embedding_dim),
        ).apply(init_linear_xavier_weights_zero_bias)

        self._multitask_module = FusionMTLTower(
            tower_feature_in=stu_embedding_dim,
            **config_to_kwargs(self._model_config.fusion_mtl_tower),
        ).apply(init_linear_xavier_weights_zero_bias)

    def _build_transducer(
        self, contextual_feature_dim: int, max_contextual_seq_len: int
    ) -> torch.nn.Module:
        """Subclass hook: build the HSTU transducer (or a MoT stack)."""
        return HSTUTransducer(
            uih_embedding_dim=self.embedding_group.group_total_dim("uih"),
            target_embedding_dim=self.embedding_group.group_total_dim("candidate"),
            contextual_feature_dim=contextual_feature_dim,
            max_contextual_seq_len=max_contextual_seq_len,
            contextual_group_name=self._contextual_group_name,
            scaling_seqlen=self._model_config.max_seq_len,
            **config_to_kwargs(self._model_config.hstu),
            return_full_embeddings=False,
        )

    def _stu_embedding_dim(self) -> int:
        """Subclass hook: dim feeding the item MLP and multi-task tower."""
        return self._model_config.hstu.stu.embedding_dim

    def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Forward the model.

        Args:
            batch (Batch): input batch data.

        Return:
            predictions (dict): a dict of predicted result.
        """
        with record_function("## preprocess ##"):
            grouped_features = self.build_input(batch)

        # Capture num_targets before the descending-timestamp flip below, so the
        # output split key stays in the original (un-flipped) request order.
        num_targets = grouped_features["candidate.sequence_length"]

        if not self._model_config.sequence_timestamp_is_ascending:
            # if timestamp of sequence is descending,
            # we should reverse all features
            grouped_features = fx_flip_tensor_dict(grouped_features)

        mt_preds = self._predict_impl(grouped_features)

        if not self._model_config.sequence_timestamp_is_ascending:
            # if timestamp of sequence is descending,
            # we should reverse predictions back to input order
            mt_preds = fx_flip_tensor_dict(mt_preds)

        predictions = {}
        for task_cfg in self._task_configs:
            task_name = task_cfg.task_name
            for loss_cfg in task_cfg.losses:
                predictions.update(
                    self._output_to_prediction_impl(
                        mt_preds[task_name],
                        loss_cfg,
                        num_class=task_cfg.num_class,
                        suffix=f"_{task_name}",
                    )
                )
        predictions[TARGET_REPEAT_INTERLEAVE_KEY] = num_targets

        return predictions

    def _predict_impl(
        self, grouped_features: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Turn grouped features into one prediction tensor per task.

        The hook sees the features *after* the descending-timestamp flip
        and must return its tensors in that same request order;
        :meth:`predict` owns the flip bookkeeping and the prediction
        publication, so a subclass that scores differently overrides
        only this hook (see ``DlrmHSTUOneRank``).
        """
        with record_function("## item_forward ##"):
            candidates_item_embeddings = self._item_embedding_mlp(
                grouped_features["candidate.sequence"]
            )

        with record_function("## user_forward ##"):
            candidates_user_embeddings, _ = self._hstu_transducer(grouped_features)
        with record_function("## multitask_module ##"):
            return self._multitask_module(
                candidates_user_embeddings, candidates_item_embeddings
            )

    def _get_label(self, batch: Batch, task_cfg: FusionSubTaskConfig) -> torch.Tensor:
        label_name = task_cfg.label_name
        is_sparse_label = any([_is_classification_loss(x) for x in task_cfg.losses])
        label = batch.jagged_labels[label_name]
        if is_sparse_label:
            label_values = label.values().to(torch.int64)
        else:
            label_values = label.values().to(torch.float32)
        if task_cfg.HasField("task_bitmask"):
            label_values = (
                torch.bitwise_and(label_values, task_cfg.task_bitmask) > 0
            ).to(label_values.dtype)
        return label_values

    def init_loss(self) -> None:
        """Initialize loss modules."""
        for task_cfg in self._task_configs:
            for loss_cfg in task_cfg.losses:
                task_name = task_cfg.task_name
                self._init_loss_impl(
                    loss_cfg,
                    num_class=task_cfg.num_class,
                    suffix=f"_{task_name}",
                    reduction="mean",
                )

    def loss(
        self, predictions: Dict[str, torch.Tensor], batch: Batch
    ) -> Dict[str, torch.Tensor]:
        """Compute loss of the model."""
        losses = {}
        request_avg_weight = None
        sample_avg_weight = None
        if self._model_config.enable_global_average_loss:
            # Cost-based batching makes both counts ragged across ranks, and
            # every task's label spans the same candidates, so one reduction
            # of the two serves every loss of every task.
            lengths = predictions[TARGET_REPEAT_INTERLEAVE_KEY]
            avg_counts = fx_avg_counts(lengths)
            request_avg_weight = lengths.size(0) / avg_counts[0]
            sample_avg_weight = lengths.sum() / avg_counts[1]

        for task_cfg in self._task_configs:
            task_name = task_cfg.task_name
            label = self._get_label(batch, task_cfg)
            for loss_cfg in task_cfg.losses:
                # The list-wise term reduces over requests, the rest over
                # candidates, so they take different rescaling factors.
                loss_weight = (
                    request_avg_weight
                    if loss_cfg.WhichOneof("loss") == "listwise_rank_loss"
                    else sample_avg_weight
                )
                task_losses = self._loss_impl(
                    predictions,
                    batch,
                    label,
                    loss_weight,
                    loss_cfg,
                    num_class=task_cfg.num_class,
                    suffix=f"_{task_name}",
                )
                task_losses = {k: v * task_cfg.weight for k, v in task_losses.items()}
                losses.update(task_losses)
        losses.update(self._loss_collection)
        return losses

    def init_metric(self) -> None:
        """Initialize metric modules."""
        for task_cfg in self._task_configs:
            task_name = task_cfg.task_name
            for metric_cfg in task_cfg.metrics:
                self._init_metric_impl(
                    metric_cfg,
                    num_class=task_cfg.num_class,
                    suffix=f"_{task_name}",
                )
            for metric_cfg in task_cfg.train_metrics:
                self._init_train_metric_impl(
                    metric_cfg,
                    num_class=task_cfg.num_class,
                    suffix=f"_{task_name}",
                )
            for loss_cfg in task_cfg.losses:
                self._init_loss_metric_impl(loss_cfg, suffix=f"_{task_name}")

    def update_metric(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Batch,
        losses: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        """Update metric state.

        Args:
            predictions (dict): a dict of predicted result.
            batch (Batch): input batch data.
            losses (dict, optional): a dict of loss.
        """
        for task_cfg in self._task_configs:
            task_name = task_cfg.task_name
            label = self._get_label(batch, task_cfg)

            for metric_cfg in task_cfg.metrics:
                self._update_metric_impl(
                    predictions,
                    batch,
                    label,
                    metric_cfg,
                    num_class=task_cfg.num_class,
                    suffix=f"_{task_name}",
                )
            if losses is not None:
                for loss_cfg in task_cfg.losses:
                    self._update_loss_metric_impl(
                        losses,
                        batch,
                        label,
                        loss_cfg,
                        suffix=f"_{task_name}",
                    )

    update_dummy_metric = update_metric

    def update_train_metric(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Batch,
    ) -> None:
        """Update train metric state.

        Args:
            predictions (dict): a dict of predicted result.
            batch (Batch): input batch data.
        """
        for task_cfg in self._task_configs:
            task_name = task_cfg.task_name
            label = self._get_label(batch, task_cfg)
            for metric_cfg in task_cfg.train_metrics:
                self._update_train_metric_impl(
                    predictions,
                    batch,
                    label,
                    metric_cfg,
                    num_class=task_cfg.num_class,
                    suffix=f"_{task_name}",
                )
