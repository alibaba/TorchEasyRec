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

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torchmetrics
from torch import nn

from tzrec.constant import TARGET_REPEAT_INTERLEAVE_KEY
from tzrec.datasets.utils import BASE_DATA_GROUP, Batch
from tzrec.features.feature import BaseFeature
from tzrec.loss.focal_loss import BinaryFocalLoss
from tzrec.loss.jrc_loss import JRCLoss
from tzrec.loss.listwise_rank_loss import ListwiseRankLoss
from tzrec.metrics.decay_auc import DecayAUC
from tzrec.metrics.grouped_auc import GroupedAUC
from tzrec.metrics.grouped_xauc import GroupedXAUC
from tzrec.metrics.normalized_entropy import NormalizedEntropy
from tzrec.metrics.train_metric_wrapper import TrainMetricWrapper
from tzrec.metrics.weighted_gauc import WeightedGAUC
from tzrec.metrics.xauc import XAUC
from tzrec.models.model import BaseModel
from tzrec.modules.embedding import EmbeddingGroup
from tzrec.modules.utils import div_no_nan
from tzrec.modules.variational_dropout import VariationalDropout
from tzrec.protos import model_pb2
from tzrec.protos.loss_pb2 import LossConfig
from tzrec.protos.metric_pb2 import MetricConfig, TrainMetricConfig
from tzrec.utils.config_util import config_to_kwargs


@torch.fx.wrap
def _update_tensor_dict(
    tensor_dict: Dict[str, torch.Tensor], new_tensor: torch.Tensor, key: str
) -> None:
    tensor_dict[key] = new_tensor


@torch.fx.wrap
def _group_ids(
    predictions: Dict[str, torch.Tensor], batch: Batch, name: str, num_samples: int
) -> torch.Tensor:
    """Per-sample value of the id feature ``name`` (a session or user id).

    A model that publishes per-request candidate counts carries the feature
    once per request, so it is repeated to line up with the candidate rows.

    Args:
        predictions (dict): the model predictions.
        batch (Batch): the input batch.
        name (str): the sparse feature holding the id.
        num_samples (int): number of samples, the statically known size of
            the result (spares ``repeat_interleave`` a device-to-host sync).

    Returns:
        torch.Tensor: ``(num_samples,)`` id tensor aligned with the samples.
    """
    features = batch.passthrough_features.get(BASE_DATA_GROUP)
    if features is None or name not in features.keys():
        features = batch.sparse_features.get(BASE_DATA_GROUP)
        if features is None or name not in features.keys():
            raise KeyError(f"Missing grouping ID {name}")
    ids = features[name].to_padded_dense(1)[:, 0]
    if TARGET_REPEAT_INTERLEAVE_KEY in predictions:
        ids = ids.repeat_interleave(
            predictions[TARGET_REPEAT_INTERLEAVE_KEY], output_size=num_samples
        )
    return ids


def _list_index(
    predictions: Dict[str, torch.Tensor],
    batch: Batch,
    session_name: str,
    num_samples: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Per-list sample counts and the list index of each row for a list-wise loss.

    With ``session_name`` set, the samples of the batch that share that
    feature value form one list, in any order; on a model that publishes
    per-request candidate counts this widens the list beyond one request
    (``jrc_loss`` allows that, ``listwise_rank_loss`` rejects it). Without
    it, the published per-request counts define the lists.

    Args:
        predictions (dict): the model predictions.
        batch (Batch): the input batch.
        session_name (str): the list-grouping feature, or empty.
        num_samples (int): number of samples in the batch.

    Returns:
        tuple: ``(lengths, index)`` -- ``(num_lists,)`` sample count of
        each list and the ``(num_samples,)`` list of each row in the
        torch_scatter sense, the latter ``None`` when the lists are
        contiguous in row order.
    """
    if session_name:
        _, index, lengths = torch.unique(
            _group_ids(predictions, batch, session_name, num_samples),
            return_inverse=True,
            return_counts=True,
        )
        return lengths, index
    lengths = predictions.get(TARGET_REPEAT_INTERLEAVE_KEY)
    if lengths is None:
        raise ValueError(
            "a list-wise loss needs per-request candidate counts "
            "(predictions[TARGET_REPEAT_INTERLEAVE_KEY]), which this model does "
            "not publish; set session_name instead."
        )
    return lengths, None


def _is_classification_loss(loss_cfg: LossConfig) -> bool:
    loss_type = loss_cfg.WhichOneof("loss")
    return loss_type in [
        "binary_cross_entropy",
        "softmax_cross_entropy",
        "jrc_loss",
        "binary_focal_loss",
    ]


class RankModel(BaseModel):
    """Base model for ranking.

    Args:
        model_config (ModelConfig): an instance of ModelConfig.
        features (list): list of features.
        labels (list): list of label names.
        sample_weights (list): sample weight names.
    """

    def __init__(
        self,
        model_config: model_pb2.ModelConfig,
        features: List[BaseFeature],
        labels: List[str],
        sample_weights: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_config, features, labels, sample_weights, **kwargs)
        self._num_class = model_config.num_class
        self._label_name = labels[0] if len(labels) > 0 else ""
        self._sample_weight_name = sample_weights[0] if sample_weights else None
        self._loss_collection = OrderedDict()
        self.embedding_group = None
        self.group_variational_dropouts = None

    def init_input(self) -> None:
        """Build embedding group and group variational dropout."""
        self.embedding_group = EmbeddingGroup(
            self._features,
            self._feature_groups,
            wide_embedding_dim=int(self.wide_embedding_dim)
            if hasattr(self, "wide_embedding_dim")
            else None,
            wide_init_fn=str(self.wide_init_fn)
            if hasattr(self, "wide_init_fn")
            else None,
        )

        if self._base_model_config.HasField("variational_dropout"):
            self.group_variational_dropouts = nn.ModuleDict()
            variational_dropout_config = self._base_model_config.variational_dropout
            variational_dropout_config_dict = config_to_kwargs(
                variational_dropout_config
            )
            for feature_group in self._feature_groups:
                group_name = feature_group.group_name
                if feature_group.group_type != model_pb2.SEQUENCE:
                    feature_dim = self.embedding_group.group_feature_dims(group_name)
                    if len(feature_dim) > 1:
                        variational_dropout = VariationalDropout(
                            feature_dim, group_name, **variational_dropout_config_dict
                        )
                        self.group_variational_dropouts[group_name] = (
                            variational_dropout
                        )

    def build_input(self, batch: Batch) -> Dict[str, torch.Tensor]:
        """Build input feature."""
        feature_dict = self.embedding_group(batch)
        if self.group_variational_dropouts is not None:
            for (
                group_name,
                variational_dropout,
            ) in self.group_variational_dropouts.items():
                feature, variational_dropout_loss = variational_dropout(
                    feature_dict[group_name]
                )
                _update_tensor_dict(feature_dict, feature, group_name)
                _update_tensor_dict(
                    self._loss_collection,
                    variational_dropout_loss,
                    group_name + "_feature_p_loss",
                )
        return feature_dict

    def _output_to_prediction_impl(
        self,
        output: torch.Tensor,
        loss_cfg: LossConfig,
        num_class: int = 1,
        suffix: str = "",
    ) -> Dict[str, torch.Tensor]:
        predictions = {}
        loss_type = loss_cfg.WhichOneof("loss")
        if loss_type in ("binary_cross_entropy", "binary_focal_loss"):
            assert num_class == 1, f"num_class must be 1 when loss type is {loss_type}"
            output = torch.squeeze(output, dim=1)
            predictions["logits" + suffix] = output
            predictions["probs" + suffix] = torch.sigmoid(output)
        elif loss_type == "softmax_cross_entropy":
            assert num_class > 1, (
                f"num_class must be greater than 1 when loss type is {loss_type}"
            )
            probs = torch.softmax(output, dim=1)
            predictions["logits" + suffix] = output
            predictions["probs" + suffix] = probs
            if num_class == 2:
                predictions["probs1" + suffix] = probs[:, 1]
        elif loss_type == "jrc_loss":
            assert num_class == 2, f"num_class must be 2 when loss type is {loss_type}"
            probs = torch.softmax(output, dim=1)
            predictions["logits" + suffix] = output
            predictions["probs" + suffix] = probs
            predictions["probs1" + suffix] = probs[:, 1]
        elif loss_type == "l2_loss":
            output = torch.squeeze(output, dim=1)
            predictions["y" + suffix] = output
        elif loss_type == "listwise_rank_loss":
            # A valid standalone objective: publish the same logits/probs
            # pair the point-wise logit losses would, so the task need not
            # carry a BCE/focal sibling just to produce them.  A task that
            # also configures one updates these keys with identical values.
            output = torch.squeeze(output, dim=1)
            predictions["logits" + suffix] = output
            predictions["probs" + suffix] = torch.sigmoid(output)
        else:
            raise NotImplementedError
        return predictions

    def _output_to_prediction(
        self, output: torch.Tensor, suffix: str = ""
    ) -> Dict[str, torch.Tensor]:
        predictions = {}
        for loss_cfg in self._base_model_config.losses:
            predictions.update(
                self._output_to_prediction_impl(
                    output, loss_cfg, num_class=self._num_class, suffix=suffix
                )
            )
        return predictions

    def _init_loss_impl(
        self,
        loss_cfg: LossConfig,
        num_class: int = 1,
        reduction: str = "none",
        suffix: str = "",
    ) -> None:
        loss_type = loss_cfg.WhichOneof("loss")
        loss_name = loss_type + suffix
        if loss_type == "binary_cross_entropy":
            self._loss_modules[loss_name] = nn.BCEWithLogitsLoss(reduction=reduction)
        elif loss_type == "binary_focal_loss":
            self._loss_modules[loss_name] = BinaryFocalLoss(
                gamma=loss_cfg.binary_focal_loss.gamma,
                alpha=loss_cfg.binary_focal_loss.alpha,
                reduction=reduction,
            )
        elif loss_type == "softmax_cross_entropy":
            self._loss_modules[loss_name] = nn.CrossEntropyLoss(
                reduction=reduction,
                label_smoothing=loss_cfg.softmax_cross_entropy.label_smoothing,
            )
        elif loss_type == "jrc_loss":
            assert num_class == 2, f"num_class must be 2 when loss type is {loss_type}"
            self._loss_modules[loss_name] = JRCLoss(
                alpha=loss_cfg.jrc_loss.alpha, reduction=reduction
            )
        elif loss_type == "l2_loss":
            self._loss_modules[loss_name] = nn.MSELoss(reduction=reduction)
        elif loss_type == "listwise_rank_loss":
            # The module averages over lists, so a per-sample weight (which
            # the callers signal with reduction="none") has nowhere to apply.
            if reduction == "none":
                raise ValueError(
                    "listwise_rank_loss averages over lists and does not support "
                    "per-sample weights; drop sample_weight_name / "
                    "task_space_indicator_label from its task."
                )
            self._loss_modules[loss_name] = ListwiseRankLoss(
                temperature_init=loss_cfg.listwise_rank_loss.temperature_init,
                learnable_temperature=loss_cfg.listwise_rank_loss.learnable_temperature,
            )
        else:
            raise ValueError(f"loss[{loss_type}] is not supported yet.")

    def init_loss(self) -> None:
        """Initialize loss modules."""
        for loss_cfg in self._base_model_config.losses:
            reduction = "none" if self._sample_weight_name else "mean"
            self._init_loss_impl(loss_cfg, self._num_class, reduction=reduction)

    def _loss_impl(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Batch,
        label: torch.Tensor,
        loss_weight: Optional[torch.Tensor],
        loss_cfg: LossConfig,
        num_class: int = 1,
        suffix: str = "",
    ) -> Dict[str, torch.Tensor]:
        losses = OrderedDict()

        loss_type = loss_cfg.WhichOneof("loss")
        loss_name = loss_type + suffix
        if loss_type in ("binary_cross_entropy", "binary_focal_loss"):
            pred = predictions["logits" + suffix]
            label = label.to(torch.float32)
            if loss_type == "binary_cross_entropy":
                label_smoothing = loss_cfg.binary_cross_entropy.label_smoothing
                if label_smoothing > 0:
                    label = label * (1.0 - label_smoothing) + 0.5 * label_smoothing
            losses[loss_name] = self._loss_modules[loss_name](pred, label)
        elif loss_type == "softmax_cross_entropy":
            pred = predictions["logits" + suffix]
            losses[loss_name] = self._loss_modules[loss_name](pred, label)
        elif loss_type == "jrc_loss":
            assert num_class == 2, f"num_class must be 2 when loss type is {loss_type}"
            pred = predictions["logits" + suffix]
            lengths, index = _list_index(
                predictions, batch, loss_cfg.jrc_loss.session_name, pred.size(0)
            )
            losses[loss_name] = self._loss_modules[loss_name](
                pred, label, lengths, index
            )
        elif loss_type == "l2_loss":
            pred = predictions["y" + suffix]
            losses[loss_name] = self._loss_modules[loss_name](pred, label)
        elif loss_type == "listwise_rank_loss":
            pred = predictions["logits" + suffix]
            session_name = loss_cfg.listwise_rank_loss.session_name
            if session_name and TARGET_REPEAT_INTERLEAVE_KEY in predictions:
                raise ValueError(
                    "listwise_rank_loss.session_name is only for models that do "
                    "not publish per-request candidate counts; this model's lists "
                    "are its requests."
                )
            lengths, index = _list_index(predictions, batch, session_name, pred.size(0))
            losses[loss_name] = self._loss_modules[loss_name](
                pred, label, lengths, index
            )
        else:
            raise ValueError(f"loss[{loss_type}] is not supported yet.")
        if loss_weight is not None:
            losses[loss_name] = torch.mean(losses[loss_name] * loss_weight)
        if loss_cfg.weight != 1.0:
            losses[loss_name] = losses[loss_name] * loss_cfg.weight
        return losses

    def loss(
        self, predictions: Dict[str, torch.Tensor], batch: Batch
    ) -> Dict[str, torch.Tensor]:
        """Compute loss of the model."""
        losses = {}
        if self._sample_weight_name:
            loss_weight = batch.sample_weights[self._sample_weight_name]
            loss_weight = div_no_nan(loss_weight, torch.mean(loss_weight))
        else:
            loss_weight = None

        for loss_cfg in self._base_model_config.losses:
            losses.update(
                self._loss_impl(
                    predictions,
                    batch,
                    self.get_label(batch, self._label_name),
                    loss_weight,
                    loss_cfg,
                    num_class=self._num_class,
                )
            )
        losses.update(self._loss_collection)
        return losses

    def _init_metric_impl(
        self, metric_cfg: MetricConfig, num_class: int = 1, suffix: str = ""
    ) -> None:
        metric_type = metric_cfg.WhichOneof("metric")
        oneof_metric_cfg = getattr(metric_cfg, metric_type)
        metric_kwargs = config_to_kwargs(oneof_metric_cfg)
        metric_name = metric_type + suffix
        if metric_type == "auc":
            assert num_class <= 2, (
                f"num_class must less than 2 when metric type is {metric_type}"
            )
            self._metric_modules[metric_name] = torchmetrics.AUROC(
                task="binary", **metric_kwargs
            )
        elif metric_type == "multiclass_auc":
            self._metric_modules[metric_name] = torchmetrics.AUROC(
                task="multiclass", num_classes=num_class, **metric_kwargs
            )
        elif metric_type == "mean_absolute_error":
            self._metric_modules[metric_name] = torchmetrics.MeanAbsoluteError()
        elif metric_type == "mean_squared_error":
            self._metric_modules[metric_name] = torchmetrics.MeanSquaredError()
        elif metric_type == "accuracy":
            self._metric_modules[metric_name] = torchmetrics.Accuracy(
                task="multiclass" if num_class > 1 else "binary",
                num_classes=num_class,
                **metric_kwargs,
            )
        elif metric_type in ("grouped_auc", "weighted_gauc"):
            assert num_class <= 2, (
                f"num_class must less than 2 when metric type is {metric_type}"
            )
            self._metric_modules[metric_name] = (
                GroupedAUC() if metric_type == "grouped_auc" else WeightedGAUC()
            )
        elif metric_type == "xauc":
            self._metric_modules[metric_name] = XAUC(**metric_kwargs)
        elif metric_type == "grouped_xauc":
            self._metric_modules[metric_name] = GroupedXAUC(
                metric_kwargs["max_pairs_per_group"]
            )
        elif metric_type == "normalized_entropy":
            assert num_class <= 2, (
                f"num_class must less than 2 when metric type is {metric_type}"
            )
            self._metric_modules[metric_name] = NormalizedEntropy(**metric_kwargs)
        else:
            raise ValueError(f"{metric_type} is not supported for this model")

    def _init_train_metric_impl(
        self, metric_cfg: TrainMetricConfig, num_class: int = 1, suffix: str = ""
    ) -> None:
        metric_type = metric_cfg.WhichOneof("metric")
        oneof_metric_cfg = getattr(metric_cfg, metric_type)
        metric_kwargs = config_to_kwargs(oneof_metric_cfg)
        metric_name = metric_type + suffix
        if metric_type == "weighted_gauc":
            if num_class > 2:
                raise ValueError("weighted_gauc requires binary classification")
            if metric_cfg.HasField("decay_rate") or metric_cfg.HasField("decay_step"):
                raise ValueError(
                    "weighted_gauc is epoch based; do not set decay fields"
                )
            self._epoch_train_metric_modules[metric_name] = WeightedGAUC()
            return
        if metric_type == "auc":
            assert num_class <= 2, (
                f"num_class must less than 2 when metric type is {metric_type}"
            )
            metric_module = DecayAUC(**metric_kwargs)
        elif metric_type == "mean_absolute_error":
            metric_module = torchmetrics.MeanAbsoluteError()
        elif metric_type == "mean_squared_error":
            metric_module = torchmetrics.MeanSquaredError()
        elif metric_type == "accuracy":
            metric_module = torchmetrics.Accuracy(
                task="multiclass" if num_class > 1 else "binary",
                num_classes=num_class,
                **metric_kwargs,
            )
        elif metric_type == "xauc":
            metric_module = XAUC(**metric_kwargs)
        else:
            raise ValueError(f"{metric_type} is not supported for this model")
        self._train_metric_modules[metric_name] = TrainMetricWrapper(
            metric_module, metric_cfg.decay_rate, metric_cfg.decay_step
        )

    def init_metric(self) -> None:
        """Initialize metric modules."""
        for metric_cfg in self._base_model_config.metrics:
            self._init_metric_impl(metric_cfg, self._num_class)
        for loss_cfg in self._base_model_config.losses:
            self._init_loss_metric_impl(loss_cfg)
        for metric_cfg in self._base_model_config.train_metrics:
            self._init_train_metric_impl(metric_cfg, self._num_class)

    def _update_metric_impl(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Batch,
        label: torch.Tensor,
        metric_cfg: MetricConfig,
        num_class: int = 1,
        suffix: str = "",
    ) -> None:
        metric_type = metric_cfg.WhichOneof("metric")
        oneof_metric_cfg = getattr(metric_cfg, metric_type)
        metric_name = metric_type + suffix

        if metric_type == "auc":
            pred = (
                predictions["probs" + suffix]
                if num_class == 1
                else predictions["probs1" + suffix]
            )
            self._metric_modules[metric_name].update(pred, label)
        elif metric_type == "multiclass_auc":
            pred = predictions["probs" + suffix]
            self._metric_modules[metric_name].update(pred, label)
        elif metric_type == "mean_absolute_error":
            pred = predictions["y" + suffix]
            self._metric_modules[metric_name].update(pred, label)
        elif metric_type == "mean_squared_error":
            pred = predictions["y" + suffix]
            self._metric_modules[metric_name].update(pred, label)
        elif metric_type == "accuracy":
            pred = predictions["probs" + suffix]
            self._metric_modules[metric_name].update(pred, label)
        elif metric_type in ("grouped_auc", "weighted_gauc"):
            pred = (
                predictions["probs" + suffix]
                if num_class == 1
                else predictions["probs1" + suffix]
            )
            grouping_key = _group_ids(
                predictions, batch, oneof_metric_cfg.grouping_key, label.size(0)
            )
            self._metric_modules[metric_name].update(pred, label, grouping_key)
        elif metric_type == "xauc":
            pred = predictions["y" + suffix]
            self._metric_modules[metric_name].update(pred, label)
        elif metric_type == "grouped_xauc":
            pred = predictions["y" + suffix]
            grouping_key = _group_ids(
                predictions, batch, oneof_metric_cfg.grouping_key, label.size(0)
            )
            self._metric_modules[metric_name].update(pred, label, grouping_key)
        elif metric_type == "normalized_entropy":
            pred = predictions["probs" + suffix]
            self._metric_modules[metric_name].update(pred, label)
        else:
            raise ValueError(f"{metric_type} is not supported for this model")

    def _update_train_metric_impl(
        self,
        predictions: Dict[str, torch.Tensor],
        batch: Batch,
        label: torch.Tensor,
        metric_cfg: TrainMetricConfig,
        num_class: int = 1,
        suffix: str = "",
    ) -> None:
        metric_type = metric_cfg.WhichOneof("metric")
        metric_name = metric_type + suffix
        if metric_type == "weighted_gauc":
            pred = (
                predictions["probs" + suffix]
                if num_class == 1
                else predictions["probs1" + suffix]
            )
            grouping_key = _group_ids(
                predictions, batch, metric_cfg.weighted_gauc.grouping_key, label.size(0)
            )
            self._epoch_train_metric_modules[metric_name].update(
                pred, label, grouping_key
            )
        elif metric_type == "auc":
            pred = (
                predictions["probs" + suffix]
                if num_class == 1
                else predictions["probs1" + suffix]
            )
            self._train_metric_modules[metric_name].update(pred, label)
        elif metric_type == "mean_absolute_error":
            pred = predictions["y" + suffix]
            self._train_metric_modules[metric_name].update(pred, label)
        elif metric_type == "mean_squared_error":
            pred = predictions["y" + suffix]
            self._train_metric_modules[metric_name].update(pred, label)
        elif metric_type == "accuracy":
            pred = predictions["probs" + suffix]
            self._train_metric_modules[metric_name].update(pred, label)
        elif metric_type == "xauc":
            pred = predictions["y" + suffix]
            self._train_metric_modules[metric_name].update(pred, label)
        else:
            raise ValueError(f"{metric_type} is not supported for this model")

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
        for metric_cfg in self._base_model_config.metrics:
            self._update_metric_impl(
                predictions,
                batch,
                self.get_label(batch, self._label_name),
                metric_cfg,
                num_class=self._num_class,
            )
        if losses is not None:
            for loss_cfg in self._base_model_config.losses:
                self._update_loss_metric_impl(
                    losses, batch, self.get_label(batch, self._label_name), loss_cfg
                )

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
        for metric_cfg in self._base_model_config.train_metrics:
            self._update_train_metric_impl(
                predictions,
                batch,
                self.get_label(batch, self._label_name),
                metric_cfg,
                num_class=self._num_class,
            )
