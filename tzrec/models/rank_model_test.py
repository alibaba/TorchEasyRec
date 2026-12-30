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

import unittest
from typing import Dict, List, Optional

import torch
from parameterized import param, parameterized
from torchrec import JaggedTensor, KeyedJaggedTensor, KeyedTensor

from tzrec.constant import TARGET_REPEAT_INTERLEAVE_KEY
from tzrec.datasets.utils import BASE_DATA_GROUP, Batch
from tzrec.features.feature import BaseFeature
from tzrec.loss.jrc_loss import JRCLoss
from tzrec.loss.listwise_rank_loss import ListwiseRankLoss
from tzrec.models.model import TrainWrapper
from tzrec.models.rank_model import RankModel, _group_ids
from tzrec.protos import loss_pb2, metric_pb2, model_pb2
from tzrec.protos.model_pb2 import ModelConfig
from tzrec.utils.test_util import (
    TestGraphType,
    create_test_model,
    parameterized_name_func,
)


class _TestClassficationModel(RankModel):
    def __init__(
        self,
        model_config: ModelConfig,
        features: List[BaseFeature],
        labels: List[str],
        sample_weights: Optional[List[str]] = None,
    ) -> None:
        super().__init__(model_config, features, labels, sample_weights)

    def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
        dense_feat_kt = batch.dense_features[BASE_DATA_GROUP]
        y = dense_feat_kt.values()
        return self._output_to_prediction(y)


class _TestJaggedModel(_TestClassficationModel):
    """Publishes per-request candidate counts like the DlrmHSTU family.

    Sparse features are carried once per request (2 rows), dense logits and
    labels once per candidate (6 rows).
    """

    def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
        predictions = super().predict(batch)
        predictions[TARGET_REPEAT_INTERLEAVE_KEY] = torch.tensor([2, 4])
        return predictions


class _TestRegressionModel(RankModel):
    def __init__(
        self,
        model_config: ModelConfig,
        features: List[BaseFeature],
        labels: List[str],
        sample_weights: Optional[List[str]] = None,
    ) -> None:
        super().__init__(model_config, features, labels, sample_weights)

    def predict(self, batch: Batch) -> Dict[str, torch.Tensor]:
        dense_feat_kt = batch.dense_features[BASE_DATA_GROUP]
        y = dense_feat_kt.values()
        return self._output_to_prediction(y)


class RankModelTest(unittest.TestCase):
    def test_train_and_eval_metric_predictions(self):
        metrics = [
            {"auc": metric_pb2.AUC()},
            {"accuracy": metric_pb2.Accuracy()},
            {"mean_absolute_error": metric_pb2.MeanAbsoluteError()},
            {"mean_squared_error": metric_pb2.MeanSquaredError()},
            {"xauc": metric_pb2.XAUC(in_batch=True)},
        ]
        config = ModelConfig(
            num_class=2,
            metrics=[metric_pb2.MetricConfig(**cfg) for cfg in metrics],
            train_metrics=[
                metric_pb2.TrainMetricConfig(decay_step=1, **cfg) for cfg in metrics
            ],
        )
        model = RankModel(config, [], ["label"])
        model.init_metric()
        batch = Batch(labels={"label": torch.tensor([0, 1])})
        predictions = {
            "probs": torch.tensor([[0.8, 0.2], [0.1, 0.9]]),
            "probs1": torch.tensor([0.2, 0.9]),
            "y": torch.tensor([2.0, -1.0]),
        }
        model.update_train_metric(predictions, batch)
        model.update_metric(predictions, batch)
        for result in (model.compute_train_metric(), model.compute_metric()):
            self.assertEqual(result["auc"].item(), 1.0)
            self.assertEqual(result["accuracy"].item(), 1.0)
            self.assertEqual(result["mean_absolute_error"].item(), 2.0)
            self.assertEqual(result["mean_squared_error"].item(), 4.0)
            self.assertEqual(result["xauc"].item(), 0.0)

    @parameterized.expand(
        [("float32",), ("float16",), ("bfloat16",)],
        name_func=parameterized_name_func,
    )
    def test_dummy_metric_inputs(self, dtype):
        config = ModelConfig(
            metrics=[
                metric_pb2.MetricConfig(accuracy=metric_pb2.Accuracy()),
                metric_pb2.MetricConfig(
                    grouped_xauc=metric_pb2.GroupedXAUC(grouping_key="id")
                ),
            ]
        )
        model = RankModel(config, [], ["label"])
        model.init_metric()
        batch = Batch(
            dummy=True,
            labels={"label": torch.tensor([1.0, 0.0])},
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["id"],
                    values=torch.tensor([1, 1]),
                    lengths=torch.tensor([1, 1]),
                )
            },
        )
        pred = torch.tensor([0.8, 0.2], dtype=getattr(torch, dtype))
        model.update_dummy_metric({"probs": pred, "y": pred}, batch)
        self.assertEqual(model._metric_modules["accuracy"].update_count, 0)
        metric = model._metric_modules["grouped_xauc"]
        self.assertEqual(metric.update_count, 1)
        self.assertEqual(metric.max_pairs_per_group, 100)
        for samples, expected in (
            (metric.preds[0], torch.float64),
            (metric.target[0], torch.float64),
            (metric.grouping_key[0], torch.int64),
        ):
            self.assertEqual(samples.shape, (0,))
            self.assertEqual(samples.dtype, expected)

    def test_passthrough_group_ids(self):
        ids = torch.tensor([2**53 + 1, 2**53 + 2])
        batch = Batch(
            passthrough_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["session"], values=ids, lengths=torch.tensor([1, 1])
                )
            }
        )
        predictions = {TARGET_REPEAT_INTERLEAVE_KEY: torch.tensor([2, 1])}
        torch.testing.assert_close(
            _group_ids(predictions, batch, "session", 3), ids[[0, 0, 1]]
        )
        with self.assertRaisesRegex(KeyError, "Missing grouping ID missing"):
            _group_ids({}, batch, "missing", 3)

    def test_grouped_xauc_from_proto(self):
        config = model_pb2.ModelConfig(
            metrics=[
                metric_pb2.MetricConfig(
                    grouped_xauc=metric_pb2.GroupedXAUC(
                        grouping_key="user_id", max_pairs_per_group=5
                    )
                )
            ]
        )
        model = _TestRegressionModel(config, [], ["label"])
        model.init_metric()
        self.assertEqual(model._metric_modules["grouped_xauc"].max_pairs_per_group, 5)
        batch = Batch(
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["user_id"],
                    values=torch.tensor([1, 1, 2, 2]),
                    lengths=torch.tensor([1, 1, 1, 1]),
                )
            },
            labels={"label": torch.tensor([1.0, 2.0, 2.0, 1.0])},
        )
        predictions = {"y": torch.tensor([0.1, 0.2, 0.3, 0.4])}
        model.update_metric(predictions, batch)
        torch.testing.assert_close(
            model.compute_metric()["grouped_xauc"], torch.tensor(0.5)
        )

    def test_weighted_grouped_auc_from_proto(self):
        config = model_pb2.ModelConfig(
            metrics=[
                metric_pb2.MetricConfig(
                    grouped_auc=metric_pb2.GroupedAUC(grouping_key="user_id")
                ),
                metric_pb2.MetricConfig(
                    grouped_auc=metric_pb2.GroupedAUC(
                        grouping_key="user_id", weighted=True
                    )
                ),
            ]
        )
        model = _TestRegressionModel(config, [], ["label"])
        model.init_metric()
        self.assertFalse(model._metric_modules["grouped_auc"].weighted)
        self.assertTrue(model._metric_modules["weighted_gauc"].weighted)
        batch = Batch(
            sparse_features={
                BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                    keys=["user_id"],
                    values=torch.tensor([1, 1, 2, 2, 2, 2]),
                    lengths=torch.tensor([1, 1, 1, 1, 1, 1]),
                )
            },
            labels={"label": torch.tensor([0, 1, 0, 1, 1, 0])},
        )
        # group 1 ranks 1.0 with two samples, group 2 ranks 0.5 with four.
        predictions = {"probs": torch.tensor([0.1, 0.9, 0.1, 0.2, 0.3, 0.4])}
        model.update_metric(predictions, batch)
        results = model.compute_metric()
        torch.testing.assert_close(results["grouped_auc"], torch.tensor(0.75))
        torch.testing.assert_close(results["weighted_gauc"], torch.tensor(2 / 3))

    def test_rejects_duplicated_weighted_grouped_auc(self):
        grouped = metric_pb2.MetricConfig(
            grouped_auc=metric_pb2.GroupedAUC(grouping_key="user_id", weighted=True)
        )
        config = model_pb2.ModelConfig(metrics=[grouped, grouped])
        model = _TestRegressionModel(config, [], ["label"])
        with self.assertRaisesRegex(ValueError, "duplicated weighted_gauc"):
            model.init_metric()

    def test_weighted_grouped_auc_rejects_multiclass(self):
        config = model_pb2.ModelConfig(
            num_class=3,
            metrics=[
                metric_pb2.MetricConfig(
                    grouped_auc=metric_pb2.GroupedAUC(
                        grouping_key="user_id", weighted=True
                    )
                )
            ],
        )
        model = _TestRegressionModel(config, [], ["label"])
        with self.assertRaises(AssertionError):
            model.init_metric()

    @parameterized.expand(
        [
            [TestGraphType.NORMAL, False],
            [TestGraphType.FX_TRACE, False],
            [TestGraphType.NORMAL, True],
            [TestGraphType.FX_TRACE, True],
        ]
    )
    def test_binary_classification_model(self, graph_type, weighted):
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(binary_cross_entropy=loss_pb2.BinaryCrossEntropy())
            ],
            metrics=[
                metric_pb2.MetricConfig(auc=metric_pb2.AUC()),
                metric_pb2.MetricConfig(
                    grouped_auc=metric_pb2.GroupedAUC(grouping_key="id_a")
                ),
                metric_pb2.MetricConfig(accuracy=metric_pb2.Accuracy()),
            ],
        )
        if weighted:
            model = _TestClassficationModel(
                model_config=model_config,
                features=[],
                labels=["label"],
                sample_weights=["weight"],
            )
        else:
            model = _TestClassficationModel(
                model_config=model_config, features=[], labels=["label"]
            )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=torch.tensor([1, 1]), lengths=torch.tensor([1, 1])
        )
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
        )
        label = torch.tensor([0, 1])
        weight = torch.tensor([1.0, 2.0])
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
            sample_weights={"weight": weight},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        if weighted:
            expected_total_loss = torch.tensor(0.6356)
        else:
            expected_total_loss = torch.tensor(0.6762)
        expected_logits = torch.tensor([0.2000, 0.3000])
        expected_probs = torch.tensor([0.5498, 0.5744])
        expected_auc = torch.tensor(1.0)
        expected_gauc = torch.tensor(1.0)
        expected_acc = torch.tensor(0.5)
        torch.testing.assert_close(
            total_loss, expected_total_loss, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            losses["binary_cross_entropy"],
            expected_total_loss,
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(
            predictions["logits"], expected_logits, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            predictions["probs"], expected_probs, rtol=1e-4, atol=1e-4
        )

        if graph_type == TestGraphType.NORMAL:
            model.model.update_metric(predictions, batch)
            metric_result = model.model.compute_metric()
            torch.testing.assert_close(
                metric_result["auc"], expected_auc, rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                metric_result["grouped_auc"], expected_gauc, rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                metric_result["accuracy"], expected_acc, rtol=1e-4, atol=1e-4
            )

    @parameterized.expand(
        [
            param("plain", graph_type=TestGraphType.NORMAL, weighted=False),
            param("plain_fx", graph_type=TestGraphType.FX_TRACE, weighted=False),
            param("sample_weighted", graph_type=TestGraphType.NORMAL, weighted=True),
            param(
                "sample_weighted_fx", graph_type=TestGraphType.FX_TRACE, weighted=True
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_loss_weight_scales_loss(self, _name, graph_type, weighted):
        """``LossConfig.weight`` scales the loss after the sample-weight step.

        Same batch and same expected values as
        ``test_binary_classification_model``, so a weight folded into the
        sample weights instead -- which would renormalize away -- would not
        reproduce them.
        """
        loss_weight = 0.5
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(
                    binary_cross_entropy=loss_pb2.BinaryCrossEntropy(),
                    weight=loss_weight,
                )
            ],
            metrics=[metric_pb2.MetricConfig(auc=metric_pb2.AUC())],
        )
        model = _TestClassficationModel(
            model_config=model_config,
            features=[],
            labels=["label"],
            sample_weights=["weight"] if weighted else None,
        )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=torch.tensor([1, 1]), lengths=torch.tensor([1, 1])
        )
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
        )
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": torch.tensor([0, 1])},
            sample_weights={"weight": torch.tensor([1.0, 2.0])},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        expected_loss = torch.tensor(0.6356 if weighted else 0.6762) * loss_weight
        torch.testing.assert_close(total_loss, expected_loss, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            losses["binary_cross_entropy"], expected_loss, rtol=1e-4, atol=1e-4
        )

        if graph_type == TestGraphType.NORMAL:
            model.model.update_metric(predictions, batch, losses)
            metric_result = model.model.compute_metric()
            torch.testing.assert_close(
                metric_result["binary_cross_entropy"],
                expected_loss,
                rtol=1e-4,
                atol=1e-4,
            )

    @parameterized.expand(
        [
            [TestGraphType.NORMAL],
            [TestGraphType.FX_TRACE],
        ]
    )
    def test_binary_classification_model_with_jagged_label(self, graph_type):
        """A label stored as a list column is used like an ordinary label."""
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(binary_cross_entropy=loss_pb2.BinaryCrossEntropy())
            ],
            metrics=[metric_pb2.MetricConfig(auc=metric_pb2.AUC())],
        )
        model = _TestClassficationModel(
            model_config=model_config, features=[], labels=["label"]
        )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
        )
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={},
            jagged_labels={
                "label": JaggedTensor(
                    values=torch.tensor([0, 1]), lengths=torch.tensor([1, 1])
                )
            },
        )
        total_loss, (losses, predictions, batch) = model(batch)

        torch.testing.assert_close(
            total_loss, torch.tensor(0.6762), rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            predictions["probs"], torch.tensor([0.5498, 0.5744]), rtol=1e-4, atol=1e-4
        )

        if graph_type == TestGraphType.NORMAL:
            model.model.update_metric(predictions, batch)
            metric_result = model.model.compute_metric()
            torch.testing.assert_close(
                metric_result["auc"], torch.tensor(1.0), rtol=1e-4, atol=1e-4
            )

    @parameterized.expand(
        [
            [TestGraphType.NORMAL],
            [TestGraphType.FX_TRACE],
        ]
    )
    def test_binary_classification_model_with_label_smoothing(self, graph_type):
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(
                    binary_cross_entropy=loss_pb2.BinaryCrossEntropy(
                        label_smoothing=0.1
                    )
                )
            ],
            metrics=[
                metric_pb2.MetricConfig(auc=metric_pb2.AUC()),
            ],
        )
        model = _TestClassficationModel(
            model_config=model_config, features=[], labels=["label"]
        )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=torch.tensor([1, 1]), lengths=torch.tensor([1, 1])
        )
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
        )
        label = torch.tensor([0, 1])
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        # With label_smoothing=0.1, labels [0,1] become [0.05, 0.95]
        # BCEWithLogitsLoss([0.2, 0.3], [0.05, 0.95]) = 0.6787
        expected_total_loss = torch.tensor(0.6787)
        torch.testing.assert_close(
            total_loss, expected_total_loss, rtol=1e-4, atol=1e-4
        )

    @parameterized.expand(
        [
            [TestGraphType.NORMAL],
            [TestGraphType.FX_TRACE],
        ]
    )
    def test_regression_model(self, graph_type):
        model_config = model_pb2.ModelConfig(
            losses=[loss_pb2.LossConfig(l2_loss=loss_pb2.L2Loss())],
            metrics=[
                metric_pb2.MetricConfig(
                    mean_absolute_error=metric_pb2.MeanAbsoluteError()
                ),
                metric_pb2.MetricConfig(
                    mean_squared_error=metric_pb2.MeanSquaredError()
                ),
            ],
        )
        model = _TestRegressionModel(
            model_config=model_config, features=[], labels=["label"]
        )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=torch.tensor([1, 1]), lengths=torch.tensor([1, 1])
        )
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
        )
        label = torch.tensor([0, 1])
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        expected_total_loss = torch.tensor(0.2650)
        expected_y = torch.tensor([0.2000, 0.3000])
        expected_mae = torch.tensor(0.45)
        expected_mse = torch.tensor(0.2650)
        torch.testing.assert_close(
            total_loss, expected_total_loss, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            losses["l2_loss"],
            expected_total_loss,
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(predictions["y"], expected_y, rtol=1e-4, atol=1e-4)
        if graph_type == TestGraphType.NORMAL:
            model.model.update_metric(predictions, batch)
            metric_result = model.model.compute_metric()
            torch.testing.assert_close(
                metric_result["mean_absolute_error"], expected_mae, rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                metric_result["mean_squared_error"], expected_mse, rtol=1e-4, atol=1e-4
            )

    @parameterized.expand(
        [
            [TestGraphType.NORMAL],
            [TestGraphType.FX_TRACE],
        ]
    )
    def test_multi_classification_model(self, graph_type):
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(
                    softmax_cross_entropy=loss_pb2.SoftmaxCrossEntropy()
                )
            ],
            metrics=[
                metric_pb2.MetricConfig(auc=metric_pb2.AUC()),
                metric_pb2.MetricConfig(multiclass_auc=metric_pb2.MulticlassAUC()),
                metric_pb2.MetricConfig(accuracy=metric_pb2.Accuracy()),
            ],
            num_class=2,
        )
        model = _TestClassficationModel(
            model_config=model_config, features=[], labels=["label"]
        )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=torch.tensor([1, 1]), lengths=torch.tensor([1, 1])
        )
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2, 0.4], [0.3, 0.5]])]
        )
        label = torch.tensor([0, 1])
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        expected_total_loss = torch.tensor(0.6981)
        expected_logits = torch.tensor([[0.2000, 0.4000], [0.3000, 0.5000]])
        expected_probs = torch.tensor([[0.4502, 0.5498], [0.4502, 0.5498]])
        expected_auc = torch.tensor(0.5)
        expected_mauc = torch.tensor(0.5)
        expected_acc = torch.tensor(0.5)
        torch.testing.assert_close(
            total_loss, expected_total_loss, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            losses["softmax_cross_entropy"],
            expected_total_loss,
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(
            predictions["logits"], expected_logits, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            predictions["probs"], expected_probs, rtol=1e-4, atol=1e-4
        )

        if graph_type == TestGraphType.NORMAL:
            model.model.update_metric(predictions, batch)
            metric_result = model.model.compute_metric()
            torch.testing.assert_close(
                metric_result["auc"], expected_auc, rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                metric_result["multiclass_auc"], expected_mauc, rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                metric_result["accuracy"], expected_acc, rtol=1e-4, atol=1e-4
            )

    @parameterized.expand(
        [[TestGraphType.NORMAL], [TestGraphType.FX_TRACE]],
        name_func=parameterized_name_func,
    )
    def test_listwise_rank_loss_with_session(self, graph_type):
        """``session_name`` groups the rows of a flat batch into lists.

        Rows are deliberately not sorted by session. Session 1 holds one
        positive and two negatives and is the only list that counts; session
        2 is all-positive and session 3 has a single row, so both are masked
        out but still count in the mean's denominator.
        """
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(binary_cross_entropy=loss_pb2.BinaryCrossEntropy()),
                loss_pb2.LossConfig(
                    listwise_rank_loss=loss_pb2.ListwiseRankLoss(
                        session_name="id_a", learnable_temperature=False
                    ),
                    weight=0.5,
                ),
            ],
        )
        model = _TestClassficationModel(
            model_config=model_config, features=[], labels=["label"]
        )
        model = TrainWrapper(model)
        model = create_test_model(model, graph_type)

        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"],
            values=torch.tensor([1, 2, 1, 2, 1, 3]),
            lengths=torch.tensor([1, 1, 1, 1, 1, 1]),
        )
        logits = torch.tensor([0.2, 0.3, -0.1, 0.5, 0.1, 0.4])
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[logits.unsqueeze(1)]
        )
        label = torch.tensor([0, 1, 1, 1, 0, 0])
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        session1 = torch.log_softmax(logits[[0, 2, 4]] / 0.07, dim=0)[1]
        expected_listwise = -session1 / 3 * 0.5
        expected_bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, label.float()
        )
        torch.testing.assert_close(
            losses["listwise_rank_loss"], expected_listwise, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            losses["binary_cross_entropy"], expected_bce, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            total_loss, expected_bce + expected_listwise, rtol=1e-4, atol=1e-4
        )

    def test_listwise_rank_loss_rejects_sample_weight(self):
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(
                    listwise_rank_loss=loss_pb2.ListwiseRankLoss(session_name="id_a")
                )
            ],
        )
        model = _TestClassficationModel(
            model_config=model_config,
            features=[],
            labels=["label"],
            sample_weights=["weight"],
        )
        with self.assertRaisesRegex(ValueError, "per-sample weights"):
            TrainWrapper(model)

    def test_listwise_rank_loss_needs_list_source(self):
        model_config = model_pb2.ModelConfig(
            losses=[
                loss_pb2.LossConfig(listwise_rank_loss=loss_pb2.ListwiseRankLoss())
            ],
        )
        model = TrainWrapper(
            _TestClassficationModel(
                model_config=model_config, features=[], labels=["label"]
            )
        )
        dense_feature = KeyedTensor.from_tensor_list(
            keys=["int_a"], tensors=[torch.tensor([[0.2], [0.3]])]
        )
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={},
            labels={"label": torch.tensor([0, 1])},
        )
        with self.assertRaisesRegex(ValueError, "session_name"):
            model(batch)

    @parameterized.expand(
        [[TestGraphType.NORMAL], [TestGraphType.FX_TRACE]],
        name_func=parameterized_name_func,
    )
    def test_jrc_loss_with_session(self, graph_type):
        model_config = model_pb2.ModelConfig(
            num_class=2,
            losses=[
                loss_pb2.LossConfig(
                    jrc_loss=loss_pb2.JRCLoss(session_name="id_a", alpha=0.3)
                )
            ],
        )
        model = TrainWrapper(
            _TestClassficationModel(
                model_config=model_config, features=[], labels=["label"]
            )
        )
        model = create_test_model(model, graph_type)

        ids = torch.tensor([1, 2, 1, 2, 1, 3])
        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=ids, lengths=torch.ones(6, dtype=torch.int64)
        )
        torch.manual_seed(0)
        logits = torch.randn(6, 2)
        dense_feature = KeyedTensor.from_tensor_list(keys=["int_a"], tensors=[logits])
        label = torch.tensor([0, 1, 1, 1, 0, 0])
        batch = Batch(
            dense_features={BASE_DATA_GROUP: dense_feature},
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
        )
        total_loss, (losses, predictions, batch) = model(batch)

        _, index, lengths = torch.unique(ids, return_inverse=True, return_counts=True)
        expected = JRCLoss(alpha=0.3)(logits, label, lengths, index)
        torch.testing.assert_close(losses["jrc_loss"], expected)
        torch.testing.assert_close(total_loss, expected)

    def test_published_counts_define_the_lists(self):
        """A model with per-request counts uses them; session_name is refused."""
        sparse_feature = KeyedJaggedTensor.from_lengths_sync(
            keys=["id_a"], values=torch.tensor([7, 7]), lengths=torch.tensor([1, 1])
        )
        torch.manual_seed(0)
        logits = torch.randn(6)
        label = torch.tensor([0, 1, 1, 0, 0, 1])
        batch = Batch(
            dense_features={
                BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                    keys=["int_a"], tensors=[logits.unsqueeze(1)]
                )
            },
            sparse_features={BASE_DATA_GROUP: sparse_feature},
            labels={"label": label},
        )

        def build(**listwise_kwargs):
            model_config = model_pb2.ModelConfig(
                losses=[
                    loss_pb2.LossConfig(
                        listwise_rank_loss=loss_pb2.ListwiseRankLoss(
                            learnable_temperature=False, **listwise_kwargs
                        )
                    )
                ],
            )
            return TrainWrapper(
                _TestJaggedModel(
                    model_config=model_config, features=[], labels=["label"]
                )
            )

        _, (losses, _, _) = build()(batch)
        expected = ListwiseRankLoss(learnable_temperature=False)(
            logits, label, torch.tensor([2, 4])
        )
        torch.testing.assert_close(losses["listwise_rank_loss"], expected)

        with self.assertRaisesRegex(ValueError, "only for models"):
            build(session_name="id_a")(batch)

    def test_jrc_session_spans_requests_on_published_counts(self):
        """Jrc's session_name repeats the request-level id over its candidates."""
        torch.manual_seed(0)
        logits = torch.randn(6, 2)
        label = torch.tensor([0, 1, 1, 0, 0, 1])
        model_config = model_pb2.ModelConfig(
            num_class=2,
            losses=[
                loss_pb2.LossConfig(jrc_loss=loss_pb2.JRCLoss(session_name="id_a"))
            ],
        )
        model = TrainWrapper(
            _TestJaggedModel(model_config=model_config, features=[], labels=["label"])
        )
        for ids, lengths in (([7, 7], [6]), ([7, 8], [2, 4])):
            batch = Batch(
                dense_features={
                    BASE_DATA_GROUP: KeyedTensor.from_tensor_list(
                        keys=["int_a"], tensors=[logits]
                    )
                },
                sparse_features={
                    BASE_DATA_GROUP: KeyedJaggedTensor.from_lengths_sync(
                        keys=["id_a"],
                        values=torch.tensor(ids),
                        lengths=torch.tensor([1, 1]),
                    )
                },
                labels={"label": label},
            )
            _, (losses, _, _) = model(batch)
            expected = JRCLoss()(logits, label, torch.tensor(lengths))
            torch.testing.assert_close(losses["jrc_loss"], expected, msg=str(ids))


if __name__ == "__main__":
    unittest.main()
