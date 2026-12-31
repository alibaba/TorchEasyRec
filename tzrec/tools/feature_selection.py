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

import argparse
import os
from collections import Counter
from typing import Dict, Optional

from tzrec.utils.dist_util import init_process_group

try:
    # pyre-ignore [21]
    import matplotlib.pyplot as plt
except Exception:
    print("please install matplotlib !!!")
import pandas as pd
from torch.distributed.checkpoint import load

from tzrec.main import _create_features, _create_model
from tzrec.models.model import ScriptWrapper
from tzrec.modules.variational_dropout import VariationalDropout
from tzrec.protos.model_pb2 import FeatureGroupType
from tzrec.utils import checkpoint_util, config_util
from tzrec.utils.logging_util import logger


class VariationalDropoutFS:
    """Feature selection for group variational dropout.

    Args:
        config_path (str): Path to the pipeline config saved during training.
        model_dir (Optional[str]): Checkpoint path or model directory. If None,
            use the model directory in the pipeline config.
        output_dir (str): Directory for reports and the pruned config.
        topk (int): Number of features to retain per feature group.
        fg_path (Optional[str]): Path to the feature generator config.
        visualize (Optional[bool]): Plot feature importance for each group.
        clear_variational_dropout (bool): Remove dropout settings from the
            pruned config.
        analysis_only (bool): Write reports without generating a pruned config.
    """

    def __init__(
        self,
        config_path: str,
        model_dir: Optional[str],
        output_dir: str,
        topk: int,
        fg_path: Optional[str] = None,
        visualize: Optional[bool] = False,
        clear_variational_dropout: bool = True,
        analysis_only: bool = False,
    ) -> None:
        self._config_path = config_path
        self._model_dir = model_dir
        self._output_dir = output_dir
        self._topk = topk
        self._fg_path = fg_path
        self._visualize = visualize
        self._clear_variational_dropout = clear_variational_dropout
        self._analysis_only = analysis_only

    def _load_dropout_modules(self) -> Dict[str, VariationalDropout]:
        """Restore only the dropout logits, keyed by their full module paths."""
        pipeline_config = config_util.load_pipeline_config(self._config_path)
        data_config = pipeline_config.data_config
        # Build feature
        features = _create_features(list(pipeline_config.feature_configs), data_config)
        model = _create_model(
            pipeline_config.model_config,
            features,
            list(data_config.label_fields),
        )
        model = ScriptWrapper(model)
        modules = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, VariationalDropout)
        }
        if not modules:
            raise ValueError("No VariationalDropout modules found in the model.")
        checkpoint_path, _ = checkpoint_util.latest_checkpoint(
            self._model_dir or pipeline_config.model_dir
        )
        if not checkpoint_path:
            raise ValueError("checkpoint path should be specified.")
        model_ckpt_path = os.path.join(checkpoint_path, "model")
        logger.info(f"Restoring dropout logits from {model_ckpt_path}...")
        load(
            {f"{name}.feature_p": m.feature_p.detach() for name, m in modules.items()},
            checkpoint_id=model_ckpt_path,
            no_dist=True,
        )
        return modules

    def _dump_to_csv(
        self, feature_importance: Dict[str, float], group_name: str
    ) -> None:
        """Dump feature importance data to a csv file."""
        csv_path = os.path.join(
            self._output_dir, "feature_dropout_ratio_%s.csv" % group_name
        )
        df = pd.DataFrame(
            # pyre-fixme [6]
            columns=["feature_name", "mean_drop_p"],
            data=[list(kv) for kv in feature_importance.items()],
        )
        df.to_csv(csv_path, index=False)

    def _visualize_feature_importance(
        self, feature_importance: Dict[str, float], group_name: str
    ) -> None:
        """Draw feature importance histogram."""
        df = pd.DataFrame(
            # pyre-fixme [6]
            columns=["feature_name", "mean_drop_p"],
            data=[list(kv) for kv in feature_importance.items()],
        )
        df["color"] = ["red" if x < 0.5 else "green" for x in df["mean_drop_p"]]
        df.sort_values("mean_drop_p", inplace=True, ascending=False)
        df.reset_index(inplace=True)
        # Draw plot
        plt.figure(figsize=(90, 200), dpi=100)
        plt.hlines(y=df.index, xmin=0, xmax=df.mean_drop_p)
        for x, y, tex in zip(df.mean_drop_p, df.index, df.mean_drop_p):
            plt.text(
                x,
                y,
                round(tex, 2),
                horizontalalignment="right" if x < 0 else "left",
                verticalalignment="center",
                fontdict={"color": "red" if x < 0 else "green", "size": 14},
            )
        # Decorations
        plt.yticks(df.index, df.feature_name, fontsize=20)
        plt.title("Dropout Ratio", fontdict={"size": 30})
        plt.grid(linestyle="--", alpha=0.5)
        plt.xlim(0, 1)
        png = os.path.join(self._output_dir, "feature_dropout_pic_%s.png" % group_name)
        plt.savefig(png, format="png")

    def _process_config(
        self, feature_importance_map: Dict[str, Dict[str, float]]
    ) -> None:
        """Process model config with feature selection."""
        config = config_util.load_pipeline_config(self._config_path)
        useful_features = set()
        for feature_importance in feature_importance_map.values():
            for i, (feature_name, _) in enumerate(feature_importance.items()):
                if i < self._topk:
                    useful_features.add(feature_name)

        for feature_group in config.model_config.feature_groups:
            group_type = feature_group.group_type
            if (
                group_type
                in (FeatureGroupType.SEQUENCE, FeatureGroupType.JAGGED_SEQUENCE)
                or feature_group.group_name not in feature_importance_map
            ):
                useful_features.update(feature_group.feature_names)
            for sequence_groups in feature_group.sequence_groups:
                for feature_name in sequence_groups.feature_names:
                    useful_features.add(feature_name)

        feature_configs = []
        for feature_config in config.feature_configs:
            feat_type = feature_config.WhichOneof("feature")
            if feat_type == "sequence_feature":
                feature_configs.append(feature_config)
            else:
                feature = getattr(feature_config, feat_type)
                feature_name = feature.feature_name
                if feature_name in useful_features:
                    feature_configs.append(feature_config)
        config.ClearField("feature_configs")
        config.feature_configs.extend(feature_configs)

        for feature_group in config.model_config.feature_groups:
            group_name = feature_group.group_name
            if group_name in feature_importance_map:
                feature_importance = feature_importance_map[group_name]
                group_useful_features = set()
                for i, (feature_name, _) in enumerate(feature_importance.items()):
                    if i < self._topk:
                        group_useful_features.add(feature_name)

                feature_names = []
                for feature_name in feature_group.feature_names:
                    if feature_name in group_useful_features:
                        feature_names.append(feature_name)
                feature_group.ClearField("feature_names")
                feature_group.feature_names.extend(feature_names)

        if self._clear_variational_dropout:
            config.model_config.ClearField("variational_dropout")

        config_util.save_message(
            config, os.path.join(self._output_dir, os.path.basename(self._config_path))
        )

    def process(self) -> None:
        """Rank all gates and optionally prune standard input feature groups."""
        init_process_group()
        if int(os.environ.get("RANK", 0)) != 0:
            return
        os.makedirs(self._output_dir, exist_ok=True)
        modules = self._load_dropout_modules()
        counts = Counter(m.group_name for m in modules.values())
        rows = []
        feature_importance_map = {}
        for path, module in modules.items():
            group = module.group_name
            dims = module.features_dimension
            values = module.feature_p.detach().sigmoid().tolist()
            scores = dict(sorted(zip(dims, values), key=lambda item: item[1]))
            output_name = group if counts[group] == 1 else path
            self._dump_to_csv(scores, output_name)
            if self._visualize:
                self._visualize_feature_importance(scores, output_name)
            for feature, score in scores.items():
                rows.append((path, group, feature, dims[feature], score))
            if counts[group] == 1 and path.endswith(
                f".group_variational_dropouts.{group}"
            ):
                feature_importance_map[group] = scores

        report = pd.DataFrame(
            rows,
            columns=[
                "module_name",
                "group_name",
                "feature_name",
                "feature_dim",
                "mean_drop_p",
            ],
        )
        report.sort_values("mean_drop_p", kind="stable", inplace=True)
        report["group_rank"] = (
            report.groupby("module_name")["mean_drop_p"].rank(method="min").astype(int)
        )
        report["global_rank"] = report["mean_drop_p"].rank(method="min").astype(int)
        report.to_csv(
            os.path.join(self._output_dir, "feature_importance.csv"), index=False
        )
        if not self._analysis_only:
            if len(feature_importance_map) == len(modules):
                self._process_config(feature_importance_map)
            else:
                logger.warning(
                    "Skipping config pruning for custom or ambiguous dropout groups."
                )
        logger.info("Feature selection complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline_config_path",
        type=str,
        default=None,
        help="Path to pipeline config file.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Checkpoint or model directory. Defaults to the pipeline model_dir.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="feature selection out put directory",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=100,
        help="select topk importance features for each feature group",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="visualization feature selection result or not",
    )
    parser.add_argument(
        "--analysis_only",
        action="store_true",
        help="Write importance reports without generating a pruned model config.",
    )
    parser.add_argument(
        "--clear_variational_dropout",
        action="store_true",
        default=False,
        help="clear variational dropout config or not",
    )
    args, extra_args = parser.parse_known_args()
    fs = VariationalDropoutFS(
        args.pipeline_config_path,
        args.model_dir,
        args.output_dir,
        args.topk,
        visualize=args.visualize,
        clear_variational_dropout=args.clear_variational_dropout,
        analysis_only=args.analysis_only,
    )
    fs.process()
