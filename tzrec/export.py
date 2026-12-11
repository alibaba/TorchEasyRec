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
import json

from tzrec.main import export

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline_config_path",
        type=str,
        default=None,
        help="Path to pipeline config file.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="checkpoint to be evaled, if not specified, use the latest checkpoint in "
        "train_config.model_dir.",
    )
    parser.add_argument(
        "--export_dir",
        type=str,
        default=None,
        help="directory where model should be exported to.",
    )
    parser.add_argument(
        "--asset_files",
        type=str,
        default=None,
        help="more files will be copied to export_dir.",
    )
    parser.add_argument(
        "--additional_export_config",
        type=str,
        default=None,
        help="JSON string of extra key/value pairs merged into model_acc.json, "
        'e.g. \'{"cand_seq_pk": "cand_seq"}\' for DlrmHSTU.',
    )
    parser.add_argument(
        "--item_input_path",
        type=str,
        default=None,
        help="Optional input path for the item-tower's predict-mode "
        "dataloader. When set, the item tower reads from this path "
        "(a one-row-per-item table matching the scalar export view) "
        "instead of `train_input_path`.",
    )
    parser.add_argument(
        "--edit_config_json",
        type=str,
        default=None,
        help='edit pipeline config str, example: {"model_dir":"experiments/",'
        '"feature_configs[0].raw_feature.boundaries":[4,5,6,7]}',
    )
    parser.add_argument("--calibration_path", help="Post-training calibration JSON")
    args, extra_args = parser.parse_known_args()

    additional_export_config = (
        json.loads(args.additional_export_config)
        if args.additional_export_config
        else None
    )

    export(
        args.pipeline_config_path,
        export_dir=args.export_dir,
        checkpoint_path=args.checkpoint_path,
        asset_files=args.asset_files,
        additional_export_config=additional_export_config,
        item_input_path=args.item_input_path,
        edit_config_json=args.edit_config_json,
        calibration_path=args.calibration_path,
    )
