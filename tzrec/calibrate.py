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

import argparse

from tzrec.calibration.runner import run_calibration


def main() -> None:
    """Fit calibration parameters from an offline table of predictions."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--input_path", required=True, help="Predictions table or file glob"
    )
    parser.add_argument(
        "--calibration_config_path", required=True, help="Calibration text proto"
    )
    parser.add_argument(
        "--output_path", required=True, help="Destination calibration JSON"
    )
    parser.add_argument("--reader_type", help="Reader class if it cannot be inferred")
    parser.add_argument("--batch_size", type=int, default=65536)
    parser.add_argument("--eval_input_path", help="Independent holdout predictions")
    parser.add_argument("--eval_reader_type", help="Holdout reader class if needed")
    parser.add_argument(
        "--metrics_output_path", help="Destination holdout metrics JSON"
    )
    parser.add_argument(
        "--odps_data_quota_name", help="Storage API quota for ODPS inputs"
    )
    run_calibration(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
