# 训练后预测概率校准

用离线预测表拟合校准器，再将同一份 `calibration.json` 用于 Checkpoint 预测和离线导出。适用于排序模型的二分类预测概率。每个目标每行提供一个概率，各目标独立拟合，支持分别选择样本空间和算法。

## 生成离线预测

选择独立于训练的数据，优先使用真实曝光分布，并等到转化窗口结束。下面的示例保留点击和转化标签，还可以直接使用其他流程产生的预测表。

```bash
torchrun --nproc-per-node=2 -m tzrec.predict \
  --pipeline_config_path pipeline.config \
  --checkpoint_path model/model.ckpt-10000 \
  --predict_input_path 'data/calibration/*.parquet' \
  --predict_output_path predictions_raw/ \
  --reserved_columns click,conversion \
  --output_columns probs_ctr,probs_cvr
```

## 拟合与评估

将以下配置保存为 `calibration.config`。CTR 使用全部曝光样本，条件 CVR 使用 `click > 0` 的样本。若需要校准联合点击转化概率 CTCVR，通常也使用全部曝光样本。

```protobuf
calibrators {
    prediction_name: "probs_ctr"
    label_name: "click"
    smoothed_isotonic {}
}
calibrators {
    prediction_name: "probs_cvr"
    label_name: "conversion"
    task_space_indicator_label: "click"
    smoothed_isotonic { num_bins: 1024 }
}
```

- 参与拟合的行要求概率列是有限浮点值且位于 `[0, 1]`，标签列只接受 `0`、`1` 或布尔值。任务指示列必须存在且每行有有限值。未选中的行允许概率或标签为空。
- 平滑保序回归使用固定等宽桶，按样本数合并经验正样本率违例的相邻桶。它在合并桶的平均预测概率之间线性插值，区间外取端点值。默认 `num_bins` 为 4096，可根据概率分布和独立评估结果调整。
- 默认输出名为 `calibrated_<prediction_name>`。可通过 `output_name` 自定义输出名，或显式设为原预测名以覆盖该列。所有校准器都从原始预测取值。校准值为 FP32，标签和任务指示列只用于拟合与评估。

```bash
python -m tzrec.calibrate \
  --input_path 'predictions_raw/*.parquet' \
  --calibration_config_path calibration.config \
  --output_path calibration.json \
  --eval_input_path 'holdout_predictions_raw/*.parquet'
```

也可用 `torchrun --nproc-per-node=4 -m tzrec.calibrate` 在 CPU 上并行读取和拟合。支持 Parquet、MaxCompute/ODPS 和 CSV。CSV 表头应包含配置中的列名，概率列应以浮点数表示。使用 ODPS 时输入形如 `odps://project/tables/predictions`，沿用环境中的 ODPS 凭证和 endpoint，可用 `--odps_data_quota_name` 指定读取 quota。无法从路径推断 Reader 时，可用 `--reader_type` 或 `--eval_reader_type` 显式指定，例如 `ParquetReader`。默认 `--batch_size` 为 65536。

设置 `--eval_input_path` 时，指标写入 `calibration_metrics.json`，也可用 `--metrics_output_path` 指定路径。评估集应与拟合集独立，并使用同一模型的原始预测。指标包括每个目标的样本数、平均预测值、平均标签、PCOC、20 个等宽桶的 ECE、Brier Score 和 LogLoss。没有正样本时 PCOC 为 `null`。LogLoss 只在计算指标时对概率进行裁剪。评估成功后才发布校准产物，各文件分别写入。

分桶合并和端点裁剪可能产生同分，建议同时在独立数据上评估排序指标。各目标独立校准后，CTR、CVR 和 CTCVR 之间的乘积关系可能改变。

## 使用 Checkpoint 或导出模型预测

生成原始预测、使用校准产物和导出模型时，应选择同一份 Checkpoint 权重和 EMA 设置。

```bash
torchrun --nproc-per-node=2 -m tzrec.predict \
  --pipeline_config_path pipeline.config \
  --checkpoint_path model/model.ckpt-10000 \
  --calibration_path calibration.json \
  --predict_input_path 'data/test/*.parquet' \
  --predict_output_path predictions_calibrated/ \
  --output_columns calibrated_probs_ctr,calibrated_probs_cvr
```

```bash
torchrun --nproc-per-node=1 -m tzrec.export \
  --pipeline_config_path pipeline.config \
  --checkpoint_path model/model.ckpt-10000 \
  --calibration_path calibration.json \
  --export_dir export/
```

普通排序和分布式 Embedding 排序的 TorchScript 与 AOTInductor 导出会把校准编入模型。导出目录附带 `calibration.json` 供审计。部署只需要原有模型文件和元数据，即使删去这份 JSON 也能执行校准。使用 `tzrec.predict --scripted_model_path export/` 时直接请求校准输出名。TensorRT、RTP、双塔、TDM、生成式推荐以及训练内在线 dense export 暂不支持校准。

## 自定义校准算法

可以在外部 Python 项目中编写 `BaseCalibrator` 子类，并让类所在模块导入自己的 protobuf 绑定。仅从可信来源加载配置和产物，`class_path` 会导入并执行相应 Python 模块。

例如，在 `my_project` 中生成 `calibration_pb2.py`，其中 `my_project.MeanOptions` 含有 `optional double bias = 1 [default = 0.0];`。以下配置引用该选项。

```protobuf
calibrators {
    prediction_name: "probs_ctr"
    label_name: "click"
    custom_calibrator {
        class_path: "my_project.calibration.MeanCalibrator"
        config {
            [type.googleapis.com/my_project.MeanOptions] { bias: 0.01 }
        }
    }
}
```

在 `my_project/calibration.py` 中实现该类。示例使用全部有效样本的真实率，加上配置的偏移。

```python
import torch
import torch.distributed as dist
from torch import nn

from my_project.calibration_pb2 import MeanOptions
from tzrec.calibration.calibrator import BaseCalibrator


class MeanTransform(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))

    def forward(self, probabilities):
        return torch.zeros_like(probabilities, dtype=torch.float32) + self.mean


class MeanCalibrator(BaseCalibrator):
    def __init__(self, config):
        assert isinstance(config, MeanOptions)
        self.bias = config.bias
        self.stats = torch.zeros(2, dtype=torch.float64)

    def update(self, predictions, labels):
        self.stats[0] += labels.sum()
        self.stats[1] += labels.numel()

    def compute(self):
        stats = self.stats.clone()
        if dist.is_initialized():
            dist.all_reduce(stats)
        mean = float(stats[0] / stats[1]) + self.bias
        return {"mean": min(1.0, max(0.0, mean))}

    @classmethod
    def build_module(cls, params):
        return MeanTransform(params["mean"])
```

`update()` 接收已过滤的 CPU Tensor。各 rank 可有不同数量的批次，须在 `compute()` 统一聚合并返回一致的 JSON 参数。`build_module()` 仅用 JSON 参数重建变换。变换保持输入形状和设备，输出 FP32 概率。拟合、Checkpoint 预测和导出环境都需要能导入外部包。使用目标后端可捕获的 Tensor 算子时，加载导出模型无需导入 Python 类，自定义原生算子仍需要对应运行时。
