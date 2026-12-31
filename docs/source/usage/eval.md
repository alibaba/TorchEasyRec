# 评估

## 评估命令

```bash
torchrun --master_addr=localhost --master_port=32555 \
    --nnodes=1 --nproc-per-node=2 --node_rank=0 \
    -m tzrec.eval \
    --pipeline_config_path experiments/multi_tower_din_taobao_local/pipeline.config \
    --eval_input_path data/taobao_data_eval/\*.parquet
```

- --pipeline_config_path: 评估用的配置文件
- --checkpoint_path: 指定要评估的checkpoint, 默认评估model_dir下面最新的checkpoint
- --checkpoint_partition: 在 `--checkpoint_path` 指定的模型目录中选择按 ODPS 分区保存的模型。未指定目录时使用配置中的 `model_dir`。分区标识须精确匹配，缺失或重复时会报错
- --eval_input_path: 评估数据的输入路径
- --eval_result_filename: 评估指标的结果文件名

例如，用训练至 1 月 1 日 23 时的模型评估次日 00 时的数据。结果中记录对应 checkpoint 的 global step。不同评估分区可分别指定结果文件名。

```bash
torchrun --standalone --nproc-per-node=2 -m tzrec.eval \
    --pipeline_config_path experiments/hourly/pipeline.config \
    --checkpoint_path experiments/hourly \
    --checkpoint_partition 'dt=20250101/hh=23' \
    --eval_input_path 'odps://p/tables/eval/dt=20250102/hh=00' \
    --eval_result_filename eval_20250102_00.txt
```

### 环境变量

- ODPS_ENDPOINT: 在PAI-DLC/PAI-DSW环境，数据为MaxCompute表的情况下需设置，详见[文档](../feature/data.md)的OdpsDataset章节
- ODPS_CONFIG_FILE_PATH: 在本地环境，数据为MaxCompute表的情况下需设置为odps_conf的路径，详见[文档](../feature/data.md)的OdpsDataset章节

## 评估配置

评估配置是指配置文件中的eval_config，详细参考[配置参考手册](../reference.md)

```
eval_config {
}
```

- num_steps: 评估的步数，默认为评估eval_input_path中指定的所有数据
- log_step_count_steps: 评估打印log和summary的步数间隔（如果打印时间间隔小于1s，会跳过打印）
- use_dense_ema: 是否使用稠密EMA参数进行评估。未配置时默认跟随`train_config.dense_optimizer.ema`是否启用；可显式配置为`true`或`false`覆盖默认行为

## 多卡评估与自定义指标

各卡批次数不同时，先读完数据的卡会用占位批次（dummy batch）继续参与前向计算，直到所有卡读完或达到 `num_steps`。占位批次不计入指标和损失。所有卡都没有数据时，评估会打印警告并返回空结果。

自定义模型的 `update_metric` 只接收真实批次。使用 `SumMetric` 等在 `compute()` 时汇总计数的指标无需修改。如果指标在每次更新时执行跨卡通信，或在汇总时要求各卡更新次数相同，请按调用方式处理占位批次。

- 通过排序模型内置的指标分发逻辑调用时，在指标类上设置 `requires_dummy_update = True`。框架会将各输入张量沿第 0 维切为空，保留原有类型和设备。指标的 `update()` 需要支持空输入。
- 在自定义 `update_metric` 中直接调用时，另行实现 `update_dummy_metric(self, predictions, batch)`。按真实批次的顺序参与相同次数的通信，使用空输入。若真实路径还调用了父类的 `update_metric`，请在对应位置调用父类的 `update_dummy_metric`。
