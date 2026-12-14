# DLC Tutorial (MaxCompute Table）

此文档提供在阿里云的PAI-DLC（分布式训练容器）中使用TorchEasyRec读取MaxCompute（MC）表进行模型训练的步骤和配置示例。

## 环境准备

### 创建数据集

进入[PAI控制台](https://pai.console.aliyun.com/)，点击 **AI资源管理-数据集** -> **创建数据集**。选择数据存储为**阿里云文件存储(NAS)**，挂载到`/mnt/data`下。任务运行时，会从挂载路径下读取训练数据和配置文件以及写入模型检查点等。

### 加载训练数据到MaxCompute

1. [安装并配置MaxCompute客户端](https://help.aliyun.com/zh/maxcompute/user-guide/maxcompute-client?spm=a2c4g.11186623.0.0.7e4e4be52z9TXQ#section-vd2-4me-7uu)

1. 获取并执行脚本来创建数据表并上传数据至MaxCompute

```bash
wget https://tzrec.oss-accelerate.aliyuncs.com/data/quick_start/upload_data.sh
bash upload_data.sh ${ODPS_PROJECT_NAME}
```

### 前置条件

- 在[MaxCompute控制台](https://maxcompute.console.aliyun.com/)的「租户管理」->「租户属性」页面打开**开放存储(Storage API)开关**。
- 「租户管理」->「新增成员」给相应用户授予「admin」权限；或参考[租户权限](https://help.aliyun.com/zh/maxcompute/user-guide/overview-1#cabfa502c288o)文档，精细授予用户Quota的使用权限

## 创建DLC任务

### 配置文件

配置文件以DIN为例 [multi_tower_din_taobao_dlc_mc.config](https://tzrec.oss-accelerate.aliyuncs.com/config/quick_start/multi_tower_din_taobao_dlc_mc.config)

### 配置任务

进入[PAI控制台](https://pai.console.aliyun.com)，并选择需要使用的工作空间，点击 **模型开发与训练-分布式训练(DLC)**，点击创建任务。

**节点镜像** 选择官方镜像`torcheasyrec:1.5.0-pytorch2.14.0-gpu-py311-cu130-ubuntu22.04`；如果所选机型支持[eRDMA](https://help.aliyun.com/zh/ecs/user-guide/erdma-overview)，请选择`torcheasyrec:1.5.0-pytorch2.14.0-gpu-py311-cu130-ubuntu22.04-erdma`

**数据集配置** 选择刚新建的NAS数据集

**资源配置** 选择框架为PyTorch，任务资源我们以选择`ecs.gn7i-c32g1.32xlarge`（单机4卡A10）为例（建议优先选择单机多卡机型，需要多机多卡训练时建议选择带RDMA的机型），**驱动设置选择580+**

**角色信息** 选择**PAI默认角色**

以下命令使用阿里云 VPC 内网 PyPI 源下载依赖。如果任务只能访问公网，请将 `-i` 和 `--trusted-host` 中的域名都改为 `mirrors.aliyun.com`。

### 训练命令

设置`ODPS_ENDPOINT`为对应的MaxCompute服务地址，执行训练命令：

```bash
cd /mnt/data
wget https://tzrec.oss-accelerate.aliyuncs.com/config/quick_start/multi_tower_din_taobao_dlc_mc.config
# 安装tzrec并启动训练
pip install "tzrec[cu130]==${TZREC_NIGHTLY_VERSION}" \
    -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
    --trusted-host mirrors.cloud.aliyuncs.com \
    -f https://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.train_eval \
--pipeline_config_path /mnt/data/multi_tower_din_taobao_dlc_mc.config \
--train_input_path odps://{project_name}/tables/taobao_data_train \
--eval_input_path odps://{project_name}/tables/taobao_data_test \
--model_dir /mnt/data/multi_tower_din_odps_dlc
```

- `--pipeline_config_path`: 训练用的配置文件路径。
- `--train_input_path`: 指定训练用的MaxCompute的表。
- `--eval_input_path`: 指定评估用的MaxCompute表。

MaxCompute表按如下格式设置：
odps://{project}/tables/{table_name}/{partition}，多表按逗号分隔
如果单表需要设置多个分区，可以用&简写，来分隔多个分区，odps://{project}/tables/{table_name}/{partition1}&{partition2}

nproc-per-node: 如果是cpu训练，则设置为固定值1

### 多个 DLC 复用 ODPS 读会话

多个训练任务需要读取相同的 MaxCompute 数据时，可以通过独立的 Keeper 任务创建并保活 Read Session，供多个 DLC 共享。

Keeper 和训练任务需使用支持该功能的 tzrec 版本，相同的 ODPS endpoint、quota、列配置和分区读取配置，并挂载同一个 NAS，训练任务需具有 Session Manifest 的读取权限。训练任务挂载 Manifest 时会校验这些配置。

#### 创建 Keeper 任务

在 DLC 中创建单 Worker、1 vCPU、0 GPU 的 CPU 任务，沿用训练任务的 ODPS 环境和角色配置，执行：

```bash
python -u -m tzrec.tools.keep_odps_sessions \
    --pipeline_config_path /mnt/data/pipeline.config \
    --output_dir /mnt/data/odps-sessions
```

- `--pipeline_config_path`: 训练用的配置文件路径。
- `--output_dir`: Session Manifest 的保存目录。
- `--train_input_path` / `--eval_input_path`: 覆盖 pipeline 配置中对应 mode 的输入路径。
- `--duration_hours`: Keeper 最长运行小时数，默认 720（30 天）。到时停止续期并正常退出，不删除 Manifest，也不主动使 Session 失效。

Keeper 自动创建并续期 Session，启动成功后输出 Manifest 文件路径：

```text
ODPS keeper ready: /mnt/data/odps-sessions/xxx.json
```

#### 启动训练任务

在各训练任务的所有节点上，在原有训练命令前设置：

```bash
export TZREC_ODPS_TRAIN_SESSION_MANIFEST=/mnt/data/odps-sessions/xxx.json
```

Keeper 的 `--train_input_path` 可以逗号列出每个分区的完整路径，例如 `odps://p/tables/t/date=20250101,odps://p/tables/t/date=20250102`，也可以用 `&` 合并多个分区，例如 `odps://p/tables/t/date=20250101&date=20250102`。每个训练任务都指向同一份 Manifest，训练任务的 `--train_input_path` 可以选择其中一天或多天。开启 `is_orderby_partition` 时，tzrec 按训练输入中分区的顺序，从 Manifest 记录的所有路径中查找对应的单分区 Session；遇到未收录的分区，或同一分区对应多个 Session，会直接报错。未开启 `is_orderby_partition` 或使用无分区的全表路径时，训练路径的表和分区集合必须与 Manifest 中的某条路径一致。

不同训练任务使用各自的 `--model_dir`。

如需共享评估数据，使用 `--mode eval` 启动独立的 Keeper，并设置 `TZREC_ODPS_EVAL_SESSION_MANIFEST`。

#### 恢复 Keeper

如果 Keeper 意外退出且 Session 尚未过期，可以使用原 Manifest 恢复，恢复时需要提供创建时的完整输入路径集合；创建时若通过 `--train_input_path` 覆盖了配置，恢复时也传入相同的路径：

```bash
python -u -m tzrec.tools.keep_odps_sessions \
    --pipeline_config_path /mnt/data/pipeline.config \
    --manifest /mnt/data/odps-sessions/xxx.json
```

#### 注意事项

- 多个训练任务共享 Session，但各自独立读取数据和保存 checkpoint。
- 同一组 Session 只需运行一个 Keeper。Session 过期后需重新创建，原数据读取进度无法直接恢复。
- 建议使用已完成写入的 ODPS 分区，避免底层数据发生变化。

### 评估命令

完成模型训练后，进行模型评估：

```bash
pip install "tzrec[cu130]==${TZREC_NIGHTLY_VERSION}" \
    -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
    --trusted-host mirrors.cloud.aliyuncs.com \
    -f https://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.eval \
--pipeline_config_path /mnt/data/multi_tower_din_odps_dlc/pipeline.config \
--eval_input_path odps://{project_name}/tables/taobao_data_test
```

- --pipeline_config_path: 评估用的配置文件
- --checkpoint_path: 指定要评估的checkpoint, 默认评估model_dir下面最新的checkpoint
- --eval_input_path: 指定评估用的MaxCompute表

### 导出模型

导出训练好的模型：

```bash
pip install "tzrec[cu130]==${TZREC_NIGHTLY_VERSION}" \
    -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
    --trusted-host mirrors.cloud.aliyuncs.com \
    -f https://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.export \
--pipeline_config_path /mnt/data/multi_tower_din_odps_dlc/pipeline.config \
--export_dir /mnt/data/multi_tower_din_odps_dlc/exported_model
```

- --pipeline_config_path: 导出用的配置文件
- --checkpoint_path: 指定要导出的checkpoint, 默认导出model_dir下面最新的checkpoint
- --export_dir: 导出到的模型目录

### 预测

使用导出的模型进行预测：

```bash
pip install "tzrec[cu130]==${TZREC_NIGHTLY_VERSION}" \
    -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
    --trusted-host mirrors.cloud.aliyuncs.com \
    -f https://tzrec.oss-accelerate.aliyuncs.com/release/nightly/repo.html
ODPS_ENDPOINT=http://service.{region}-vpc.maxcompute.aliyun-inc.com/api \
torchrun --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \
--nnodes=$WORLD_SIZE --nproc-per-node=$NPROC_PER_NODE --node_rank=$RANK \
-m tzrec.predict \
--scripted_model_path /mnt/data/multi_tower_din_odps_dlc/exported_model \
--predict_input_path odps://{project_name}/tables/taobao_data_test \
--predict_output_path odps://{project_name}/tables/taobao_data_test_output \
--reserved_columns user_id,adgroup_id,clk
```

- --scripted_model_path: 要预测的导出模型
- --predict_input_path: 指定预测用的MaxCompute表
- --predict_output_path: 预测结果的输出MaxCompute表
- --reserved_columns: 预测结果中要保留的输入列
- --output_columns: 预测结果中的模型输出列

## 注意事项

1. 确保在MaxCompute控制台中已为相关用户授予必要的权限以访问数据表。
1. 在训练命令中，`ODPS_ENDPOINT`环境变量需设置为对应的MaxCompute服务地址。
