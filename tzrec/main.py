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

import copy
import itertools
import json
import os
import socket
from collections import OrderedDict
from contextlib import nullcontext
from datetime import datetime, timezone
from queue import Queue
from threading import Event, Thread
from typing import Any, Dict, List, Optional, Tuple, Type, Union, cast

import pyarrow as pa
import torch
from torch import distributed as dist
from torch import nn, optim
from torch.amp import GradScaler
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchrec.optim.apply_optimizer_in_backward import (
    apply_optimizer_in_backward,  # NOQA
)
from torchrec.optim.clipping import GradientClipping, GradientClippingOptimizer
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper
from torchrec.optim.optimizers import SGD, in_backward_optimizer_filter

from tzrec.acc import utils as acc_utils
from tzrec.constant import (
    TARGET_REPEAT_INTERLEAVE_KEY,
    TENSORBOARD_SUMMARIES,
    TRAIN_EVAL_RESULT_FILENAME,
    Mode,
)
from tzrec.datasets.dataset import (
    BaseWriter,
    create_dataloader,
    create_writer,
)
from tzrec.datasets.kafka_dataset import is_finite_kafka_replay
from tzrec.datasets.utils import Batch, RecordBatchTensor
from tzrec.features.feature import (
    BaseFeature,
    create_features,
)
from tzrec.models.genrec_model import BaseGenRecModel, GenRecFrontEnd
from tzrec.models.match_model import (
    MatchModel,
    MatchTower,
    MatchTowerWoEG,
    TowerWoEGWrapper,
    TowerWrapper,
)
from tzrec.models.model import (
    BaseModel,
    PredictWrapper,
    ScriptWrapper,
    TrainWrapper,
)
from tzrec.models.tdm import TDM, TDMEmbedding
from tzrec.modules.embedding import EmbeddingGroup
from tzrec.ops import Kernel
from tzrec.optim import optimizer_builder
from tzrec.optim.ema import DenseEMA, EMAOptimizer
from tzrec.optim.lr_scheduler import BaseLR
from tzrec.optim.optimizer import TZRecOptimizer
from tzrec.prompt.compile import compile_prompt
from tzrec.prompt.types import CompiledPrompt
from tzrec.protos.data_pb2 import DataConfig, DatasetType
from tzrec.protos.eval_pb2 import EvalConfig
from tzrec.protos.export_pb2 import ExportConfig
from tzrec.protos.feature_pb2 import FeatureConfig
from tzrec.protos.model_pb2 import Kernel as KernelProto
from tzrec.protos.model_pb2 import ModelConfig
from tzrec.protos.pipeline_pb2 import EasyRecConfig
from tzrec.protos.train_pb2 import ProfilerConfig, TrainConfig
from tzrec.utils import (
    checkpoint_util,
    config_util,
    dynamicemb_util,
    predict_util,
)
from tzrec.utils.cpu_affinity import configure_affinity
from tzrec.utils.dist_util import (
    PredictPipelineSparseDist,
    TrainPipelineSparseDist,
    create_train_pipeline,
    get_dataset_process_group,
    init_process_group,
)
from tzrec.utils.export_util import (
    ensure_input_tile_for_distributed_embedding,
    export_model,
)
from tzrec.utils.filesystem_util import url_to_fs
from tzrec.utils.hf_export_util import export_hf_assets
from tzrec.utils.load_class import import_class
from tzrec.utils.logging_util import ProgressLogger, logger
from tzrec.utils.online_learning.delta_embedding_dump import (
    DeltaEmbeddingDumper,
    DumpDecision,
)
from tzrec.utils.online_learning.dense_export import OnlineDenseExportManager
from tzrec.utils.online_learning.handover import create_online_learning_handover
from tzrec.utils.runtime import ShardedModelRuntime
from tzrec.version import __version__ as tzrec_version


def _create_features(
    feature_configs: List[FeatureConfig], data_config: DataConfig
) -> List[BaseFeature]:
    neg_fields = None
    if data_config.HasField("sampler"):
        sampler_type = data_config.WhichOneof("sampler")
        if sampler_type != "tdm_sampler":
            neg_fields = list(
                getattr(data_config, data_config.WhichOneof("sampler")).attr_fields
            )

    features = create_features(
        feature_configs,
        fg_mode=data_config.fg_mode,
        neg_fields=neg_fields,
        fg_encoded_multival_sep=data_config.fg_encoded_multival_sep,
        force_base_data_group=data_config.force_base_data_group,
    )
    return features


def _compile_prompt(
    pipeline_config: EasyRecConfig, features: List[BaseFeature]
) -> Optional[CompiledPrompt]:
    """Compile prompt_config for entry points that build prompt-aware objects."""
    if not pipeline_config.HasField("prompt_config"):
        return None
    return compile_prompt(
        pipeline_config.prompt_config,
        features,
        list(pipeline_config.data_config.label_fields),
    )


def _needs_batch_sync(data_config: DataConfig) -> bool:
    """Check for uneven batch counts after preprocessing or cost-based batching."""
    return data_config.HasField("batch_cost_size") or (
        data_config.dataset_type != DatasetType.KafkaDataset
        and not data_config.sample_preprocessor.preserves_row_count
        and acc_utils.get_world_size() > 1
    )


def _get_sampler_type(data_config: DataConfig) -> Optional[str]:
    try:
        sampler_type = (
            data_config.WhichOneof("sampler")
            if data_config.HasField("sampler")
            else None
        )
    except Exception:
        sampler_type = None
    return sampler_type


def _get_model_class(model_config: ModelConfig) -> Type[BaseModel]:
    """Resolve the configured model class.

    Args:
        model_config (ModelConfig): easyrec model config.

    Returns:
        Type[BaseModel]: configured model class.
    """
    if model_config.WhichOneof("model") == "custom_model":
        class_path = model_config.custom_model.class_path
        model_cls = import_class(class_path)
        if not isinstance(model_cls, type) or not issubclass(model_cls, BaseModel):
            raise ValueError(f"Custom model class {class_path} must inherit BaseModel.")
        return model_cls

    model_cls_name = config_util.which_msg(model_config, "model")
    # pyre-ignore [16]
    return BaseModel.create_class(model_cls_name)


def _create_model(
    model_config: ModelConfig,
    features: List[BaseFeature],
    labels: List[str],
    sample_weights: Optional[List[str]] = None,
    sampler_type: Optional[str] = None,
    compiled_prompt: Optional[CompiledPrompt] = None,
    is_inference: bool = False,
) -> BaseModel:
    """Build model.

    Args:
        model_config (ModelConfig): easyrec model config.
        features (list): list of features.
        labels (list): list of label names.
        sample_weights (list): list of sample weight names.
        sampler_type (str): negative sampler type
        compiled_prompt (CompiledPrompt, optional): forwarded to prompt-native models.
        is_inference: build for export or checkpoint prediction.

    Return:
        model: a EasyRec Model.
    """
    model_cls = _get_model_class(model_config)

    model: BaseModel = model_cls(
        model_config,
        features,
        labels,
        sample_weights=sample_weights,
        sampler_type=sampler_type,
        compiled_prompt=compiled_prompt,
        is_inference=is_inference,
    )

    kernel = Kernel[KernelProto.Name(model_config.kernel)]
    model.set_kernel(kernel)
    if is_inference:
        # Validate and propagate to child modules before wrapping the model.
        model.set_is_inference(True)
    return model


def _evaluate(
    model: nn.Module,
    eval_dataloader: DataLoader,
    eval_config: EvalConfig,
    eval_result_filename: Optional[str] = None,
    global_step: Optional[int] = None,
    eval_summary_writer: Optional[SummaryWriter] = None,
    global_epoch: Optional[int] = None,
    rocksdb: Optional[Any] = None,
) -> Dict[str, torch.Tensor]:
    """Evaluate the model."""
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    model.eval()
    pipeline = create_train_pipeline(model, rocksdb=rocksdb)

    use_step = eval_config.num_steps and eval_config.num_steps > 0
    iterator = eval_dataloader.get_iterator()  # pyre-ignore[16]
    step_iter = range(eval_config.num_steps) if use_step else itertools.count(0)

    desc_suffix = ""
    if global_epoch is not None:
        desc_suffix += f" Epoch-{global_epoch}"
    if global_step is not None:
        desc_suffix += f" model-{global_step}"
    _model = model.module.model

    plogger = None
    if is_local_rank_zero:
        plogger = ProgressLogger(desc=f"Evaluating{desc_suffix}")

    try:
        with torch.no_grad():
            i_step = 0
            for i_step in step_iter:
                try:
                    losses, predictions, batch = pipeline.progress(iterator)
                    if batch.dummy:
                        _model.update_dummy_metric(predictions, batch)
                    else:
                        _model.update_metric(predictions, batch, losses)
                    if (
                        plogger is not None
                        and i_step % eval_config.log_step_count_steps == 0
                    ):
                        plogger.log(i_step)
                except StopIteration:
                    if i_step == 0:
                        logger.warning("No evaluation batches on any rank.")
                        return {}
                    break
            if plogger is not None:
                plogger.log(i_step)

    finally:
        if isinstance(pipeline, TrainPipelineSparseDist):
            pipeline.detach()

    metric_result = _model.compute_metric()

    if is_rank_zero:
        metric_str = " ".join([f"{k}:{v:0.6f}" for k, v in metric_result.items()])
        logger.info(f"Eval Result{desc_suffix}: {metric_str}")
        metric_result = {k: v.item() for k, v in metric_result.items()}
        if eval_result_filename:
            with open(eval_result_filename, "a") as f:
                metric_json = OrderedDict(
                    [("global_step", global_step)] + sorted(metric_result.items())
                )
                f.write(json.dumps(metric_json) + "\n")
        if eval_summary_writer:
            for k, v in metric_result.items():
                eval_summary_writer.add_scalar(f"metric/{k}", v, global_step or 0)
    return metric_result


def _log_train(
    step: int,
    losses: Dict[str, torch.Tensor],
    params: Dict[str, torch.Tensor],
    param_groups: List[Dict[str, Any]],
    tb_summaries: List[str],
    plogger: Optional[ProgressLogger] = None,
    summary_writer: Optional[SummaryWriter] = None,
    train_metrics: Optional[Dict[str, torch.Tensor]] = None,
    data_timestamp: float = -1.0,
) -> None:
    """Logging current training step."""
    if plogger is not None:
        loss_strs = []
        lr_strs = []
        for k, v in losses.items():
            loss_strs.append(f"{k}:{v:.5f}")
        for i, g in enumerate(param_groups):
            lr_strs.append(f"lr_g{i}:{g['lr']:.5f}")
        total_loss = sum(losses.values())
        suffix = (
            f"{' '.join(lr_strs)} {' '.join(loss_strs)} total_loss: {total_loss:.5f}"
        )
        metric_strs = []
        if train_metrics:
            for k, v in train_metrics.items():
                metric_strs.append(f"{k}:{v:.5f}")
            suffix += f" {' '.join(metric_strs)}"
        if data_timestamp >= 0:
            data_time = datetime.fromtimestamp(data_timestamp, timezone.utc)
            suffix += f" data_timestamp:{data_time.isoformat(timespec='milliseconds')}"
        plogger.log(step, suffix)
    if summary_writer is not None:
        total_loss = sum(losses.values())
        if "loss" in tb_summaries:
            for k, v in losses.items():
                summary_writer.add_scalar(f"loss/{k}", v, step)
            summary_writer.add_scalar("loss/total", total_loss, step)
        if "learning_rate" in tb_summaries:
            for i, g in enumerate(param_groups):
                summary_writer.add_scalar(f"lr/g{i}", g["lr"], step)

        if "global_gradient_norm" in tb_summaries:
            grads = [
                p.grad
                for p in params.values()
                if p.grad is not None and not isinstance(p, ShardedTensor)
            ]
            if grads:
                global_grad_norm = torch.nn.utils.get_total_norm(grads)
                summary_writer.add_scalar(
                    "global_gradient_norm", global_grad_norm, step
                )

        if (
            "gradient_norm" in tb_summaries
            or "gradient" in tb_summaries
            or "parameter" in tb_summaries
        ):
            for name, param in params.items():
                if isinstance(param, ShardedTensor):
                    if "parameter" in tb_summaries:
                        # for sharded tensor, we only log the current local shard
                        local_shard = param.local_shards()[0]
                        # metadata.placement looks like 'rank:0/cuda:0'
                        rank = str(local_shard.metadata.placement).split("/")[0]
                        summary_writer.add_histogram(
                            tag=f"{name}/{rank}",
                            values=local_shard.tensor,
                            global_step=step,
                        )
                else:
                    if "parameter" in tb_summaries:
                        summary_writer.add_histogram(
                            tag=name, values=param, global_step=step
                        )
                    if "gradient" in tb_summaries and param.grad is not None:
                        summary_writer.add_histogram(
                            tag=f"{name}/gradient", values=param.grad, global_step=step
                        )
                    if "gradient_norm" in tb_summaries and param.grad is not None:
                        grad_norm = torch.norm(param.grad)
                        summary_writer.add_scalar(
                            tag=f"{name}/gradient_norm",
                            scalar_value=grad_norm,
                            global_step=step,
                        )
        if train_metrics:
            for k, v in train_metrics.items():
                summary_writer.add_scalar(f"metric/{k}", v, step)


def _log_kafka_offsets(
    step: int,
    baseline_offsets: Dict[str, int],
    dataloader_state: Dict[str, Any],
) -> None:
    """Log cumulative Kafka offset progress for trained partitions."""
    deltas = {
        key: dataloader_state[key] - baseline_offsets[key]
        for key in sorted(baseline_offsets)
        if key in dataloader_state
    }
    if not deltas:
        return
    logger.info(
        f"KafkaTrain[rank-{os.environ.get('RANK', 0)}] step={step} "
        f"cumulative_offset_deltas={deltas}"
    )


def _create_train_profiler(
    profiler_config: ProfilerConfig, trace_dir: str
) -> Optional[torch.profiler.profile]:
    """Create the training profiler of the current rank.

    Args:
        profiler_config (ProfilerConfig): profiler schedule and collection options.
        trace_dir (str): directory to write trace files into.

    Returns:
        profiler (torch.profiler.profile): the profiler, or None if the current
            rank is not in profiler_config.ranks.
    """
    rank = int(os.environ.get("RANK", 0))
    if profiler_config.ranks and rank not in profiler_config.ranks:
        return None
    return torch.profiler.profile(
        schedule=torch.profiler.schedule(
            skip_first=profiler_config.skip_first_steps,
            wait=profiler_config.wait_steps,
            warmup=profiler_config.warmup_steps,
            active=profiler_config.active_steps,
            repeat=profiler_config.repeat,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            trace_dir, worker_name=f"rank{rank}_{socket.gethostname()}_{os.getpid()}"
        ),
        record_shapes=profiler_config.record_shapes,
        profile_memory=profiler_config.profile_memory,
        with_stack=profiler_config.with_stack,
    )


def _train_and_evaluate(
    model: nn.Module,
    optimizer: optim.Optimizer,
    train_dataloader: DataLoader,
    eval_dataloader: Optional[DataLoader],
    lr_scheduler: List[BaseLR],
    model_dir: str,
    train_config: TrainConfig,
    eval_config: EvalConfig,
    runtime: ShardedModelRuntime,
    start_step: int = 0,
    eval_result_filename: str = TRAIN_EVAL_RESULT_FILENAME,
    check_all_workers_data_status: bool = False,
    dataloader_state: Optional[Dict[str, Any]] = None,
    delta_embedding_dumper: Optional[DeltaEmbeddingDumper] = None,
    pipeline_config_path: Optional[str] = None,
    dense_ema: Optional[DenseEMA] = None,
    export_config: Optional[ExportConfig] = None,
) -> None:
    """Train and evaluate the model."""
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    model.train()
    _model = model.module.model
    # The runtime owns the manager; the loop only borrows it.
    ckpt_manager = runtime.checkpoints

    # Initialize dataloader checkpoint state
    if dataloader_state is None:
        dataloader_state = {}
    # This rank's first trained max offset per Kafka partition.
    kafka_baseline_offsets: Dict[str, int] = {}
    # pyre-ignore [16]
    dataset_config = train_dataloader.dataset._data_config
    train_reader = train_dataloader.dataset._reader
    kafka_log_enabled = (
        dataset_config.dataset_type == DatasetType.KafkaDataset
        and dataset_config.kafka_log_every_n_messages > 0
    )

    use_epoch = train_config.num_epochs and train_config.num_epochs > 0
    use_step = train_config.num_steps and train_config.num_steps > 0
    epochs_completed = dataloader_state.get(checkpoint_util.EPOCHS_COMPLETED, 0)
    epoch_iter = (
        range(epochs_completed, train_config.num_epochs)
        if use_epoch
        else itertools.count(0, 0)
    )
    segments = (
        train_reader.segments
        if train_config.HasField("save_checkpoints_by_partition")
        else None
    )
    if segments is None:
        train_pass_iter = ((epoch, None, True) for epoch in epoch_iter)
    else:
        train_pass_iter = (
            (epoch, partition, idx == len(segments) - 1)
            for epoch in epoch_iter
            for idx, partition in enumerate(segments)
        )
    # one-shot: the data-pass chain below continues from i_step+1, not from 0;
    # a bare range would reset the counter and collide model.ckpt-{step}.
    step_iter = (
        iter(range(start_step, train_config.num_steps))
        if use_step
        else itertools.count(start_step)
    )

    save_checkpoints_steps, save_checkpoints_epochs = 0, 0
    if train_config.save_checkpoints_epochs > 0:
        save_checkpoints_epochs = train_config.save_checkpoints_epochs
    elif segments is None:
        save_checkpoints_steps = train_config.save_checkpoints_steps

    # The CheckpointManager owns the save cadence + dedupe + watermark; the loop
    # only gathers per-worker event-times and runs eval after a save.
    ckpt_manager.set_save_policy(
        save_checkpoints_steps,
        save_checkpoints_epochs,
        train_config.save_checkpoints_timestamp_interval,
        list(train_config.save_checkpoints_timestamps),
        train_config.save_checkpoints_timestamp_quorum,
    )

    plogger = None
    summary_writer = None
    eval_summary_writer = None
    tb_summaries = list()
    tb_summaries_set = set(["loss", "learning_rate"])
    if is_local_rank_zero:
        plogger = ProgressLogger(desc="Training Epoch 0", start_n=start_step - 1)
    if is_rank_zero and train_config.use_tensorboard:
        summary_writer = SummaryWriter(model_dir)
        eval_summary_writer = SummaryWriter(os.path.join(model_dir, "eval_val"))
        if not train_config.tensorboard_summaries:
            tb_summaries = list(tb_summaries_set)
        else:
            for summary in train_config.tensorboard_summaries:
                if summary in TENSORBOARD_SUMMARIES:
                    tb_summaries_set.add(summary)
                else:
                    raise ValueError(
                        "tensorboard_summaries should be one of [%s], you provided %s."
                        % (", ".join(TENSORBOARD_SUMMARIES), summary)
                    )
            tb_summaries = list(tb_summaries_set)

    eval_result_filename = os.path.join(model_dir, eval_result_filename)

    prof = None
    if train_config.is_profiling:
        if is_rank_zero:
            logger.info(str(model))
        prof = _create_train_profiler(
            train_config.profiler_config, os.path.join(model_dir, "train_eval_trace")
        )
        if prof is not None:
            prof.start()

    i_step = 0
    i_epoch = 0
    losses = {}
    eval_dense_ema = (
        dense_ema if config_util.use_dense_ema(eval_config, train_config) else None
    )
    export_dense_ema = (
        dense_ema if config_util.use_dense_ema(export_config, train_config) else None
    )

    def run_eval(step: int, epoch: int, *, mid_epoch: bool = False) -> None:
        """Run eval after a checkpoint save, if an eval dataloader is configured."""
        if eval_dataloader is not None:
            tracking_context = (
                delta_embedding_dumper.pause_tracking()
                if delta_embedding_dumper is not None
                else nullcontext()
            )
            ema_context = (
                eval_dense_ema.average_parameters()
                if eval_dense_ema is not None
                else nullcontext()
            )
            resume = mid_epoch and isinstance(pipeline, TrainPipelineSparseDist)
            if resume:
                pipeline.detach()
            try:
                with tracking_context, ema_context:
                    _evaluate(
                        model,
                        eval_dataloader,
                        eval_config,
                        eval_result_filename=eval_result_filename,
                        global_step=step,
                        eval_summary_writer=eval_summary_writer,
                        global_epoch=epoch,
                        rocksdb=runtime.rocksdb,
                    )
            finally:
                model.train()
                if resume:
                    pipeline.attach()

    # In-process online dense export: rank zero builds the serving graph once
    # here and hot-swaps gathered weights per delta-dump trigger; independent
    # of saves.
    publish_interval_minutes = None
    if train_config.HasField(
        "delta_embedding_dump_config"
    ) and train_config.delta_embedding_dump_config.HasField(
        "paired_dump_interval_minutes"
    ):
        publish_interval_minutes = (
            train_config.delta_embedding_dump_config.paired_dump_interval_minutes
        )
    online_dense_exporter = OnlineDenseExportManager(
        model_dir,
        pipeline_config_path or os.path.join(model_dir, "pipeline.config"),
        model,
        publish_interval_minutes=publish_interval_minutes,
    )
    if online_dense_exporter.enabled and (
        delta_embedding_dumper is None
        or not train_config.delta_embedding_dump_config.HasField("feature_store_config")
    ):
        raise RuntimeError(
            "ONLINE_DENSE_EXPORT=1 requires train_config.delta_embedding_dump_config "
            "with feature_store_config: the paired delta-dump decision is the only "
            "dense export trigger and the FeatureStore upload watermark is the only "
            "publish gate."
        )
    # A stream lineage retires itself once the next day's lineage has consumed
    # data about as fresh; deployment of the successor follows its exit.
    handover = create_online_learning_handover(model_dir, train_config)
    handed_over = False

    # this rank's last consumed event-time, reused by the epoch / final saves
    data_timestamp = -1.0
    prepared_pass = None
    partition = None
    pass_start = start_step
    try:
        for i_epoch, partition, is_epoch_end in train_pass_iter:
            if prepared_pass is None:
                pipeline = create_train_pipeline(
                    model,
                    optimizer,
                    check_all_workers_data_status=(
                        check_all_workers_data_status
                        or is_finite_kafka_replay(train_reader)
                    ),
                    rocksdb=runtime.rocksdb,
                )
                it = train_dataloader.get_iterator()
            else:
                pipeline, it = prepared_pass
                prepared_pass = None
            # TorchRec needs a new iterator identity to reset the drained pipeline.
            train_iterator = it if partition is None else (batch for batch in it)
            if plogger is not None:
                plogger.set_description(f"Training Epoch {i_epoch}")

            for i_step in step_iter:
                try:
                    losses, predictions, batch = pipeline.progress(train_iterator)
                    # Update dataloader checkpoint state
                    checkpoint_util.update_dataloder_state(
                        dataloader_state, batch.checkpoint_info
                    )
                    if kafka_log_enabled:
                        for key in batch.checkpoint_info or {}:
                            kafka_baseline_offsets.setdefault(
                                key, dataloader_state[key]
                            )
                    runtime.maintain(global_step=i_step)
                    _model.update_train_metric(predictions, batch)
                    if i_step % train_config.log_step_count_steps == 0:
                        train_metrics = _model.compute_train_metric()
                        _log_train(
                            i_step,
                            losses,
                            params=optimizer.params,  # pyre-ignore
                            param_groups=optimizer.param_groups,
                            tb_summaries=tb_summaries,
                            plogger=plogger,
                            summary_writer=summary_writer,
                            train_metrics=train_metrics,
                            data_timestamp=batch.data_timestamp,
                        )
                        if kafka_log_enabled:
                            _log_kafka_offsets(
                                i_step, kafka_baseline_offsets, dataloader_state
                            )

                    for lr in lr_scheduler:
                        if not lr.by_epoch:
                            lr.step()

                    dump_decision = DumpDecision.NONE
                    if delta_embedding_dumper is not None:
                        is_final_step = (
                            i_step == train_config.num_steps - 1
                            if use_step
                            else i_epoch == train_config.num_epochs - 1
                            and is_epoch_end
                            and pipeline.input_drained
                        )
                        dump_decision = delta_embedding_dumper.maybe_dump(
                            i_step, allow_dump=not is_final_step
                        )
                except StopIteration:
                    # Input exhaustion is reported after the pipeline drains.
                    # Run maintenance before the pass-end saves.
                    runtime.maintain(global_step=i_step)
                    # pass completed: later saves should record positions
                    # within the next pass, on top of the completed-pass count.
                    if is_epoch_end:
                        epochs_completed += 1
                    dataloader_state.clear()
                    dataloader_state[checkpoint_util.EPOCHS_COMPLETED] = (
                        epochs_completed
                    )
                    # Avoid nesting one iterator per segment on long ODPS inputs.
                    step_iter = (
                        itertools.chain([i_step], step_iter)
                        if partition is None
                        else itertools.count(i_step)
                    )
                    i_step -= 1
                    break

                # Single entry point for step / epoch / event-time saves + dedupe;
                # maybe_save reconciles this rank's event-time across ranks in lockstep.
                data_timestamp = batch.data_timestamp
                if partition is None and ckpt_manager.maybe_save(
                    i_step,
                    model,
                    optimizer,
                    dataloader_state,
                    dense_ema,
                    data_timestamp=data_timestamp,
                    lr_schedulers=lr_scheduler,
                ):
                    run_eval(i_step, i_epoch, mid_epoch=True)
                # Lockstep: the rank-uniform paired dump decision is the only
                # export trigger, and the publish poll is an every-step
                # collective.
                online_dense_exporter.maybe_export(
                    i_step,
                    data_timestamp,
                    model,
                    force=dump_decision == DumpDecision.PAIRED,
                    dense_ema=export_dense_ema,
                )
                online_dense_exporter.poll_publish(
                    delta_embedding_dumper.completed_upload_state()
                    if delta_embedding_dumper is not None
                    else None
                )
                if (
                    handover is not None
                    and i_step % train_config.log_step_count_steps == 0
                    and handover.update_and_check(i_step, data_timestamp)
                ):
                    logger.info(
                        f"successor lineage {handover.successor_model_dir} caught "
                        f"up at step {i_step}, handing over."
                    )
                    handed_over = True
                    break
                if prof is not None:
                    prof.step()

            if partition is not None and not handed_over:
                if i_step < pass_start:
                    raise ValueError(
                        f"No training batches for segment ending at {partition}"
                    )
                pg = get_dataset_process_group()
                if pg is not None:
                    ends: List[Any] = [None] * dist.get_world_size(pg)
                    dist.all_gather_object(ends, (partition, i_step), group=pg)
                    if len(set(ends)) != 1:
                        raise RuntimeError(f"Inconsistent partition boundaries: {ends}")
                if is_rank_zero:
                    logger.info(
                        f"Completed {partition} at step {i_step} "
                        f"({i_step - pass_start + 1} steps)"
                    )
                pass_start = i_step + 1
                if not is_epoch_end:
                    # Overlap next-segment CPU prefetch with saving the drained one.
                    prepared_pass = (pipeline, train_dataloader.get_iterator())
                    if ckpt_manager.maybe_save(
                        i_step,
                        model,
                        optimizer,
                        dataloader_state,
                        dense_ema,
                        completed_partition=partition,
                        data_timestamp=data_timestamp,
                        lr_schedulers=lr_scheduler,
                    ):
                        run_eval(i_step, i_epoch, mid_epoch=True)
                    continue

            if isinstance(pipeline, TrainPipelineSparseDist):
                pipeline.detach()
            if handed_over:
                break

            if not (use_step and i_step >= train_config.num_steps - 1):
                for lr in lr_scheduler:
                    if lr.by_epoch:
                        lr.step()

            if partition is None and ckpt_manager.maybe_save(
                i_step,
                model,
                optimizer,
                dataloader_state,
                dense_ema,
                epoch=i_epoch,
                data_timestamp=data_timestamp,
                lr_schedulers=lr_scheduler,
            ):
                run_eval(i_step, i_epoch)

            if use_step and i_step >= train_config.num_steps - 1:
                break

        # One-shot end-of-loop hook (default no-op; e.g. SidRqkmeans fits its FAISS
        # codebook here). SID models run with periodic checkpointing disabled
        # (save_checkpoints_steps/epochs = 0), so the tail final=True save below is
        # the only checkpoint and persists whatever on_train_end produced.
        _model.on_train_end()
        _log_train(
            i_step,
            losses,
            params=optimizer.params,
            param_groups=optimizer.param_groups,
            tb_summaries=tb_summaries,
            plogger=plogger,
            summary_writer=summary_writer,
            data_timestamp=data_timestamp,
        )
        if kafka_log_enabled and i_step % train_config.log_step_count_steps != 0:
            _log_kafka_offsets(i_step, kafka_baseline_offsets, dataloader_state)
        if summary_writer is not None:
            summary_writer.close()
        if prof is not None:
            prof.stop()
        # a retired lineage is never resumed, so skip its final checkpoint
        if not handed_over and ckpt_manager.maybe_save(
            i_step,
            model,
            optimizer,
            dataloader_state,
            dense_ema,
            data_timestamp=data_timestamp,
            final=True,
            completed_partition=partition,
            lr_schedulers=lr_scheduler,
        ):
            run_eval(i_step, i_epoch)
        # Dump after checkpoint writeback to include tombstones for keys it evicted.
        final_dump_step = (
            delta_embedding_dumper.final_dump(i_step)
            if delta_embedding_dumper is not None
            else None
        )
        if final_dump_step is not None:
            # Publish only paired versions: the final dense export uses the
            # step the trailing delta was actually dumped at; the exporter's
            # per-step dedupe skips a paired boundary that already exported.
            online_dense_exporter.maybe_export(
                final_dump_step,
                data_timestamp,
                model,
                final=True,
                dense_ema=export_dense_ema,
            )
        if delta_embedding_dumper is not None:
            # Drain uploads first so the final watermark covers the final dump.
            delta_embedding_dumper.close()
        # finalize_publish is a collective; it must not run on exception paths.
        online_dense_exporter.finalize_publish(
            delta_embedding_dumper.completed_upload_state()
            if delta_embedding_dumper is not None
            else None
        )
    finally:
        online_dense_exporter.close()


def train_and_evaluate(
    pipeline_config_path: str,
    train_input_path: Optional[str] = None,
    eval_input_path: Optional[str] = None,
    model_dir: Optional[str] = None,
    continue_train: bool = False,
    fine_tune_checkpoint: Optional[str] = None,
    edit_config_json: Optional[str] = None,
    ignore_restore_optimizer: bool = False,
    ignore_restore_lr_scheduler: bool = False,
    checkpoint_partition: Optional[str] = None,
) -> None:
    """Train and evaluate a EasyRec model.

    Args:
        pipeline_config_path (str): path to EasyRecConfig object.
        train_input_path (str, optional): train data path.
        eval_input_path (str, optional): eval data path.
        model_dir (str, optionl): model directory.
        continue_train (bool): whether to restart train from
            an existing checkpoint.
        fine_tune_checkpoint (str, optional): path to an existing
            finetune checkpoint.
        edit_config_json (str, optional): edit pipeline config json str.
        ignore_restore_optimizer (bool): whether to skip restoring optimizer
            state from checkpoint.
        ignore_restore_lr_scheduler (bool): whether to skip restoring LR
            scheduler state; by default the schedule resumes where the
            checkpoint left it.
        checkpoint_partition: exact end partition for fine-tuning.
    """
    pipeline_config = config_util.load_pipeline_config(pipeline_config_path)
    train_config = pipeline_config.train_config
    if fine_tune_checkpoint:
        train_config.fine_tune_checkpoint = fine_tune_checkpoint
    if train_input_path:
        pipeline_config.train_input_path = train_input_path
    if eval_input_path:
        pipeline_config.eval_input_path = eval_input_path
    if model_dir:
        pipeline_config.model_dir = model_dir
    if edit_config_json:
        edit_config_json = json.loads(edit_config_json)
        config_util.edit_config(pipeline_config, edit_config_json)

    partition_config = None
    if train_config.HasField("save_checkpoints_by_partition"):
        partition_config = train_config.save_checkpoints_by_partition
        if train_config.num_epochs != 1 or train_config.num_steps:
            raise ValueError("save_checkpoints_by_partition requires num_epochs=1")
        if (
            (
                train_config.HasField("save_checkpoints_steps")
                and train_config.save_checkpoints_steps
            )
            or train_config.save_checkpoints_epochs
            or train_config.save_checkpoints_timestamp_interval
            or train_config.save_checkpoints_timestamps
        ):
            raise ValueError(
                "save_checkpoints_by_partition conflicts with step, epoch "
                "and timestamp checkpoint triggers"
            )
    if checkpoint_partition is not None and (
        not train_config.fine_tune_checkpoint or continue_train
    ):
        raise ValueError(
            "--checkpoint_partition requires fine_tune_checkpoint "
            "without --continue_train"
        )

    device, backend = init_process_group()
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    acc_utils.allow_tf32(train_config)
    enable_delta_embedding_dump = train_config.HasField("delta_embedding_dump_config")
    # Arm evicted-key retention before feature/model building so the dump's
    # pop_evicted_keys drain has a buffer to consume on every dynamicemb table.
    dynamicemb_util.set_auto_retain_evicted_keys(
        enable_delta_embedding_dump
        and train_config.delta_embedding_dump_config.dump_evicted_tombstones
    )

    data_config = pipeline_config.data_config
    # The runtime owns the checkpoint manager for the whole job: discovery,
    # planning, restore, training and the final save all borrow it, and its
    # close() drains the queued prune work on every exit path.
    with ShardedModelRuntime.open(pipeline_config, mode="train") as runtime:
        ckpt_path = None
        start_step = 0
        if train_config.fine_tune_checkpoint:
            # fine_tune_checkpoint is an external dir, outside the manager's model_dir.
            if checkpoint_partition is not None:
                ckpt_path, _ = checkpoint_util.partition_checkpoint(
                    train_config.fine_tune_checkpoint, checkpoint_partition
                )
            else:
                ckpt_path, _ = checkpoint_util.latest_checkpoint(
                    train_config.fine_tune_checkpoint
                )
            if ckpt_path is None or not os.path.exists(ckpt_path):
                raise RuntimeError(
                    "fine_tune_checkpoint"
                    f"[{train_config.fine_tune_checkpoint}] not exists."
                )
        restore_from_model_dir = False
        partition_resume = partition_config is not None and continue_train
        if partition_resume or os.path.exists(pipeline_config.model_dir):
            # All ranks participate in partition lookup, including on a fresh run.
            if partition_resume:
                latest_ckpt_path, last_step = checkpoint_util.partition_checkpoint(
                    pipeline_config.model_dir
                )
            else:
                latest_ckpt_path, last_step = runtime.checkpoints.latest_checkpoint()
            if latest_ckpt_path:
                if continue_train:
                    ckpt_path = latest_ckpt_path
                    restore_from_model_dir = True
                    start_step = last_step + 1
                else:
                    raise RuntimeError(
                        f"model_dir[{pipeline_config.model_dir}] already exists "
                        "and not empty(if you want to continue train on current "
                        "model_dir please delete dir model_dir or specify "
                        "--continue_train)"
                    )

        # Restore dataloader state before create_dataloader starts its workers
        dataloader_state: Optional[Dict[str, Any]] = None
        if (
            ckpt_path
            and continue_train
            and (restore_from_model_dir or partition_config is None)
        ):
            dataloader_state = runtime.checkpoints.restore_dataloader_state(
                ckpt_path, partitioned=partition_resume
            )
            if dataloader_state and not restore_from_model_dir:
                # fine-tune checkpoints do not carry this job's epoch budget
                dataloader_state.pop(checkpoint_util.EPOCHS_COMPLETED, None)

        assert bool(train_config.num_steps) != bool(train_config.num_epochs), (
            "Set exactly one of train_config.num_epochs and train_config.num_steps."
        )
        epochs_completed = (dataloader_state or {}).get(
            checkpoint_util.EPOCHS_COMPLETED, 0
        )
        if train_config.num_epochs and epochs_completed >= train_config.num_epochs:
            if is_local_rank_zero:
                logger.warning(
                    f"{epochs_completed} epochs already completed in the restored "
                    "checkpoint, no epochs left to train."
                )
            return
        if train_config.num_steps and start_step >= train_config.num_steps:
            if is_local_rank_zero:
                logger.warning(
                    f"restored checkpoint at step {start_step - 1} already reaches "
                    f"num_steps={train_config.num_steps}, no steps left to train."
                )
            return

        features = _create_features(list(pipeline_config.feature_configs), data_config)
        compiled_prompt = _compile_prompt(pipeline_config, features)

        # Build dataloader
        worker_init_fn = (
            configure_affinity(train_config) if data_config.num_workers > 0 else None
        )
        train_dataloader = create_dataloader(
            data_config,
            features,
            pipeline_config.train_input_path,
            mode=Mode.TRAIN,
            compiled_prompt=compiled_prompt,
            checkpoint_state=dataloader_state,
            worker_init_fn=worker_init_fn,
            partition_config=partition_config,
        )
        eval_dataloader = None
        if pipeline_config.eval_input_path:
            # pyre-ignore [16]
            gl_cluster = train_dataloader.dataset.get_sampler_cluster()
            eval_dataloader = create_dataloader(
                data_config,
                features,
                pipeline_config.eval_input_path,
                mode=Mode.EVAL,
                compiled_prompt=compiled_prompt,
                gl_cluster=gl_cluster,
                worker_init_fn=worker_init_fn,
            )

        sampler_type = _get_sampler_type(data_config)

        # Build model
        model = _create_model(
            pipeline_config.model_config,
            features,
            list(data_config.label_fields),
            sample_weights=list(data_config.sample_weight_fields),
            sampler_type=sampler_type,
            compiled_prompt=compiled_prompt,
        )
        # Cold start only; a resumed or fine-tuned run gets its weights from DCP.
        if ckpt_path is None:
            model.init_from_pretrained()
        model = TrainWrapper(
            model, device=device, mixed_precision=train_config.mixed_precision
        )

        sparse_optim_cls, sparse_optim_kwargs = (
            optimizer_builder.create_sparse_optimizer(train_config.sparse_optimizer)
        )
        trainable_params, frozen_params = model.model.sparse_parameters()
        apply_optimizer_in_backward(
            sparse_optim_cls, trainable_params, sparse_optim_kwargs
        )
        if len(frozen_params) > 0:
            # SGD and lr=0 for using fused kernel and freezing params
            apply_optimizer_in_backward(SGD, frozen_params, {"lr": 0.0})

        model = runtime.shard(
            model,
            device=device,
            # pyre-ignore [16]
            batch_size=train_dataloader.dataset.sampled_batch_size,
            checkpoint_path=ckpt_path,
        )
        dense_optim_cls, dense_optim_kwargs = optimizer_builder.create_dense_optimizer(
            train_config.dense_optimizer
        )
        part_optim_cls, part_optim_kwargs, part_optim_regex_patterns = (
            optimizer_builder.create_part_optimizer(train_config.dense_optimizer)
        )
        dense_params = dict(in_backward_optimizer_filter(model.named_parameters()))
        remaining_params, part_optim_params = (
            optimizer_builder.group_param_by_regex_pattern(
                dense_params,
                part_optim_regex_patterns,
            )
        )
        dense_ema = None
        if train_config.dense_optimizer.HasField("ema"):
            dense_ema = DenseEMA(
                dense_params,
                train_config.dense_optimizer.ema.decay,
            )
        dense_optimizer = KeyedOptimizerWrapper(
            remaining_params,
            lambda params: dense_optim_cls(params, **dense_optim_kwargs),
        )
        # it is necessary to know the index that can match the parameter part_optimizer
        # for lr scheduler use
        part_optimizers, part_optim_indices = optimizer_builder.build_part_optimizers(
            part_optim_cls, part_optim_kwargs, part_optim_params
        )
        grad_scaler = None
        if train_config.HasField("grad_scaler"):
            grad_scaler = GradScaler(
                device=device.type,
                **config_util.config_to_kwargs(train_config.grad_scaler),
            )
        combined_optimizer = CombinedOptimizer(
            [model.fused_optimizer, dense_optimizer, *part_optimizers]
        )
        # Apply gradient clipping for dense parameters if configured
        if train_config.HasField("grad_clipping"):
            gc_config = train_config.grad_clipping
            valid_clipping_types = set(GradientClipping.__members__.keys())
            clipping_type_str = gc_config.clipping_type.upper()
            if clipping_type_str not in valid_clipping_types:
                raise ValueError(
                    f"Invalid clipping_type '{gc_config.clipping_type}'. Valid "
                    f"values are: {', '.join(t.lower() for t in valid_clipping_types)}"
                )
            clipping_type = GradientClipping[clipping_type_str]
            if clipping_type != GradientClipping.NONE:
                combined_optimizer = GradientClippingOptimizer(
                    optimizer=combined_optimizer,
                    clipping=clipping_type,
                    max_gradient=gc_config.max_gradient,
                    norm_type=gc_config.norm_type,
                    enable_global_grad_clip=gc_config.enable_global_grad_clip,
                )
        if dense_ema is not None:
            combined_optimizer = EMAOptimizer(combined_optimizer, dense_ema)
        optimizer = TZRecOptimizer(
            combined_optimizer,
            grad_scaler=grad_scaler,
            gradient_accumulation_steps=train_config.gradient_accumulation_steps,
            dense_optimizers=(dense_optimizer, *part_optimizers),
        )
        sparse_lr = optimizer_builder.create_scheduler(
            model.fused_optimizer, train_config.sparse_optimizer
        )
        dense_lr = optimizer_builder.create_scheduler(
            dense_optimizer, train_config.dense_optimizer
        )
        part_lrs = optimizer_builder.create_part_optim_schedulers(
            part_optimizers, train_config.dense_optimizer, part_optim_indices
        )

        lr_schedulers = [sparse_lr, dense_lr, *part_lrs]
        if ckpt_path is not None:
            runtime.checkpoints.restore(
                ckpt_path,
                model,
                None if ignore_restore_optimizer else optimizer,
                train_config.fine_tune_ckpt_param_map,
                dense_ema=dense_ema,
                lr_schedulers=(
                    lr_schedulers
                    if restore_from_model_dir and not ignore_restore_lr_scheduler
                    else None
                ),
            )
            if runtime.rocksdb is not None:
                runtime.rocksdb.refresh_background_io_rate()
            if not restore_from_model_dir:
                model.module.model.reset_train_metric()

        # use barrier to sync all workers, prevent rank zero save_message and create
        # model_dir first, other slow rank find model_dir already exists and
        # do continue train improperly.
        dist.barrier()

        if is_rank_zero:
            config_util.save_message(
                pipeline_config,
                os.path.join(pipeline_config.model_dir, "pipeline.config"),
            )
            with open(os.path.join(pipeline_config.model_dir, "version"), "w") as f:
                f.write(tzrec_version + "\n")

        delta_embedding_dumper = None
        if enable_delta_embedding_dump:
            delta_embedding_dumper = DeltaEmbeddingDumper(
                model,
                train_config.delta_embedding_dump_config,
                pipeline_config.model_dir,
                device,
                rocksdb=runtime.rocksdb,
            )

        try:
            if delta_embedding_dumper is not None:
                delta_embedding_dumper.start()
            _train_and_evaluate(
                model,
                optimizer,
                train_dataloader,
                eval_dataloader,
                lr_schedulers,
                pipeline_config.model_dir,
                train_config=train_config,
                eval_config=pipeline_config.eval_config,
                runtime=runtime,
                start_step=start_step,
                check_all_workers_data_status=_needs_batch_sync(data_config),
                dataloader_state=dataloader_state,
                delta_embedding_dumper=delta_embedding_dumper,
                pipeline_config_path=os.path.join(
                    pipeline_config.model_dir, "pipeline.config"
                ),
                dense_ema=dense_ema,
                export_config=pipeline_config.export_config,
            )
            if delta_embedding_dumper is not None:
                delta_embedding_dumper.close()
        except BaseException:
            # A training failure tears down the whole job (torchrun kills every
            # rank): request a non-draining abort so the uploader drops its
            # pending in-memory deltas instead of uploading doomed state; the
            # restarted run re-dumps from the latest checkpoint.
            if delta_embedding_dumper is not None:
                try:
                    delta_embedding_dumper.close(raise_on_error=False, drain=False)
                except Exception:
                    logger.exception("Failed to request delta uploader abort")
            raise

    if is_local_rank_zero:
        logger.info("Train and Evaluate Finished.")


def evaluate(
    pipeline_config_path: str,
    checkpoint_path: Optional[str] = None,
    eval_input_path: Optional[str] = None,
    eval_result_filename: str = "eval_result.txt",
    checkpoint_partition: Optional[str] = None,
) -> None:
    """Evaluate a EasyRec model.

    Args:
        pipeline_config_path (str): path to EasyRecConfig object.
        checkpoint_path (str, optional): if specified, will use this model instead of
            model specified by model_dir in pipeline_config_path
        eval_input_path (str, optional): eval data path, default use eval data in
            pipeline_config, could be a path or a list of paths
        eval_result_filename (str): evaluation result metrics save path.
        checkpoint_partition: exact end partition to evaluate.
    """
    pipeline_config = config_util.load_pipeline_config(pipeline_config_path)

    device, backend = init_process_group()
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    train_config = pipeline_config.train_config
    acc_utils.allow_tf32(train_config)

    data_config = pipeline_config.data_config
    # Build feature
    features = _create_features(list(pipeline_config.feature_configs), data_config)
    compiled_prompt = _compile_prompt(pipeline_config, features)

    eval_dataloader = create_dataloader(
        data_config,
        features,
        eval_input_path or pipeline_config.eval_input_path,
        mode=Mode.EVAL,
        compiled_prompt=compiled_prompt,
    )

    sampler_type = _get_sampler_type(data_config)

    # Build model
    model = _create_model(
        pipeline_config.model_config,
        features,
        list(data_config.label_fields),
        sample_weights=list(data_config.sample_weight_fields),
        sampler_type=sampler_type,
        compiled_prompt=compiled_prompt,
    )
    model = TrainWrapper(
        model, device=device, mixed_precision=train_config.mixed_precision
    )

    with ShardedModelRuntime.open(pipeline_config, mode="eval") as runtime:
        global_step = None
        if checkpoint_partition is not None:
            checkpoint_path, global_step = checkpoint_util.partition_checkpoint(
                checkpoint_path or pipeline_config.model_dir, checkpoint_partition
            )
        elif not checkpoint_path:
            checkpoint_path, global_step = runtime.checkpoints.latest_checkpoint()
        model = runtime.shard(
            model,
            device=device,
            # pyre-ignore [16]
            batch_size=eval_dataloader.dataset.sampled_batch_size,
            checkpoint_path=checkpoint_path,
        )

        if checkpoint_path:
            runtime.checkpoints.restore(
                checkpoint_path,
                model,
                use_dense_ema=config_util.use_dense_ema(
                    pipeline_config.eval_config,
                    train_config,
                ),
            )
        else:
            raise ValueError("Eval checkpoint path should be specified.")

        with (
            SummaryWriter(os.path.join(pipeline_config.model_dir, "eval"))
            if is_rank_zero
            else nullcontext(None)
        ) as summary_writer:
            _evaluate(
                model,
                eval_dataloader,
                eval_config=pipeline_config.eval_config,
                eval_result_filename=os.path.join(
                    pipeline_config.model_dir, eval_result_filename
                ),
                global_step=global_step,
                eval_summary_writer=summary_writer,
                rocksdb=runtime.rocksdb,
            )
        if is_local_rank_zero:
            logger.info("Evaluate Finished.")


def export(
    pipeline_config_path: str,
    export_dir: str,
    checkpoint_path: Optional[str] = None,
    asset_files: Optional[str] = None,
    additional_export_config: Optional[Dict[str, Union[bool, str]]] = None,
    item_input_path: Optional[str] = None,
    edit_config_json: Optional[str] = None,
) -> None:
    """Export a EasyRec model.

    Args:
        pipeline_config_path (str): path to EasyRecConfig object.
        export_dir (str): base directory where the model should be exported.
        checkpoint_path (str, optional): if specified, will use this model instead of
            model specified by model_dir in pipeline_config_path.
        asset_files (str, optional): more files will be copied to export_dir.
        additional_export_config (dict, optional): extra metadata for this full
            export only. Set ``export_config.cand_seq_pk`` for online dense exports.
        item_input_path (str, optional): override for the item tower's
            predict-mode dataloader input path. When set, the item tower
            reads from this path instead of ``train_input_path``.
        edit_config_json (str, optional): edit pipeline config json str.
    """
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0

    pipeline_config = config_util.load_pipeline_config(pipeline_config_path)
    if edit_config_json:
        config_util.edit_config(pipeline_config, json.loads(edit_config_json))
    ori_pipeline_config = copy.copy(pipeline_config)

    use_dist_emb, base_input_tile = ensure_input_tile_for_distributed_embedding(
        pipeline_config, additional_export_config=additional_export_config
    )

    # AOTI bakes allow_tf32 into Triton constexprs at trace time.
    acc_utils.allow_tf32_for_export(pipeline_config)

    if is_rank_zero:
        if os.path.exists(export_dir):
            raise RuntimeError(f"directory {export_dir} already exist.")
        if (
            pipeline_config.model_config.HasField("custom_model")
            and additional_export_config
            and "cand_seq_pk" in additional_export_config
            and not pipeline_config.export_config.HasField("cand_seq_pk")
        ):
            logger.warning(
                "Only this full export uses additional_export_config.cand_seq_pk. "
                "Set export_config.cand_seq_pk in pipeline.config for online "
                "dense exports to use the same input layout."
            )

    assets = []
    if asset_files:
        assets = asset_files.split(",")

    ckpt_manager = checkpoint_util.CheckpointManager(
        pipeline_config.model_dir, export_config=pipeline_config.export_config
    )
    if not checkpoint_path:
        if (
            pipeline_config.HasField("export_config")
            and pipeline_config.export_config.exporter_type == "best"
        ):
            checkpoint_path, _ = ckpt_manager.best_checkpoint()
        else:
            checkpoint_path, _ = ckpt_manager.latest_checkpoint()

    data_config = pipeline_config.data_config

    with acc_utils.export_env_scope(
        use_distributed_embedding=use_dist_emb, input_tile=base_input_tile
    ):
        # Build feature
        features = _create_features(list(pipeline_config.feature_configs), data_config)
        compiled_prompt = _compile_prompt(pipeline_config, features)

    # Re-read raw env INPUT_TILE so auto-resolved tile does not trigger explicit checks.
    use_dist_emb, model_input_tile = ensure_input_tile_for_distributed_embedding(
        pipeline_config,
        features=features,
        use_distributed_embedding=use_dist_emb,
        input_tile=os.environ.get("INPUT_TILE"),
        additional_export_config=additional_export_config,
    )
    is_match_cfg = pipeline_config.model_config.WhichOneof("model") == "match_model"
    # Build unexported MatchModel untiled; each wrapped tower resolves its own tile.
    create_input_tile = "0" if is_match_cfg else model_input_tile

    with acc_utils.export_env_scope(
        use_distributed_embedding=use_dist_emb, input_tile=create_input_tile
    ):
        # Build model
        model = _create_model(
            pipeline_config.model_config,
            features,
            list(data_config.label_fields),
            sampler_type=None,
            compiled_prompt=compiled_prompt,
            is_inference=True,
        )
        InferWrapper = ScriptWrapper
        model = InferWrapper(model)

    if isinstance(model.model, MatchModel):
        for name, module in model.model.named_children():
            if isinstance(module, MatchTower) or isinstance(module, MatchTowerWoEG):
                tower_dist_emb, tower_input_tile = (
                    ensure_input_tile_for_distributed_embedding(
                        ori_pipeline_config,
                        model=module,
                        features=cast(
                            Optional[List[BaseFeature]],
                            getattr(module, "features", None),
                        ),
                        use_distributed_embedding=use_dist_emb,
                        input_tile=os.environ.get("INPUT_TILE"),
                        additional_export_config=additional_export_config,
                    )
                )
                wrapper = (
                    TowerWrapper if isinstance(module, MatchTower) else TowerWoEGWrapper
                )
                with acc_utils.export_env_scope(
                    use_distributed_embedding=tower_dist_emb,
                    input_tile=tower_input_tile,
                ):
                    tower = InferWrapper(wrapper(module, name))
                tower_export_dir = os.path.join(export_dir, name.replace("_tower", ""))
                # item-tower-only; user tower falls back to `train_input_path`.
                tower_data_input_path = (
                    item_input_path if name == "item_tower" else None
                )
                export_model(
                    ori_pipeline_config,
                    tower,
                    checkpoint_path,
                    tower_export_dir,
                    assets=assets,
                    additional_export_config=additional_export_config,
                    data_input_path=tower_data_input_path,
                    use_distributed_embedding=tower_dist_emb,
                    input_tile=tower_input_tile,
                )
    elif isinstance(model.model, TDM):
        for name, module in model.model.named_children():
            if isinstance(module, EmbeddingGroup):
                with acc_utils.export_env_scope(
                    use_distributed_embedding=use_dist_emb,
                    input_tile=model_input_tile,
                ):
                    emb_module = InferWrapper(TDMEmbedding(module, name))
                export_model(
                    ori_pipeline_config,
                    emb_module,
                    checkpoint_path,
                    os.path.join(export_dir, "embedding"),
                    use_distributed_embedding=use_dist_emb,
                    input_tile=model_input_tile,
                )
                break
        export_model(
            ori_pipeline_config,
            model,
            checkpoint_path,
            os.path.join(export_dir, "model"),
            assets=assets,
            use_distributed_embedding=use_dist_emb,
            input_tile=model_input_tile,
        )
    elif isinstance(model.model, BaseGenRecModel):
        # tzrec serves the prompt front-end; the LM rides beside it as
        # HuggingFace weights for the engine that decodes
        if config_util.use_dense_ema(
            pipeline_config.export_config, pipeline_config.train_config
        ):
            raise ValueError(
                "HF export: dcp_to_hf reads <checkpoint>/model, so it cannot "
                "serve Dense EMA parameters. Set export_config.use_dense_ema to "
                "false to export the raw weights."
            )
        if not checkpoint_path:
            raise ValueError("HF export: no checkpoint found to convert.")
        with acc_utils.export_env_scope(
            use_distributed_embedding=use_dist_emb,
            input_tile=model_input_tile,
        ):
            front_end = InferWrapper(GenRecFrontEnd(model.model))
        # the front-end carries no backbone: the engine serves the LM from the
        # HuggingFace weights, so the copy built here is dead weight on every
        # rank once its config is read
        lm = model.model.lm
        backbone_config = lm.config
        # the engine runs the LM at the export precision, not in the parameter
        # dtype training kept its weights in
        export_dtype = acc_utils.mixed_precision_to_dtype(
            pipeline_config.export_config.mixed_precision
        )
        if export_dtype is not None:
            backbone_config.dtype = export_dtype
        generation_config = getattr(lm, "generation_config", None)
        del model.model.lm, lm
        export_model(
            ori_pipeline_config,
            front_end,
            checkpoint_path,
            export_dir,
            assets=assets,
            additional_export_config=additional_export_config,
            use_distributed_embedding=use_dist_emb,
            input_tile=model_input_tile,
        )
        if is_rank_zero:
            export_hf_assets(
                checkpoint_path,
                export_dir,
                compiled_prompt,
                backbone_config,
                generation_config,
            )
        elif dist.is_initialized() and dist.get_world_size() > 1:
            # Join the groups that rank 0 initializes while exporting MCore weights.
            from tzrec.utils.lm_checkpoint_util import is_mcore_checkpoint

            if is_mcore_checkpoint(checkpoint_path):
                from tzrec.modules.genrec.backbone import mcore_backbone

                mcore_backbone.ensure_single_rank_mpu()
    else:
        export_model(
            ori_pipeline_config,
            model,
            checkpoint_path,
            export_dir,
            assets=assets,
            additional_export_config=additional_export_config,
            use_distributed_embedding=use_dist_emb,
            input_tile=model_input_tile,
        )


def _write_predictions(
    writer: BaseWriter,
    predictions: Dict[str, torch.Tensor],
    reserves: RecordBatchTensor,
    output_cols: List[str],
) -> None:
    """Write predictions."""
    output_dict = OrderedDict()
    repeat_offsets = None
    if TARGET_REPEAT_INTERLEAVE_KEY in predictions:
        # for gr models, we need convert flatted predictions to ListArray for
        # keeping same batch-size with predictions
        repeat_offsets = pa.array(
            torch.ops.fbgemm.asynchronous_complete_cumsum(
                predictions[TARGET_REPEAT_INTERLEAVE_KEY]
            ).numpy()
        )

    for c in output_cols:
        if c == TARGET_REPEAT_INTERLEAVE_KEY:
            continue
        v = predictions[c]
        if torch.is_floating_point(v):
            v = v.float()
        v = v.tolist() if v.ndim > 1 else v.numpy()
        if repeat_offsets is None:
            output_dict[c] = pa.array(v)
        else:
            output_dict[c] = pa.ListArray.from_arrays(repeat_offsets, pa.array(v))

    reserve_batch_record = reserves.get()
    if reserve_batch_record is not None:
        for k, v in zip(
            reserve_batch_record.column_names, reserve_batch_record.columns
        ):
            output_dict[k] = v
    writer.write(output_dict)


def predict(
    predict_input_path: str,
    predict_output_path: str,
    scripted_model_path: str,
    reserved_columns: Optional[str] = None,
    output_columns: Optional[str] = None,
    batch_size: Optional[int] = None,
    is_profiling: bool = False,
    debug_level: int = 0,
    dataset_type: Optional[str] = None,
    predict_threads: Optional[int] = None,
    writer_type: Optional[str] = None,
    edit_config_json: Optional[str] = None,
    predict_steps: Optional[int] = None,
) -> None:
    """Predict a EasyRec exported model.

    Args:
        predict_input_path (str): inference input data path.
        predict_output_path (str): inference output data path.
        scripted_model_path (str): path to scripted model.
        reserved_columns (str, optional): columns to reserved in output.
        output_columns (str, optional): columns of model output.
        batch_size (int, optional): predict batch_size.
        is_profiling (bool): profiling predict process or not.
        debug_level (int, optional): debug level for debug parsed inputs etc.
        dataset_type (str, optional): dataset type, default use the type in pipeline.
        predict_threads (int, optional): predict threads num, default will
            use num_workers in data_config, or one per GPU for a distributed
            embedding or GenRec export.
        writer_type (int, optional): data writer type, default will be same as
            dataset_type in data_config.
        edit_config_json (str, optional): edit pipeline config json str.
        predict_steps (int, optional): total predict steps limit.
    """
    reserved_cols: Optional[List[str]] = None
    output_cols: Optional[List[str]] = None
    if reserved_columns is not None:
        reserved_cols = [x.strip() for x in reserved_columns.split(",")]
    if output_columns is not None:
        output_cols = [x.strip() for x in output_columns.split(",")]

    device, backend = init_process_group()

    fs, local_path = url_to_fs(scripted_model_path)
    if fs is not None:
        # scripted model use io in cpp, so that we can not path to fsspec
        local_path = os.environ.get("LOCAL_CACHE_DIR", local_path)
        if int(os.environ.get("LOCAL_RANK", 0)) == 0:
            # Clear stale cached model_acc.json before download so an older model's
            # flags cannot poison the newly fetched export.
            acc_json_cache = os.path.join(local_path, "model_acc.json")
            if os.path.exists(acc_json_cache):
                os.remove(acc_json_cache)
            logger.info(f"downloading {scripted_model_path} to {local_path}.")
            fs.download(
                scripted_model_path.rstrip("/") + "/", local_path, recursive=True
            )
        dist.barrier()
        scripted_model_path = local_path

    pipeline_config = config_util.load_pipeline_config(
        os.path.join(scripted_model_path, "pipeline.config"), allow_unknown_field=True
    )
    if batch_size:
        config_util.set_inference_batch_size(pipeline_config.data_config, batch_size)

    acc_utils.allow_tf32_for_export(pipeline_config)

    is_trt: bool = acc_utils.is_trt_predict(scripted_model_path)
    is_input_tile: bool = acc_utils.is_input_tile_predict(scripted_model_path)
    is_dist_emb: bool = acc_utils.is_distributed_embedding_predict(scripted_model_path)
    is_genrec: bool = (
        pipeline_config.model_config.WhichOneof("model") == "genrec_causal_lm_model"
    )

    if dataset_type:
        pipeline_config.data_config.dataset_type = getattr(DatasetType, dataset_type)
    if edit_config_json:
        edit_config_json = json.loads(edit_config_json)
        config_util.edit_config(pipeline_config, edit_config_json)
    if acc_utils.is_input_tile_3_online_predict(scripted_model_path):
        if config_util.get_inference_batch_size(pipeline_config.data_config) > 1:
            raise ValueError(
                "Offline prediction with batch_size > 1 is not supported for "
                "models exported with INPUT_TILE_3_ONLINE=1; set batch_size=1 "
                "or re-export with INPUT_TILE_3_ONLINE=0."
            )
    if is_trt:
        # predict batch_size too large may out of range
        data_config = pipeline_config.data_config
        inference_batch_size = config_util.get_inference_batch_size(data_config)
        inference_batch_size = min(
            inference_batch_size, acc_utils.get_max_export_batch_size()
        )
        config_util.set_inference_batch_size(data_config, inference_batch_size)
        logger.info("using new batch_size: %s in trt predict", inference_batch_size)

    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0

    data_config: DataConfig = pipeline_config.data_config
    data_config.drop_remainder = False
    # Build feature
    features = _create_features(list(pipeline_config.feature_configs), data_config)

    # an export assembles its own prompt, so predicting it needs no tokenizer
    infer_dataloader = create_dataloader(
        data_config,
        features,
        predict_input_path,
        reserved_columns=reserved_cols,
        mode=Mode.PREDICT,
        debug_level=debug_level,
    )
    infer_iterator = infer_dataloader.get_iterator()  # pyre-ignore[16]

    if writer_type is None:
        writer_type = DatasetType.Name(data_config.dataset_type).replace(
            "Dataset", "Writer"
        )
    writer: BaseWriter = create_writer(
        predict_output_path,
        writer_type,
        quota_name=data_config.odps_data_quota_name,
    )

    # forward workers are spread over forward_devices.
    forward_devices = [device]
    if is_dist_emb:
        if int(os.environ.get("LOCAL_WORLD_SIZE", 1)) == 1:
            # one process per node: the local GPUs share one host copy of the tables.
            forward_devices = [
                torch.device("cuda", i) for i in range(torch.cuda.device_count())
            ]
        else:
            logger.warning(
                "each predict process loads its own host copy of the sparse "
                "embeddings, launch with --nproc_per_node=1 to share one copy "
                "between all GPUs of a node."
            )

    plogger = None
    if is_local_rank_zero:
        plogger = ProgressLogger(desc="Predicting", miniters=10)

    prof = None
    if is_profiling:
        prof = torch.profiler.profile(
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=10, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                os.path.join(scripted_model_path, "predict_trace")
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
        prof.start()

    if predict_threads is None:
        # with a distributed embedding, each lookup stream holds its own NVE buffers;
        # with a genrec export, each decode holds its own KV cache.
        predict_threads = (
            len(forward_devices)
            if is_dist_emb or is_genrec
            else max(data_config.num_workers, len(forward_devices))
        )
    elif is_dist_emb and predict_threads > len(forward_devices):
        logger.warning(
            f"predict_threads={predict_threads} runs more than one lookup stream per "
            "GPU; each holds its own NVE lookup buffers outside the GPU cache budget, "
            "set a lower DIST_EMB_GPU_CACHE_RATIO if GPU memory runs out."
        )
    elif is_genrec and predict_threads > len(forward_devices):
        logger.warning(
            f"predict_threads={predict_threads} runs more than one decode per GPU; "
            "each holds its own beam KV cache, lower it if GPU memory runs out."
        )
    # NVE keeps one lookup context per CUDA stream, so each worker gets its own.
    worker_streams = (
        [
            torch.cuda.Stream(forward_devices[i % len(forward_devices)])
            for i in range(predict_threads)
        ]
        if is_dist_emb
        else []
    )
    data_queue: Queue[Optional[Batch]] = Queue(maxsize=predict_threads * 2)
    pred_queue: Queue[Optional[Tuple[Dict[str, torch.Tensor], RecordBatchTensor]]] = (
        Queue(maxsize=predict_threads * 2)
    )
    failure_queue: Queue[predict_util.PredictPipelineFailure] = Queue()
    cancel_event: Event = Event()
    input_batches = 0

    # when predicting with a model exported using INPUT_TILE,
    #  we set the batch size tensor to 1 to disable tiling.
    tile_batch_size = torch.tensor(1, dtype=torch.int64) if is_input_tile else None

    def _forward(
        batch: Batch, device: torch.device = device
    ) -> Tuple[Dict[str, torch.Tensor], RecordBatchTensor]:
        with torch.no_grad():
            predictions = batch_model(batch, tile_batch_size, device)
            if device.type == "cuda":
                predictions = {k: v.to("cpu") for k, v in predictions.items()}
            return predictions, batch.reserves

    def _write(
        predictions: Dict[str, torch.Tensor],
        reserves: RecordBatchTensor,
        output_cols: List[str],
    ) -> None:
        _write_predictions(writer, predictions, reserves, output_cols)

    def _write_loop(output_cols: List[str]) -> None:
        stage = "writer"
        try:
            while True:
                pred = predict_util.queue_get_interruptibly(
                    pred_queue, cancel_event, f"{stage} input"
                )
                if pred is None:
                    return
                predictions, reserves = pred
                _write(predictions, reserves, output_cols)
        except predict_util.PredictPipelineCancelled:
            return
        except BaseException as error:
            predict_util.report_failure(failure_queue, cancel_event, stage, None, error)

    def _forward_loop(worker_id: int) -> None:
        stage = "forward"
        worker_device = forward_devices[worker_id % len(forward_devices)]
        stream_ctx = (
            torch.cuda.stream(worker_streams[worker_id])
            if worker_streams
            else nullcontext()
        )
        try:
            with stream_ctx:
                while True:
                    batch = predict_util.queue_get_interruptibly(
                        data_queue,
                        cancel_event,
                        f"{stage}[{worker_id}] input",
                    )
                    if batch is None:
                        return
                    pred = _forward(batch, worker_device)
                    predict_util.queue_put_interruptibly(
                        pred_queue,
                        pred,
                        cancel_event,
                        f"{stage}[{worker_id}] output",
                    )
        except predict_util.PredictPipelineCancelled:
            return
        except BaseException as error:
            predict_util.report_failure(
                failure_queue, cancel_event, stage, worker_id, error
            )

    forward_t_list: List[Thread] = []
    write_t: Optional[Thread] = None
    pipeline_error: Optional[BaseException] = None
    i_step = 0
    try:
        # loaded in the guarded scope: a failed load still reaches the commit
        # rendezvous below, so other ranks fail fast instead of waiting.
        batch_model = predict_util.load_predict_model(
            scripted_model_path,
            forward_devices,
            log_model=is_profiling and is_rank_zero,
            pipeline_config=pipeline_config,
        )
        while True:
            try:
                batch = next(infer_iterator)
                if i_step == 0:
                    # on worker 0's stream, so it adds no lookup context of its own.
                    with (
                        torch.cuda.stream(worker_streams[0])
                        if worker_streams
                        else nullcontext()
                    ):
                        predictions, reserves = _forward(batch)
                    input_batches += 1
                    if output_cols is None:
                        output_cols = sorted(predictions.keys())
                    _write(predictions, reserves, output_cols)
                    for worker_id in range(predict_threads):
                        t = Thread(
                            target=_forward_loop,
                            args=(worker_id,),
                            name=f"predict-forward-{worker_id}",
                            daemon=True,
                        )
                        t.start()
                        forward_t_list.append(t)
                    t = Thread(
                        target=_write_loop,
                        args=(output_cols,),
                        name="predict-writer",
                        daemon=True,
                    )
                    t.start()
                    write_t = t
                else:
                    predict_util.queue_put_interruptibly(
                        data_queue,
                        batch,
                        cancel_event,
                        "input producer",
                    )
                    input_batches += 1

                if plogger is not None:
                    plogger.log(i_step)
                if prof is not None:
                    prof.step()
                i_step += 1
                if predict_steps is not None and i_step >= predict_steps:
                    break
            except StopIteration:
                break

        for _ in range(len(forward_t_list)):
            predict_util.queue_put_interruptibly(
                data_queue,
                None,
                cancel_event,
                "input completion",
            )
        predict_util.wait_for_pipeline([], forward_t_list, failure_queue, cancel_event)
        if write_t is not None:
            predict_util.queue_put_interruptibly(
                pred_queue,
                None,
                cancel_event,
                "writer completion",
            )
            predict_util.wait_for_pipeline([], [write_t], failure_queue, cancel_event)
    except Exception as error:
        pipeline_error = predict_util.resolve_pipeline_error(error, failure_queue)
    finally:
        pipeline_threads = [*forward_t_list]
        if write_t is not None:
            pipeline_threads.append(write_t)
        predict_util.cleanup_pipeline([], pipeline_threads, [], cancel_event)
        if prof is not None:
            # nothing here may raise, or this rank skips the commit rendezvous.
            try:
                prof.stop()
            except Exception:
                logger.exception("Failed to stop the prediction profiler.")

    predict_util.commit_prediction_output(writer, pipeline_error, input_batches, device)
    if is_local_rank_zero:
        logger.info("Predict Finished.")


def predict_checkpoint(
    pipeline_config_path: str,
    predict_input_path: str,
    predict_output_path: str,
    checkpoint_path: Optional[str] = None,
    reserved_columns: Optional[str] = None,
    output_columns: Optional[str] = None,
    batch_size: Optional[int] = None,
    debug_level: int = 0,
    dataset_type: Optional[str] = None,
    writer_type: Optional[str] = None,
    edit_config_json: Optional[str] = None,
    predict_steps: Optional[int] = None,
) -> None:
    """Predict a EasyRec checkpoint model.

    Args:
        pipeline_config_path (str): path to EasyRecConfig object.
        predict_input_path (str): inference input data path.
        predict_output_path (str): inference output data path.
        checkpoint_path (str, optional): if specified, will use this model instead of
            model specified by model_dir in pipeline_config_path
        reserved_columns (str, optional): columns to reserved in output.
        output_columns (str, optional): columns of model output.
        batch_size (int, optional): predict batch_size.
        debug_level (int, optional): debug level for debug parsed inputs etc.
        dataset_type (str, optional): dataset type, default use the type in pipeline.
        writer_type (int, optional): data writer type, default will be same as
            dataset_type in data_config.
        edit_config_json (str, optional): edit pipeline config json str.
        predict_steps (int, optional): total predict steps limit.
    """
    reserved_cols: Optional[List[str]] = None
    output_cols: Optional[List[str]] = None
    if reserved_columns is not None:
        reserved_cols = [x.strip() for x in reserved_columns.split(",")]
    if output_columns is not None:
        output_cols = [x.strip() for x in output_columns.split(",")]

    pipeline_config = config_util.load_pipeline_config(pipeline_config_path)

    model_type = pipeline_config.model_config.WhichOneof("model")
    assert model_type not in ["mind", "dssm", "dssm_v2", "dat"], (
        "Currently twin-tower alike models are not supported in "
        "checkpoint predict, please run export firstly and use "
        "scripted model to predict."
    )

    if batch_size:
        config_util.set_inference_batch_size(pipeline_config.data_config, batch_size)
    if dataset_type:
        pipeline_config.data_config.dataset_type = getattr(DatasetType, dataset_type)
    if edit_config_json:
        edit_config_json = json.loads(edit_config_json)
        config_util.edit_config(pipeline_config, edit_config_json)

    device, backend = init_process_group()
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    train_config = pipeline_config.train_config
    acc_utils.allow_tf32(train_config)

    data_config = pipeline_config.data_config
    # Build feature
    features = _create_features(list(pipeline_config.feature_configs), data_config)
    compiled_prompt = _compile_prompt(pipeline_config, features)

    # Build dataloader
    predict_dataloader = create_dataloader(
        data_config,
        features,
        predict_input_path,
        reserved_columns=reserved_cols,
        mode=Mode.PREDICT,
        compiled_prompt=compiled_prompt,
        debug_level=debug_level,
    )

    # Build writer
    if writer_type is None:
        writer_type = DatasetType.Name(data_config.dataset_type).replace(
            "Dataset", "Writer"
        )
    writer: BaseWriter = create_writer(
        predict_output_path,
        writer_type,
        quota_name=data_config.odps_data_quota_name,
    )

    # Build model
    model = _create_model(
        pipeline_config.model_config,
        features,
        [],
        compiled_prompt=compiled_prompt,
        is_inference=True,
    )
    model = PredictWrapper(
        model,
        device=device,
        mixed_precision=train_config.mixed_precision,
        output_cols=output_cols,
    )

    # The runtime stays open through the last forward, thread cleanup and the
    # output-commit rendezvous; cleanup must not make one rank skip commit.
    with ShardedModelRuntime.open(
        pipeline_config, mode="predict_checkpoint"
    ) as runtime:
        global_step = None
        if not checkpoint_path:
            checkpoint_path, global_step = runtime.checkpoints.latest_checkpoint()
        model = runtime.shard(
            model,
            device=device,
            # pyre-ignore [16]
            batch_size=predict_dataloader.dataset.sampled_batch_size,
            checkpoint_path=checkpoint_path,
        )
        model.eval()

        if checkpoint_path:
            runtime.checkpoints.restore(
                checkpoint_path,
                model,
                use_dense_ema=config_util.use_dense_ema(
                    pipeline_config.export_config,
                    train_config,
                ),
            )
        else:
            raise ValueError("Predict checkpoint path should be specified.")

        pred_queue: Queue[
            Optional[Tuple[Dict[str, torch.Tensor], RecordBatchTensor]]
        ] = Queue(maxsize=3)
        failure_queue: Queue[predict_util.PredictPipelineFailure] = Queue()
        cancel_event: Event = Event()
        input_batches = 0

        def _write(
            predictions: Dict[str, torch.Tensor],
            reserves: RecordBatchTensor,
            output_cols: List[str],
        ) -> None:
            _write_predictions(writer, predictions, reserves, output_cols)

        def _write_loop(output_cols: List[str]) -> None:
            stage = "writer"
            try:
                while True:
                    pred = predict_util.queue_get_interruptibly(
                        pred_queue, cancel_event, f"{stage} input"
                    )
                    if pred is None:
                        return
                    predictions, reserves = pred
                    _write(predictions, reserves, output_cols)
            except predict_util.PredictPipelineCancelled:
                return
            except BaseException as error:
                predict_util.report_failure(
                    failure_queue, cancel_event, stage, None, error
                )

        pipeline = PredictPipelineSparseDist(
            model,
            None,
            model.device,
            execute_all_batches=True,
            rocksdb=runtime.rocksdb,
        )
        iterator = predict_dataloader.get_iterator()  # pyre-ignore[16]
        step_iter = range(predict_steps) if predict_steps else itertools.count(0)

        desc_suffix = ""
        if global_step is not None:
            desc_suffix += f" model-{global_step}"
        plogger = None
        if is_local_rank_zero:
            plogger = ProgressLogger(desc=f"Predicting{desc_suffix}")

        write_t: Optional[Thread] = None
        pipeline_error: Optional[BaseException] = None
        with torch.no_grad():
            i_step = 0
            try:
                for i_step in step_iter:
                    try:
                        predictions, batch = pipeline.progress(iterator)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        if batch.dummy:
                            continue
                        if i_step == 0:
                            output_cols = sorted(predictions.keys())
                            input_batches += 1
                            _write(predictions, batch.reserves, output_cols)
                            t = Thread(
                                target=_write_loop,
                                args=(output_cols,),
                                name="checkpoint-predict-writer",
                                daemon=True,
                            )
                            t.start()
                            write_t = t
                        else:
                            predict_util.queue_put_interruptibly(
                                pred_queue,
                                (predictions, batch.reserves),
                                cancel_event,
                                "checkpoint output",
                            )
                            input_batches += 1
                        if plogger and i_step % 100 == 0:
                            plogger.log(i_step)
                    except StopIteration:
                        break
                if plogger is not None:
                    plogger.log(i_step)
                if write_t is not None:
                    predict_util.queue_put_interruptibly(
                        pred_queue,
                        None,
                        cancel_event,
                        "checkpoint writer completion",
                    )
                    predict_util.wait_for_pipeline(
                        [], [write_t], failure_queue, cancel_event
                    )
            except Exception as error:
                pipeline_error = predict_util.resolve_pipeline_error(
                    error, failure_queue
                )
            finally:
                pipeline_threads = [] if write_t is None else [write_t]
                predict_util.cleanup_pipeline([], pipeline_threads, [], cancel_event)

        predict_util.commit_prediction_output(
            writer, pipeline_error, input_batches, device
        )

    logger.info(f"Predict worker-{os.environ.get('RANK', '0')} Finished.")
