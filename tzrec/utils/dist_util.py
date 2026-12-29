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
import os
from datetime import timedelta
from queue import Queue
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)

import torch
from torch import distributed as dist
from torch import nn
from torch.autograd.profiler import record_function
from torchrec.distributed.embedding_types import (
    KJTList,
)
from torchrec.distributed.embeddingbag import (
    ShardedEmbeddingBagCollection,
    _create_mean_pooling_divisor,
)
from torchrec.distributed.mc_embedding_modules import (
    ShrdCtx,
)
from torchrec.distributed.mc_embeddingbag import (
    ShardedManagedCollisionEmbeddingBagCollection,
)
from torchrec.distributed.model_parallel import DataParallelWrapper
from torchrec.distributed.model_parallel import (
    DistributedModelParallel as _DistributedModelParallel,
)
from torchrec.distributed.train_pipeline import TrainPipelineBase as _TrainPipelineBase
from torchrec.distributed.train_pipeline import TrainPipelineContext
from torchrec.distributed.train_pipeline import (
    TrainPipelineSparseDist as _TrainPipelineSparseDist,
)
from torchrec.distributed.train_pipeline.pipeline_context import In, Out
from torchrec.distributed.types import (
    Awaitable,
    ModuleSharder,
    NoWait,
    ShardedModule,
    ShardingEnv,
    ShardingPlan,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Pipelineable

from tzrec.acc import utils as acc_utils
from tzrec.modules.sparse_input import has_sparse_input_postproc
from tzrec.utils.logging_util import logger

if TYPE_CHECKING:
    from tzrec.utils.rocksdb_util import RocksDBRuntime, _PrefetchTarget

_DATASET_PROCESS_GROUPS: Dict[Tuple[dist.ProcessGroup, int], dist.ProcessGroup] = {}


def init_process_group() -> Tuple[torch.device, str]:
    """Initialize training and dataset groups and return the device and backend."""
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        device: torch.device = torch.device(f"cuda:{rank}")
        backend = "nccl"
        torch.cuda.set_device(device)
    else:
        device: torch.device = torch.device("cpu")
        backend = "gloo"

    pg_timeout = None
    if "PROCESS_GROUP_TIMEOUT_SECONDS" in os.environ:
        pg_timeout = timedelta(
            seconds=(int(os.environ["PROCESS_GROUP_TIMEOUT_SECONDS"]))
        )
    dist.init_process_group(backend=backend, timeout=pg_timeout)
    # NOTE: Create the dataset group at the same point on every rank.
    get_dataset_process_group()

    return device, backend


def get_dataset_process_group(
    world_size: Optional[int] = None,
) -> Optional[dist.ProcessGroup]:
    """Get a dedicated Gloo group for dataset metadata communication.

    All ranks must call this in the same order when first requesting a group.
    Groups are reused within the current default process group. A single-rank
    WORLD_SIZE scope, such as export warm-up, skips communication even when
    the training process group is still initialized. New groups honor
    PROCESS_GROUP_TIMEOUT_SECONDS when configured.

    Args:
        world_size: Group size spanning ranks 0 through world_size - 1.
            Defaults to WORLD_SIZE; a value of 1 disables communication.

    Returns:
        A Gloo group, or None for local reading without collectives.
    """
    if world_size is None:
        world_size = acc_utils.get_world_size()
    if world_size <= 1 or not dist.is_initialized():
        return None
    key = (cast(dist.ProcessGroup, dist.group.WORLD), world_size)
    if key not in _DATASET_PROCESS_GROUPS:
        pg_timeout = None
        if "PROCESS_GROUP_TIMEOUT_SECONDS" in os.environ:
            pg_timeout = timedelta(
                seconds=int(os.environ["PROCESS_GROUP_TIMEOUT_SECONDS"])
            )
        _DATASET_PROCESS_GROUPS[key] = cast(
            dist.ProcessGroup,
            dist.new_group(
                ranks=list(range(world_size)), backend="gloo", timeout=pg_timeout
            ),
        )
    return _DATASET_PROCESS_GROUPS[key]


# fix missing create_mean_pooling_callback of mc-ebc input_dist
def _mc_ebc_input_dist(
    # pyre-ignore [2]
    self,
    ctx: ShrdCtx,
    features: KeyedJaggedTensor,
) -> Awaitable[Awaitable[KJTList]]:
    ctx.variable_batch_per_feature = features.variable_stride_per_key()
    ctx.inverse_indices = features.inverse_indices_or_none()

    if self._embedding_module._has_uninitialized_input_dist:
        self._features_order = []
        # disable feature permutation in mc, because we should
        # permute features in mc-ebc before mean pooling callback.
        if self._managed_collision_collection._has_uninitialized_input_dists:
            self._managed_collision_collection._create_input_dists(
                input_feature_names=features.keys()
            )
            self._managed_collision_collection._has_uninitialized_input_dists = False
            if self._managed_collision_collection._features_order:
                self._features_order = (
                    self._managed_collision_collection._features_order
                )
                self._managed_collision_collection._features_order = []
            # merge vbe support for mc-ebc in torchrec 1.5.0
            if ctx.variable_batch_per_feature:
                if self._return_remapped_features:
                    raise NotImplementedError(
                        "VBE is not supported currently for "
                        "return_remapped_features=True."
                    )
                # pyre-ignore [16]
                self._embedding_module._create_inverse_indices_permute_indices(
                    ctx.inverse_indices
                )
        if self._embedding_module._has_mean_pooling_callback:
            self._embedding_module._init_mean_pooling_callback(
                features.keys(),
                ctx.inverse_indices,
            )
        self._embedding_module._has_uninitialized_input_dist = False

    with torch.no_grad():
        if self._features_order:
            features = features.permute(
                self._features_order,
                self._managed_collision_collection._features_order_tensor,
            )
        if self._embedding_module._has_mean_pooling_callback:
            ctx.divisor = _create_mean_pooling_divisor(
                lengths=features.lengths(),
                stride=features.stride(),
                keys=features.keys(),
                offsets=features.offsets(),
                pooling_type_to_rs_features=self._embedding_module._pooling_type_to_rs_features,
                stride_per_key=features.stride_per_key(),
                dim_per_key=self._embedding_module._dim_per_key,
                embedding_names=self._embedding_module._embedding_names,
                embedding_dims=self._embedding_module._embedding_dims,
                variable_batch_per_feature=ctx.variable_batch_per_feature,
                kjt_inverse_order=self._embedding_module._kjt_inverse_order,
                kjt_key_indices=self._embedding_module._kjt_key_indices,
                kt_key_ordering=self._embedding_module._kt_key_ordering,
                inverse_indices=ctx.inverse_indices,
                weights=features.weights_or_none(),
                rs_mean_embedding_mask=self._embedding_module._rs_mean_embedding_mask,
            )
    # TODO: resolve incompatibility with different contexts
    return self._managed_collision_collection.input_dist(ctx, features)


ShardedManagedCollisionEmbeddingBagCollection.input_dist = _mc_ebc_input_dist


def DistributedModelParallel(
    module: nn.Module,
    env: Optional[ShardingEnv] = None,
    device: Optional[torch.device] = None,
    plan: Optional[ShardingPlan] = None,
    sharders: Optional[List[ModuleSharder[torch.nn.Module]]] = None,
    init_data_parallel: bool = True,
    init_parameters: bool = True,
    data_parallel_wrapper: Optional[DataParallelWrapper] = None,
) -> _DistributedModelParallel:
    """Entry point to model parallelism.

    we custom ddp to make input_dist of ShardModel uninitialized.
    mc-ebc now make _has_uninitialized_input_dist = True in init.
    TODO: use torchrec DistributedModelParallel when torchrec fix it.
    """
    model = _DistributedModelParallel(
        module,
        env,
        device,
        plan,
        sharders,
        init_data_parallel,
        init_parameters,
        data_parallel_wrapper,
    )
    for _, m in model.named_modules():
        if hasattr(m, "_has_uninitialized_input_dist") and isinstance(
            m, ShardedEmbeddingBagCollection
        ):
            m._has_uninitialized_input_dist = True
    return model


def _pipeline_backward(losses: torch.Tensor, optimizer: torch.optim.Optimizer) -> None:
    with record_function("## backward ##"):
        loss = torch.sum(losses, dim=0)
        if (
            hasattr(optimizer, "_gradient_accumulation_steps")
            # pyre-ignore [16]
            and optimizer._gradient_accumulation_steps > 1
        ):
            loss = loss / optimizer._gradient_accumulation_steps
        # pyre-ignore [16]
        if hasattr(optimizer, "_grad_scaler") and optimizer._grad_scaler is not None:
            optimizer._grad_scaler.scale(loss).backward()
        else:
            loss.backward()


def _all_workers_have_batch(batch: Optional[In], device: torch.device) -> bool:
    """Stop fetching new batches as soon as one rank runs out of data."""
    has_batch = torch.tensor(int(batch is not None), dtype=torch.int32, device=device)
    dist.all_reduce(has_batch, op=dist.ReduceOp.MIN)
    return bool(has_batch.item())


class TrainPipelineBase(_TrainPipelineBase):
    """TorchEasyRec's TrainPipelineBase, make backward support grad scaler."""

    def __init__(
        self, *args: Any, check_all_workers_data_status: bool = False, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self._check_all_workers_data_status = check_all_workers_data_status

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        batch = super()._next_batch(dataloader_iter)
        if self._check_all_workers_data_status and not _all_workers_have_batch(
            batch, self._device
        ):
            self._data_iter_stopped = True
            return None
        return batch

    @property
    def input_drained(self) -> bool:
        """Whether the input is exhausted and its last batch has been processed."""
        return self._data_iter_stopped and self._cur_batch is None

    def _backward(self, losses: torch.Tensor) -> None:
        _pipeline_backward(losses, self._optimizer)


_PREFETCH_PIPELINE_IDS = itertools.count(1)


class TrainPipelineSparseDist(_TrainPipelineSparseDist):
    """TorchEasyRec's TrainPipelineSparseDist, make backward support grad scaler."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        context_type: Type[TrainPipelineContext] = TrainPipelineContext,
        pipeline_postproc: Optional[bool] = None,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        dmp_collection_sync_interval_batches: Optional[int] = 1,
        enqueue_batch_after_forward: bool = False,
        check_all_workers_data_status: bool = False,
        rocksdb: Optional["RocksDBRuntime"] = None,
    ) -> None:
        if pipeline_postproc is None:
            pipeline_postproc = isinstance(
                model, _DistributedModelParallel
            ) and has_sparse_input_postproc(model.module)
        # All ranks must agree on enabling prefetch because it shifts
        # wait_sparse_data_dist ahead of forward.
        prefetch_rocksdb = (
            rocksdb
            if (
                device.type == "cuda"
                and rocksdb is not None
                and rocksdb.config.enable_prefetch
                and rocksdb.session is not None
            )
            else None
        )
        self._rocksdb = prefetch_rocksdb
        self._rocksdb_forward: Optional[Callable[..., Tuple[torch.Tensor, Any]]] = (
            custom_model_fwd
        )
        self._prefetch_targets: Optional[Dict[str, List["_PrefetchTarget"]]] = None
        self._prefetch_pipeline_id = next(_PREFETCH_PIPELINE_IDS)
        super().__init__(
            model,
            optimizer,
            device,
            execute_all_batches,
            apply_jit,
            context_type,
            pipeline_postproc,
            self._forward_with_rocksdb_prefetch
            if prefetch_rocksdb is not None
            else custom_model_fwd,
            dmp_collection_sync_interval_batches,
            enqueue_batch_after_forward,
        )
        self._check_all_workers_data_status = check_all_workers_data_status
        self._sync_at_progress_entry = (
            device.type == "cuda"
            and dist.is_initialized()
            and torch.cuda.get_device_capability(device)[0] < 7
        )
        if self._sync_at_progress_entry and int(os.environ.get("RANK", 0)) == 0:
            logger.info(
                "TrainPipelineSparseDist: cc<7.0 detected on %s; "
                "enabling per-iter dist.barrier() at progress() entry",
                device,
            )

    def attach(
        self, model: Optional[torch.nn.Module] = None, sparse_dist: bool = True
    ) -> None:
        """Finish the pending second phase of sparse distribution on resume."""
        super().attach(model, sparse_dist)
        if sparse_dist and self.contexts:
            self.wait_sparse_data_dist(self.contexts[0])

    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """Run one training iter, with optional pre-iter barrier on cc<7.0."""
        if self._sync_at_progress_entry:
            # workaround NCCL deadlock from unconditional next-batch
            # KJT a2a in upstream progress() on Pascal GPUs (cc<7.0).
            dist.barrier()
        return super().progress(dataloader_iter)

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        if dataloader_iter is not self._dataloader_iter:
            self._dataloader_iter = dataloader_iter
            self._dataloader_exhausted = False

        if self._dataloader_exhausted:
            return None
        with record_function("## next_batch ##"):
            batch = next(dataloader_iter, None)
        if self._check_all_workers_data_status and not _all_workers_have_batch(
            batch, self._device
        ):
            batch = None
        self._dataloader_exhausted = batch is None
        return batch

    @property
    def input_drained(self) -> bool:
        """Whether the input is exhausted and its last batch has been processed."""
        return self._dataloader_exhausted and not self.batches

    def _forward_with_rocksdb_prefetch(
        self, batch: Optional[In]
    ) -> Tuple[torch.Tensor, Out]:
        """Submit next-batch cold RocksDB reads and consume this batch's prefetch."""
        assert self._rocksdb is not None
        session = self._rocksdb.session
        if self._prefetch_targets is None:
            self._prefetch_targets = self._rocksdb.resolve_prefetch_targets(
                self._pipelined_modules
            )
        if len(self.contexts) > 1:
            with record_function("## rocksdb prefetch ##"):
                next_context = self.contexts[1]
                # Every rank must enqueue next-batch values/lengths AllToAll
                # before forward even if it owns no local RocksDB shards.
                self.wait_sparse_data_dist(next_context)
                requests = next_context.input_dist_tensors_requests
                next_batch_key = (self._prefetch_pipeline_id, next_context.index)
                stream = None
                for name, request in requests.items():
                    targets = self._prefetch_targets.get(name)
                    if not targets:
                        continue
                    with self._stream_context(self._data_dist_stream):
                        inputs = request.wait()
                    requests[name] = NoWait(inputs)
                    if stream is None:
                        stream = torch.cuda.current_stream(self._device)
                    stream.wait_stream(self._data_dist_stream)
                    inputs.record_stream(stream)
                    with torch.no_grad():
                        self._rocksdb.submit_prefetch(next_batch_key, inputs, targets)
        forward = self._rocksdb_forward or self._model
        batch_key = (self._prefetch_pipeline_id, self.contexts[0].index)
        with session.prefetch_scope(batch_key):
            return forward(batch)

    def _backward(self, losses: torch.Tensor) -> None:
        _pipeline_backward(losses, self._optimizer)


def _next_padded_batch(
    iterator: Iterator[In], previous: Optional[Pipelineable], device: torch.device
) -> Optional[In]:
    """Keep eval and prediction ranks in sync until all inputs are exhausted."""
    with record_function("## next_batch ##"):
        batch = next(iterator, None)
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return batch

    active = torch.tensor(int(batch is not None), device=device)
    dist.all_reduce(active)
    if previous is None and 0 < active.item() < dist.get_world_size():
        # A rank with no first batch needs a template before device transfer.
        source = torch.tensor(
            dist.get_rank() if batch is not None else -1, device=device
        )
        dist.all_reduce(source, dist.ReduceOp.MAX)
        template = [batch]
        dist.broadcast_object_list(
            template, src=int(source.item()), group=get_dataset_process_group()
        )
        previous = template[0]
    if batch is None and active.item() > 0:
        assert previous is not None
        batch = cast(In, copy.copy(previous))
        batch.dummy = True
    return batch


class PredictPipelineBase(TrainPipelineBase):
    """Run dense evaluation with aligned forwards on uneven inputs."""

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """Stop prefetching only when every rank is done."""
        batch = _next_padded_batch(dataloader_iter, self._cur_batch, self._device)
        self._data_iter_stopped = batch is None
        return batch


class PredictPipelineSparseDist(TrainPipelineSparseDist):
    """Run sharded evaluation and prediction with aligned forwards."""

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """Pad exhausted ranks until the last rank drains its iterator."""
        if dataloader_iter is not self._dataloader_iter:
            self._dataloader_iter = dataloader_iter
            self._dataloader_exhausted = False

        if self._dataloader_exhausted:
            return None
        previous = self.batches[0] if self.batches else None
        batch = _next_padded_batch(dataloader_iter, previous, self._device)
        self._dataloader_exhausted = batch is None
        return batch


def create_train_pipeline(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    check_all_workers_data_status: bool = False,
    rocksdb: Optional["RocksDBRuntime"] = None,
) -> Union[TrainPipelineBase, TrainPipelineSparseDist]:
    """Create a training pipeline or a padded evaluation pipeline.

    Args:
        model (nn.Module): a DMP model.
        optimizer (torch.optim.Optimizer): a KeyedOptimizer, or None for evaluation.
        check_all_workers_data_status (bool): stop at the shortest rank even
            when no optimizer is supplied.
        rocksdb (Optional[RocksDBRuntime]): optional RocksDB runtime used to
            overlap read-only background prefetch during training and evaluation.

    Return:
        a TrainPipeline.
    """
    has_sparse_module = False

    q = Queue()
    q.put(model.module)
    while not q.empty():
        m = q.get()
        if isinstance(m, ShardedModule):
            has_sparse_module = True
            break
        else:
            for child in m.children():
                q.put(child)

    if optimizer is None and not check_all_workers_data_status:
        if has_sparse_module:
            return PredictPipelineSparseDist(model, None, model.device, rocksdb=rocksdb)
        return PredictPipelineBase(model, None, model.device)

    if not has_sparse_module:
        # pyre-ignore [6]
        return TrainPipelineBase(
            model,
            optimizer,
            model.device,
            check_all_workers_data_status=check_all_workers_data_status,
        )
    else:
        return TrainPipelineSparseDist(
            model,
            # pyre-ignore [6]
            optimizer,
            model.device,
            execute_all_batches=True,
            check_all_workers_data_status=check_all_workers_data_status,
            rocksdb=rocksdb,
        )
