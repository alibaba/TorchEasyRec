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
import os
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from queue import Queue
from typing import Callable, Dict, Iterator, List, Optional, Tuple, Type, Union, cast

import torch
from torch import distributed as dist
from torch import nn
from torch.autograd.profiler import record_function
from torchrec.distributed.embedding_types import (
    KJTList,
    ShardedEmbeddingModule,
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
from torchrec.distributed.train_pipeline import (
    PrefetchTrainPipelineSparseDist as _PrefetchTrainPipelineSparseDist,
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
    ShardedModule,
    ShardingEnv,
    ShardingPlan,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

from tzrec.acc import utils as acc_utils
from tzrec.utils.logging_util import logger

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


def _training_loss(
    loss: torch.Tensor, optimizer: torch.optim.Optimizer
) -> torch.Tensor:
    """Apply gradient accumulation and AMP scaling to the loss used by backward."""
    steps = getattr(optimizer, "_gradient_accumulation_steps", 0)
    if steps > 1:
        loss = loss / steps
    scaler = getattr(optimizer, "_grad_scaler", None)
    return scaler.scale(loss) if scaler is not None else loss


def _pipeline_backward(losses: torch.Tensor, optimizer: torch.optim.Optimizer) -> None:
    """Backpropagate the scaled sum of the current batch's losses."""
    with record_function("## backward ##"):
        _training_loss(torch.sum(losses, dim=0), optimizer).backward()


class TrainPipelineBase(_TrainPipelineBase):
    """TorchEasyRec's TrainPipelineBase, make backward support grad scaler."""

    @property
    def input_drained(self) -> bool:
        """Whether the input is exhausted and its last batch has been processed."""
        return self._data_iter_stopped and self._cur_batch is None

    def _backward(self, losses: torch.Tensor) -> None:
        _pipeline_backward(losses, self._optimizer)


class _SparsePipelineInput(_TrainPipelineSparseDist):
    """Share rank-coordinated input exhaustion between sparse training schedules."""

    def _configure_input(self, check_all_workers_data_status: bool) -> None:
        """Configure the input-availability collective and legacy NCCL workaround."""
        self._check_all_workers_data_status = check_all_workers_data_status
        self._sync_at_progress_entry = (
            self._device.type == "cuda"
            and dist.is_initialized()
            and torch.cuda.get_device_capability(self._device)[0] < 7
        )
        if self._sync_at_progress_entry and int(os.environ.get("RANK", 0)) == 0:
            logger.info(
                "TrainPipelineSparseDist: cc<7.0 detected on %s; "
                "enabling per-iter dist.barrier() at progress() entry",
                self._device,
            )

    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """Run one training iter, with optional pre-iter barrier on cc<7.0."""
        if self._sync_at_progress_entry:
            # workaround NCCL deadlock from unconditional next-batch
            # KJT a2a in upstream progress() on Pascal GPUs (cc<7.0).
            dist.barrier()
        return super().progress(dataloader_iter)

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """Read the next batch and optionally align exhaustion across ranks."""
        if dataloader_iter is not self._dataloader_iter:
            self._dataloader_iter = dataloader_iter
            self._dataloader_exhausted = False

        if self._dataloader_exhausted:
            batch = None
        else:
            with record_function("## next_batch ##"):
                batch = next(dataloader_iter, None)

            if self._check_all_workers_data_status:
                # Check if all workers either have or do not have a batch available.
                has_batch = torch.tensor(
                    0 if batch is None else 1, dtype=torch.float, device=self._device
                )
                dist.all_reduce(has_batch, dist.ReduceOp.AVG)
                available_fraction = has_batch.item()
                if available_fraction < 1:
                    # We drop remainder batches on all workers,
                    # if one worker does not have a batch
                    self._dataloader_exhausted = True
                    batch = None
            else:
                if batch is None:
                    self._dataloader_exhausted = True
        return batch

    @property
    def input_drained(self) -> bool:
        """Whether the input is exhausted and its last batch has been processed."""
        return self._dataloader_exhausted and not self.batches


class TrainPipelineSparseDist(_SparsePipelineInput):
    """TorchEasyRec's TrainPipelineSparseDist, make backward support grad scaler."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        context_type: Type[TrainPipelineContext] = TrainPipelineContext,
        # keep for backward compatibility
        pipeline_postproc: bool = False,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        dmp_collection_sync_interval_batches: Optional[int] = 1,
        enqueue_batch_after_forward: bool = False,
        check_all_workers_data_status: bool = False,
    ) -> None:
        super().__init__(
            model,
            optimizer,
            device,
            execute_all_batches,
            apply_jit,
            context_type,
            pipeline_postproc,
            custom_model_fwd,
            dmp_collection_sync_interval_batches,
            enqueue_batch_after_forward,
        )
        self._configure_input(check_all_workers_data_status)

    def _backward(self, losses: torch.Tensor) -> None:
        _pipeline_backward(losses, self._optimizer)


class PrefetchTrainPipelineSparseDist(
    _SparsePipelineInput, _PrefetchTrainPipelineSparseDist
):
    """TorchRec prefetch scheduling with TorchEasyRec loss and input semantics.

    The native loop sums the loss and calls backward directly. Its custom
    forward hook supplies the scaled loss and preserves the original output.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        check_all_workers_data_status: bool = False,
    ) -> None:
        def scaled_forward(batch: Optional[In]) -> Tuple[torch.Tensor, Out]:
            """Scale the loss operand of the native backward."""
            losses, output = model(batch)
            return _training_loss(losses, optimizer), output

        scale_loss = (
            getattr(optimizer, "_grad_scaler", None) is not None
            or getattr(optimizer, "_gradient_accumulation_steps", 0) > 1
        )
        super().__init__(
            model,
            optimizer,
            device,
            pipeline_postproc=False,
            custom_model_fwd=scaled_forward if scale_loss else None,
        )
        self._configure_input(check_all_workers_data_status)
        from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
            SplitTableBatchedEmbeddingBagsCodegen,
        )

        self._split_tables = [
            m
            for collection in model.modules()
            if isinstance(collection, ShardedEmbeddingModule)
            for lookup in collection._lookups
            for m in lookup.modules()
            if isinstance(m, SplitTableBatchedEmbeddingBagsCodegen)
            and m.prefetch_pipeline
        ]

    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """Order prefetch and step-boundary readers on their CUDA streams."""
        stream = torch.cuda.current_stream(self._device)
        # TorchRec passes this stream to the kernel to record tensor lifetimes.
        self._default_stream = stream
        assert self._prefetch_stream is not None
        self._prefetch_stream.wait_stream(stream)
        try:
            return super().progress(dataloader_iter)
        finally:
            stream.wait_stream(self._prefetch_stream)

    @contextmanager
    def pause_for_eval(self) -> Iterator[None]:
        """Keep the next training batch pinned while eval runs its own lookups."""
        attached = self._model_attached
        if attached:
            self.detach()
        with ExitStack() as stack:
            for cache in self._split_tables:
                # FBGEMM forward always pops its FIFO, including under no_grad.
                for name in ("timesteps_prefetched", "lxu_cache_locations_list"):
                    stack.callback(setattr, cache, name, getattr(cache, name))
                    setattr(cache, name, [])
                if cache.lxu_cache_weights.numel():
                    stack.enter_context(
                        cache.register_forward_hook(_release_eval_locks)
                    )
            yield
        if attached:
            self.attach(sparse_dist=False)

    def finish(self) -> None:
        """Release queued lookups and detach the completed training pass."""
        if not self._model_attached and not self.batches:
            return
        from tzrec.utils.dynamicemb_util import has_dynamicemb

        if has_dynamicemb:
            from dynamicemb.batched_dynamicemb_function import (
                refresh_slots_after_rehash,
                release_slot_pins,
            )
            from dynamicemb.dump_load import get_dynamic_emb_module

            for module in get_dynamic_emb_module(self._model):
                while module._prefetch_states:
                    state = module._prefetch_states.popleft()
                    state.record_stream(torch.cuda.current_stream(self._device))
                    if state.slot_indices is not None:
                        owner = state.slot_owner
                        refresh_slots_after_rehash(owner._state, state)
                        release_slot_pins(
                            owner, state.slot_indices, state.unique_table_ids
                        )
                module.prefetch_stream = None
        for cache in self._split_tables:
            for locations in cache.lxu_cache_locations_list:
                torch.ops.fbgemm.lxu_cache_locking_counter_decrement(
                    cache.lxu_cache_locking_counter, locations
                )
            cache.lxu_cache_locations_list.clear()
            cache.timesteps_prefetched.clear()
            cache.prefetch_stream = None
        if self._model_attached:
            self.detach()
        self.reset()


def _release_eval_locks(cache: nn.Module, args: tuple, output: torch.Tensor) -> None:
    """Release only the cache lines just read by an evaluation forward."""
    torch.ops.fbgemm.lxu_cache_locking_counter_decrement(
        cache.lxu_cache_locking_counter, cache.lxu_cache_locations
    )


class PredictPipelineSparseDist(_TrainPipelineSparseDist):
    """TorchEasyRec's PredictPipelineSparseDist, make predict do not hang."""

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        if dataloader_iter is not self._dataloader_iter:
            self._dataloader_iter = dataloader_iter
            self._dataloader_exhausted = False

        if self._dataloader_exhausted:
            batch = None
        else:
            with record_function("## next_batch ##"):
                batch = next(dataloader_iter, None)

            # Check if all workers either have or do not have a batch available.
            has_batch = torch.tensor(
                0 if batch is None else 1, dtype=torch.float, device=self._device
            )
            dist.all_reduce(has_batch, dist.ReduceOp.AVG)
            if batch is None:
                if has_batch.item() > 0:
                    # If some workers still have a batch, create a dummy batch
                    # to avoid potential hang.
                    batch = copy.copy(self.batches[0])
                    batch.dummy = True
                else:
                    self._dataloader_exhausted = True
        return batch


def create_train_pipeline(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    check_all_workers_data_status: bool = False,
) -> Union[TrainPipelineBase, TrainPipelineSparseDist, PrefetchTrainPipelineSparseDist]:
    """Create TrainPipeline.

    Args:
        model (nn.Module): a DMP model.
        optimizer (torch.optim.Optimizer): a KeyedOptimizer.
        check_all_workers_data_status (bool): check data on all workers
            is available or not.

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

    if not has_sparse_module:
        # use TrainPipelineBase when model do not have sparse parameters.
        # pyre-ignore [6]
        return TrainPipelineBase(model, optimizer, model.device)
    elif (
        optimizer is not None
        and isinstance(model, _DistributedModelParallel)
        and model.device.type == "cuda"
        and any(
            table.cache_params is not None and table.cache_params.prefetch_pipeline
            for tables in model.plan.plan.values()
            for table in tables.values()
        )
    ):
        return PrefetchTrainPipelineSparseDist(
            model, optimizer, model.device, check_all_workers_data_status
        )
    else:
        return TrainPipelineSparseDist(
            model,
            # pyre-ignore [6]
            optimizer,
            model.device,
            execute_all_batches=True,
            check_all_workers_data_status=check_all_workers_data_status,
        )
