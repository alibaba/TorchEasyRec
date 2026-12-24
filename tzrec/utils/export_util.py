# Copyright (c) 2025, Alibaba Group;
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
import glob
import json
import multiprocessing as mp
import operator
import os
import re
import shutil
import tempfile
import traceback
from collections import OrderedDict, defaultdict
from collections.abc import Iterable
from queue import Queue
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Set,
    Tuple,
    Union,
    cast,
)
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import distributed as dist
from torch import nn
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._tensor import DTensor
from torch.fx import Interpreter
from torch.fx.node import Target
from torchrec import JaggedTensor, KeyedTensor
from torchrec.distributed.model_parallel import ShardedModule
from torchrec.distributed.train_pipeline.utils import Tracer
from torchrec.inference.modules import quantize_embeddings
from torchrec.modules.embedding_configs import BaseEmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingBagCollectionInterface,
    EmbeddingCollection,
    EmbeddingCollectionInterface,
    get_embedding_names_by_table,
)
from torchrec.modules.mc_modules import MCHManagedCollisionModule
from torchrec.quant.embedding_modules import (
    EmbeddingCollection as QuantEmbeddingCollection,
)
from torchrec.quant.embedding_modules import (
    quant_prep_enable_cache_features_order,
)
from torchrec.sparse import jagged_tensor

from tzrec.acc import aot_utils
from tzrec.acc import utils as acc_utils
from tzrec.acc.aot_utils import export_model_aot, export_unified_model_aot
from tzrec.acc.fx_graph_opt import optimize_fx_graph
from tzrec.acc.trt_utils import export_model_trt
from tzrec.constant import TARGET_REPEAT_INTERLEAVE_KEY, Mode
from tzrec.datasets.data_parser import (
    _infer_tile_size,
    _tile_size,
)
from tzrec.datasets.dataset import (
    create_dataloader,
)
from tzrec.features.feature import (
    BaseFeature,
    InvalidFgInputError,
    create_feature_configs,
    create_fg_json,
    get_hard_search_input_tile_features,
)
from tzrec.models.genrec_model import BaseGenRecModel, GenRecFrontEnd
from tzrec.modules.embedding import _expand_hard_search_input_tile
from tzrec.modules.utils import BaseModule
from tzrec.protos import model_pb2
from tzrec.protos.pipeline_pb2 import EasyRecConfig
from tzrec.utils import checkpoint_util, config_util, env_util, npz_util, quant_util
from tzrec.utils.dist_util import init_process_group
from tzrec.utils.dynamic_embedding_export import (
    get_dynamic_embedding_export,
    get_sharded_dynamic_embedding_export,
    prepare_dynamic_embedding_upload,
    sparse_export_chunk_rows,
)
from tzrec.utils.feature_store_util import FeatureStoreFullUploader
from tzrec.utils.filesystem_util import url_to_fs
from tzrec.utils.fx_util import (
    UNTRACEABLE_MODULES,
    eliminate_dense_dead_code,
    fx_mark_keyed_tensor,
    fx_mark_seq_ec_jt,
    fx_mark_seq_len,
    fx_mark_seq_tensor,
    fx_mark_tensor,
    symbolic_trace,
)
from tzrec.utils.logging_util import logger
from tzrec.utils.runtime import ShardedModelRuntime
from tzrec.utils.state_dict_util import fix_mch_state, init_parameters
from tzrec.utils.zch_util import iter_zch_tables


def _has_dynamicemb_in_pipeline_config(
    pipeline_config: Optional[EasyRecConfig],
) -> bool:
    """Whether any feature in ``pipeline_config`` configures ``dynamicemb``."""
    if pipeline_config is None:
        return False
    for feat_config in pipeline_config.feature_configs:
        feat_type = feat_config.WhichOneof("feature")
        if not feat_type:
            continue
        oneof_feat_config = getattr(feat_config, feat_type)
        if feat_type == "sequence_feature":
            for sub_feat_config in oneof_feat_config.features:
                sub_type = sub_feat_config.WhichOneof("feature")
                if not sub_type:
                    continue
                sub_oneof = getattr(sub_feat_config, sub_type)
                if hasattr(sub_oneof, "dynamicemb") and sub_oneof.HasField(
                    "dynamicemb"
                ):
                    return True
        elif hasattr(oneof_feat_config, "dynamicemb") and oneof_feat_config.HasField(
            "dynamicemb"
        ):
            return True
    return False


def _is_genrec_export(
    pipeline_config: Optional[EasyRecConfig] = None,
    model: Optional[nn.Module] = None,
) -> bool:
    """Return whether export targets a GenRec model or GenRecFrontEnd module."""
    if pipeline_config is not None:
        has_prompt_config = (
            pipeline_config.HasField("prompt_config")
            if hasattr(pipeline_config, "HasField")
            else bool(getattr(pipeline_config, "prompt_config", None))
        )
        model_cfg = getattr(pipeline_config, "model_config", None)
        is_genrec_model = (
            model_cfg is not None
            and hasattr(model_cfg, "WhichOneof")
            and model_cfg.WhichOneof("model") == "genrec_causal_lm_model"
        )
        if has_prompt_config or is_genrec_model:
            return True
    genrec_types = (BaseGenRecModel, GenRecFrontEnd)
    return isinstance(model, genrec_types) or isinstance(
        getattr(model, "model", None), genrec_types
    )


def _has_candidate_non_user_features(
    features: Optional[List[BaseFeature]],
) -> Optional[bool]:
    """Return whether non-stub features include any candidate non-user feature."""
    if isinstance(features, (str, bytes)) or not isinstance(features, Iterable):
        return None
    non_stub = [f for f in features if not getattr(f, "stub_type", False)]
    if not non_stub:
        return None
    for feat in non_stub:
        try:
            if not feat.is_user_feat:
                return True
        except InvalidFgInputError:
            return True
    return False


def _should_disable_input_tile(
    root: Optional[nn.Module] = None,
    features: Optional[List[BaseFeature]] = None,
    pipeline_config: Optional[EasyRecConfig] = None,
) -> bool:
    """Return whether user-item tiling must stay disabled for export."""
    if _is_genrec_export(pipeline_config=pipeline_config, model=root):
        return True
    return _has_candidate_non_user_features(features) is False


_EXPORT_SPARSE_FS_MODE_ERR = (
    "export_sparse_to_feature_store requires "
    "USE_DISTRIBUTED_EMBEDDING=1 and a non-RTP export"
)


def ensure_input_tile_for_distributed_embedding(
    pipeline_config: Optional[EasyRecConfig] = None,
    model: Optional[nn.Module] = None,
    features: Optional[List[BaseFeature]] = None,
    use_distributed_embedding: Optional[bool] = None,
    input_tile: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """Resolve distributed embedding and INPUT_TILE flags without mutating env.

    When ``pipeline_config`` contains any feature configured with ``dynamicemb``
    (or enables ``export_config.export_sparse_to_feature_store``) and RTP export
    is not active, automatically resolves ``use_distributed_embedding=True``.
    For ``BaseGenRecModel`` / ``GenRecFrontEnd``, explicit ``INPUT_TILE=2/3`` is
    rejected and ``"0"`` is returned so serving sets ``is_input_tile_ = false``.
    Models or towers that have non-stub features and lack candidate non-user
    features (e.g. a ``MatchModel`` user tower) also resolve ``"0"`` under
    distributed embedding instead of forcing ``"3"``.

    Args:
        pipeline_config: Optional pipeline config to inspect for ``dynamicemb``
            and model type.
        model: Optional model or tower wrapper being exported.
        features: Optional feature list for detecting pure user-only models.
        use_distributed_embedding: Optional explicit distributed-embedding
            override.
        input_tile: Optional explicit ``INPUT_TILE`` override.

    Returns:
        Tuple of ``(resolved_use_distributed_embedding, resolved_input_tile)``.

    Raises:
        ValueError: If a GenRec export receives explicit ``INPUT_TILE=2`` or
            ``"3"``, or if ``export_sparse_to_feature_store`` is enabled with
            RTP export or explicit ``USE_DISTRIBUTED_EMBEDDING=0``.
    """
    use_rtp = env_util.use_rtp()
    if use_distributed_embedding is None:
        raw_dist_emb = os.environ.get("USE_DISTRIBUTED_EMBEDDING")
        resolved_dist_emb = acc_utils.use_distributed_embedding()
    else:
        raw_dist_emb = "1" if use_distributed_embedding else "0"
        resolved_dist_emb = use_distributed_embedding

    if (
        pipeline_config is not None
        and pipeline_config.export_config.export_sparse_to_feature_store
    ):
        if use_rtp or (raw_dist_emb is not None and not resolved_dist_emb):
            raise ValueError(_EXPORT_SPARSE_FS_MODE_ERR)
        if not resolved_dist_emb:
            logger.info(
                "export_sparse_to_feature_store is enabled; "
                "automatically enabling USE_DISTRIBUTED_EMBEDDING=1."
            )
            resolved_dist_emb = True

    if (
        not resolved_dist_emb
        and _has_dynamicemb_in_pipeline_config(pipeline_config)
        and not use_rtp
    ):
        if raw_dist_emb is None:
            logger.info(
                "Detected dynamicemb feature in pipeline_config; "
                "automatically enabling USE_DISTRIBUTED_EMBEDDING=1."
            )
        else:
            logger.warning(
                "dynamicemb requires USE_DISTRIBUTED_EMBEDDING=1, "
                f"got USE_DISTRIBUTED_EMBEDDING={raw_dist_emb}. "
                "Overriding to 1."
            )
        resolved_dist_emb = True

    resolved_input_tile = (
        acc_utils.get_input_tile() if input_tile is None else input_tile
    )
    if pipeline_config is not None and pipeline_config.model_config.WhichOneof(
        "model"
    ) in ("dlrm_hstu", "ultra_hstu"):
        return resolved_dist_emb, "0"
    if _is_genrec_export(pipeline_config=pipeline_config, model=model):
        if resolved_input_tile and resolved_input_tile[0] in ("2", "3"):
            raise ValueError(
                f"BaseGenRecModel / GenRecFrontEnd export does not support "
                f"INPUT_TILE={resolved_input_tile}; unset INPUT_TILE or set "
                "INPUT_TILE=0."
            )
        return resolved_dist_emb, "0"

    if features is None and model is not None:
        features = cast(Optional[List[BaseFeature]], getattr(model, "features", None))
    has_candidate = _has_candidate_non_user_features(features)

    if not resolved_dist_emb:
        return False, resolved_input_tile

    if has_candidate is False:
        if resolved_input_tile and resolved_input_tile[0] in ("2", "3"):
            logger.warning(
                "Distributed embedding export disables INPUT_TILE=%s for "
                "model/tower without candidate non-user features; overriding "
                "to 0.",
                resolved_input_tile,
            )
        return True, "0"

    # Distributed embedding export defaults/forces INPUT_TILE=3 when candidate
    # features are present (or unknown).
    if resolved_input_tile is None:
        resolved_input_tile = "3"
    elif resolved_input_tile != "3":
        logger.warning(
            "USE_DISTRIBUTED_EMBEDDING=1 requires INPUT_TILE=3, "
            f"got INPUT_TILE={resolved_input_tile}. Overriding to 3."
        )
        resolved_input_tile = "3"
    return True, resolved_input_tile


def _dedup_key_files_by_realpath(key_files: List[str]) -> List[str]:
    """Keep one dynamicemb key shard path for each physical file.

    Normal training checkpoints do not create INPUT_TILE user-side dynamicemb
    aliases, but externally staged checkpoints may contain symlinked or aliased
    table directories. Since export discovers dynamicemb shards by globbing the
    checkpoint directory, loading the same physical shard twice would duplicate
    its keys and values in the exported dynamic embedding data.
    """
    seen_real: Set[str] = set()
    deduped_key_files = []
    for key_file in key_files:
        real = os.path.realpath(key_file)
        if real in seen_real:
            continue
        seen_real.add(real)
        deduped_key_files.append(key_file)
    return deduped_key_files


def export_model(
    pipeline_config: EasyRecConfig,
    model: BaseModule,
    checkpoint_path: Optional[str],
    save_dir: str,
    assets: Optional[List[str]] = None,
    additional_export_config: Optional[Dict[str, Union[bool, str]]] = None,
    data_input_path: Optional[str] = None,
    use_distributed_embedding: Optional[bool] = None,
    input_tile: Optional[str] = None,
) -> None:
    """Export an EasyRec model, or a sub-module of a model in PipelineConfig.

    If ``pipeline_config`` configures any ``dynamicemb`` feature and RTP export
    is not active, distributed embedding export is automatically enabled via
    ``ensure_input_tile_for_distributed_embedding``.

    Args:
        pipeline_config: Full pipeline configuration.
        model: Inference-wrapped model or sub-module to export.
        checkpoint_path: Optional checkpoint directory to restore from.
        save_dir: Local or remote output directory for exported artifacts.
        assets: Optional extra asset file paths to copy into ``save_dir``.
        additional_export_config: Optional extra key/value pairs written into
            ``model_acc.json``.
        data_input_path: Optional override for the predict-mode dataloader input
            path; falls back to ``pipeline_config.train_input_path`` when None.
        use_distributed_embedding: Optional explicit distributed-embedding
            override.
        input_tile: Optional explicit ``INPUT_TILE`` override.

    Raises:
        ValueError: If ``dlrm_hstu``/``ultra_hstu`` is missing ``cand_seq_pk``,
            if ``export_config.dynamic_embedding`` is configured with RTP export
            or without distributed embedding, or if GenRec receives
            ``INPUT_TILE=2/3``.
    """
    model_type = pipeline_config.model_config.WhichOneof("model")
    if model_type in ("dlrm_hstu", "ultra_hstu") and (
        not additional_export_config or "cand_seq_pk" not in additional_export_config
    ):
        raise ValueError(
            "additional_export_config must contain cand_seq_pk when exporting "
            f"{model_type}."
        )

    use_rtp = env_util.use_rtp()
    use_dist_embedding, resolved_input_tile = (
        ensure_input_tile_for_distributed_embedding(
            pipeline_config,
            model=model,
            features=cast(
                Optional[List[BaseFeature]], getattr(model, "features", None)
            ),
            use_distributed_embedding=use_distributed_embedding,
            input_tile=input_tile,
        )
    )
    if pipeline_config.export_config.HasField("dynamic_embedding"):
        if use_rtp or not use_dist_embedding:
            raise ValueError(
                "dynamic_embedding requires "
                "USE_DISTRIBUTED_EMBEDDING=1 and a non-RTP export"
            )
    if use_rtp:
        impl = export_rtp_model
    elif use_dist_embedding:
        impl = export_distributed_embedding
    else:
        impl = export_model_normal
    fs, local_path = url_to_fs(save_dir)
    use_local_cache_dir = False
    config_asset_dir: Optional[str] = None
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    is_local_rank_zero = int(os.environ.get("LOCAL_RANK", 0)) == 0
    if fs is not None:
        # scripted model and safetensors use io in cpp,
        # so that we can not use fsspec to patch cpp io operations.
        cache_root = os.environ.get("LOCAL_CACHE_DIR")
        # NOTE: keep asset_dir at cache_root/local_path so predict() flat
        # downloads into LOCAL_CACHE_DIR can locate feature assets.
        config_asset_dir = cache_root or local_path
        if cache_root:
            os.makedirs(cache_root, exist_ok=True)
        if use_rtp:
            local_path = os.path.join(
                cache_root or tempfile.gettempdir(), f"tzrec_rtp_export_{os.getppid()}"
            )
            if is_local_rank_zero:
                # Clear stale shards from a prior failed run under the same ppid.
                shutil.rmtree(local_path, ignore_errors=True)
                os.makedirs(local_path, exist_ok=True)
            if dist.is_initialized():
                dist.barrier()
        else:
            local_path = tempfile.mkdtemp(
                dir=cache_root or None, prefix="tzrec_export_"
            )
        use_local_cache_dir = True

    with acc_utils.export_env_scope(
        use_distributed_embedding=use_dist_embedding,
        input_tile=resolved_input_tile,
    ):
        try:
            impl(
                pipeline_config=pipeline_config,
                model=model,
                checkpoint_path=checkpoint_path,
                save_dir=local_path,
                assets=assets,
                use_local_cache_dir=use_local_cache_dir,
                additional_export_config=additional_export_config,
                data_input_path=data_input_path,
                config_asset_dir=config_asset_dir,
            )
            if use_local_cache_dir:
                if use_rtp and dist.is_initialized():
                    dist.barrier()
                upload_err: Optional[BaseException] = None
                if is_local_rank_zero and (use_rtp or is_rank_zero):
                    try:
                        logger.info(f"uploading {local_path} to {save_dir}.")
                        fs.upload(
                            local_path,
                            save_dir,
                            recursive=True,
                            file_thread_num=os.cpu_count(),
                        )
                        logger.info(f"finish upload {local_path} to {save_dir}.")
                    except BaseException as exc:
                        upload_err = exc
                if use_rtp and dist.is_initialized():
                    dist.barrier()
                if upload_err is not None:
                    raise upload_err
        finally:
            if use_local_cache_dir and (not use_rtp or is_local_rank_zero):
                shutil.rmtree(local_path, ignore_errors=True)


def _move_quantized_modules_to_device(model: nn.Module, device: torch.device) -> None:
    """Move quantized fbgemm modules to device after CPU quantization.

    torchrec stores fbgemm IntNBitTableBatchedEmbeddingBagsCodegen in a
    plain list (_emb_modules), not nn.ModuleList, so model.cuda() skips
    them. Use fbgemm's move_to_device_with_cache() which properly handles
    weight migration, placement metadata, row alignment, and buffer views.

    Must use cache_load_factor=1.0 to place weights in device HBM
    (EmbeddingLocation.DEVICE). The default 0.0 places weights in UVM
    (MANAGED) which is incompatible with the inference forward path.
    """
    from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
        IntNBitTableBatchedEmbeddingBagsCodegen,
    )

    for m in model.modules():
        if not hasattr(m, "_emb_modules"):
            continue
        for emb in cast(List[nn.Module], m._emb_modules):
            if (
                isinstance(emb, IntNBitTableBatchedEmbeddingBagsCodegen)
                and emb.current_device != device
            ):
                emb.move_to_device_with_cache(device, 1.0)


def export_model_normal(
    pipeline_config: EasyRecConfig,
    model: BaseModule,
    checkpoint_path: Optional[str],
    save_dir: str,
    assets: Optional[List[str]] = None,
    additional_export_config: Optional[Dict[str, Union[bool, str]]] = None,
    data_input_path: Optional[str] = None,
    use_local_cache_dir: bool = False,
    config_asset_dir: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Export an EasyRec model on a single rank.

    Args:
        pipeline_config: Full pipeline configuration.
        model: Inference-wrapped model or module to export.
        checkpoint_path: Checkpoint directory to restore from.
        save_dir: Local directory (or remote cache staging directory) for
            exported artifacts.
        assets: Optional extra asset file paths to copy into ``save_dir``.
        additional_export_config: Optional extra key/value pairs written into
            ``model_acc.json``.
        data_input_path: Optional warm-up dataloader input path override.
        use_local_cache_dir: Unused for non-RTP local exports; accepted for
            shared exporter dispatch signature compatibility.
        config_asset_dir: Optional final asset directory written into exported
            ``pipeline.config`` feature configs when ``save_dir`` is a temporary
            remote-upload cache directory.
        **kwargs: Ignored extra keyword arguments for dispatcher compatibility.
    """
    del use_local_cache_dir, kwargs
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    if not is_rank_zero:
        logger.warning("Only first rank will be used for export now.")
        return

    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=0, world_size=1)

    # make dataparser to get user feats before create model
    data_config = copy.deepcopy(pipeline_config.data_config)
    features = cast(List[BaseFeature], model.features)
    if acc_utils.is_cuda_export():
        # export batch_size too large may OOM in compile phase
        max_batch_size = acc_utils.get_max_export_batch_size()
        inference_batch_size = config_util.get_inference_batch_size(data_config)
        inference_batch_size = min(inference_batch_size, max_batch_size)
        config_util.set_inference_batch_size(data_config, inference_batch_size)
        logger.info("using new batch_size: %s in export", inference_batch_size)
    data_config.num_workers = 1
    input_path = data_input_path or pipeline_config.train_input_path
    with acc_utils.export_env_scope(world_size=1, rank=0):
        dataloader = create_dataloader(
            data_config,
            features,
            input_path,
            mode=Mode.PREDICT,
        )

    if not checkpoint_path:
        raise ValueError("checkpoint path should be specified.")

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    init_parameters(model, torch.device("cpu"))
    checkpoint_util.restore_model(
        checkpoint_path,
        model,
        use_dense_ema=config_util.use_dense_ema(
            pipeline_config.export_config,
            pipeline_config.train_config,
        ),
    )
    # for mc modules, fix output_segments_tensor is a meta tensor.
    fix_mch_state(model)

    batch = next(dataloader.get_iterator())  # pyre-ignore[16]

    # Quantize on CPU before moving to CUDA. The fbgemm CUDA kernel
    # for nbit quantization uses int32 pointer arithmetic which
    # overflows for large embedding tables. The CPU kernel uses
    # int64 and is safe for any table size.
    if acc_utils.is_quant() or acc_utils.is_ec_quant():
        logger.info("quantize embeddings...")
        additional_qconfig_spec_keys = []
        additional_mapping = {}
        cache_order_types = [EmbeddingBagCollection]
        if acc_utils.is_ec_quant():
            additional_qconfig_spec_keys.append(EmbeddingCollection)
            additional_mapping[EmbeddingCollection] = QuantEmbeddingCollection
            cache_order_types.append(EmbeddingCollection)
        # Cache the feature-permute order as an on-device buffer instead of
        # rebuilding `torch.tensor(order, device=cuda)` (a blocking H2D copy)
        # on every forward. Must run before quantize_embeddings so the quant
        # modules pick it up via `from_float`.
        quant_prep_enable_cache_features_order(model, cache_order_types)
        quantize_embeddings(
            model,
            dtype=acc_utils.quant_dtype(),
            inplace=True,
            additional_qconfig_spec_keys=additional_qconfig_spec_keys,
            additional_mapping=additional_mapping,
        )
        logger.info("finish quantize embeddings...")

    if acc_utils.is_cuda_export():
        _move_quantized_modules_to_device(model, torch.device("cuda:0"))
        model = model.cuda()

    model.eval()

    data = batch.to_dict(sparse_dtype=torch.int64)
    mixed_precision = acc_utils.mixed_precision_for_export(pipeline_config)
    autocast_dtype = acc_utils.mixed_precision_to_dtype(mixed_precision)
    if acc_utils.is_trt() or acc_utils.is_aot():
        data = OrderedDict(sorted(data.items()))
        # no_grad: avoid retaining activations that OOM AOTI autotune.
        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type="cuda",
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ),
        ):
            result = model(data, "cuda:0")
        result_info = {k: (v.size(), v.dtype) for k, v in result.items()}
        logger.info(f"Model Outputs: {result_info}")
        del result
        torch.cuda.empty_cache()
        if acc_utils.is_trt():
            sparse, dense, meta_info = split_model(data, model, save_dir)
            export_model_trt(
                sparse,
                dense,
                data,
                save_dir,
                mixed_precision=mixed_precision,
            )
        elif acc_utils.is_unified_aot():
            export_unified_model_aot(
                model, data, save_dir, mixed_precision=mixed_precision
            )
        else:
            sparse, dense, meta_info = split_model(data, model, save_dir)
            export_model_aot(
                sparse,
                dense,
                data,
                meta_info,
                save_dir,
                mixed_precision=mixed_precision,
            )
    else:
        result = model(data)
        result_info = {k: (v.size(), v.dtype) for k, v in result.items()}
        logger.info(f"Model Outputs: {result_info}")

        gm = symbolic_trace(model)
        with open(os.path.join(save_dir, "gm.code"), "w") as f:
            f.write(gm.code)

        user_input_keys, item_input_keys = _collect_normal_export_tile_input_keys(
            features
        )
        opt_gm = optimize_fx_graph(
            gm,
            emit_jit_anchors=True,
            user_input_keys=user_input_keys,
            item_input_keys=item_input_keys,
        )
        with open(os.path.join(save_dir, "gm_opt.code"), "w") as f:
            f.write(opt_gm.code)

        scripted_model = torch.jit.script(opt_gm)
        scripted_model.save(os.path.join(save_dir, "scripted_model.pt"))

    _write_export_metadata(
        pipeline_config,
        features,
        save_dir,
        assets,
        additional_export_config,
        config_asset_dir=config_asset_dir,
    )


def _rewrite_feature_asset_dir(
    feature_configs: List[Any], old_dir: str, new_dir: str
) -> None:
    """Point staged asset_dir fields on exported feature configs to new_dir."""
    for fc in feature_configs:
        kind = fc.WhichOneof("feature")
        if not kind:
            continue
        sub = getattr(fc, kind)
        if kind == "sequence_feature":
            _rewrite_feature_asset_dir(list(sub.features), old_dir, new_dir)
            continue
        if (
            "asset_dir" in sub.DESCRIPTOR.fields_by_name
            and sub.HasField("asset_dir")
            and sub.asset_dir == old_dir
        ):
            sub.asset_dir = new_dir


def _write_export_metadata(
    pipeline_config: EasyRecConfig,
    features: List[BaseFeature],
    save_dir: str,
    assets: Optional[List[str]],
    additional_export_config: Optional[Dict[str, Union[bool, str]]],
    config_asset_dir: Optional[str] = None,
) -> None:
    """Write serving metadata and assets without mutating the training config."""
    feature_configs = create_feature_configs(features, asset_dir=save_dir)
    if config_asset_dir and config_asset_dir != save_dir:
        _rewrite_feature_asset_dir(feature_configs, save_dir, config_asset_dir)
    export_config = copy.deepcopy(pipeline_config)
    export_config.ClearField("feature_configs")
    export_config.feature_configs.extend(feature_configs)
    config_util.save_message(export_config, os.path.join(save_dir, "pipeline.config"))
    hard_search_input_tile_features = get_hard_search_input_tile_features(features)
    hard_search_input_tile_features = {
        feature.grouped_sequence_prefix
        + node["feature_name"]: hard_search_input_tile_features[feature.name]
        for feature in features
        if feature.name in hard_search_input_tile_features
        for node in feature.fg_json()
    }
    acc_config = acc_utils.export_acc_config(
        additional_export_config=additional_export_config,
        hard_search_input_tile_features=hard_search_input_tile_features,
    )
    passthrough = [f.name for f in features if f.is_passthrough and not f.stub_type]
    if passthrough:
        # Processor uses one sparse input dtype, even with custom export settings.
        acc_config["SPARSE_INT64"] = "1"
        acc_config["direct_input_features"] = passthrough
    with open(os.path.join(save_dir, "model_acc.json"), "w") as output:
        json.dump(acc_config, output, indent=4)
    has_fg_asset = False
    for asset in assets or []:
        has_fg_asset = has_fg_asset or asset.endswith("fg.json")
        shutil.copy(asset, save_dir)
    if not has_fg_asset:
        logger.info("saving fg json...")
        with open(os.path.join(save_dir, "fg.json"), "w") as output:
            json.dump(create_fg_json(features, asset_dir=save_dir), output, indent=4)


def _prepare_single_rank_distributed_embedding_export() -> bool:
    """Return whether distributed-embedding export should run on this rank."""
    if int(os.environ.get("RANK", 0)) != 0:
        logger.warning(
            "Only first rank will be used for distributed embedding export now."
        )
        return False
    return True


def _get_sharded_leaf_module_names(model: torch.nn.Module) -> List[str]:
    """Get ShardedModule as leaf modules."""

    def _get_leaf_module_names_helper(
        model: torch.nn.Module,
        path: str,
        leaf_module_names: Set[str],
    ) -> None:
        if isinstance(model, ShardedModule):
            leaf_module_names.add(path)
        else:
            for name, child in model.named_children():
                _get_leaf_module_names_helper(
                    child,
                    name if path == "" else path + "." + name,
                    leaf_module_names,
                )

    leaf_module_names: Set[str] = set()
    _get_leaf_module_names_helper(
        model,
        "",
        leaf_module_names,
    )
    return list(leaf_module_names)


def _get_untraceable_leaf_module_names(model: torch.nn.Module) -> List[str]:
    """Paths of the modules FX cannot trace, for a tracer that matches by path."""
    return [
        path
        for path, module in model.named_modules()
        if type(module).__name__ in UNTRACEABLE_MODULES
    ]


def _get_dense_embedding_leaf_module_names(model: torch.nn.Module) -> List[str]:
    """Get dense-embedding modules to keep as FX leaf modules during export.

    ``AutoDisEmbedding`` / ``MLPEmbedding`` override ``state_dict`` /
    ``_load_from_state_dict`` with split per-feature names. Tracing them as
    leaves keeps the class so ``reset_parameters`` and the custom restore run
    after the graph is flattened; otherwise their params stay uninitialized.
    """
    from tzrec.modules.dense_embedding_collection import (
        AutoDisEmbedding,
        MLPEmbedding,
    )

    names = []
    for path, module in model.named_modules():
        if isinstance(module, (AutoDisEmbedding, MLPEmbedding)):
            names.append(path)
    return names


def _get_sparse_embedding_leaf_module_names(model: torch.nn.Module) -> List[str]:
    """Get sparse embedding modules to keep as FX leaf modules during export."""
    names = []
    for path, module in model.named_modules():
        if isinstance(
            module,
            (EmbeddingBagCollectionInterface, EmbeddingCollectionInterface),
        ):
            names.append(path)
    return names


def _resolve_keyed_tensor_source_module(
    model: torch.nn.Module, node: Any
) -> Optional[torch.nn.Module]:
    """Resolve the module producing a KeyedTensor FX node."""
    if getattr(node, "op", None) == "call_module":
        return model.get_submodule(node.target)
    if getattr(node, "op", None) == "call_function":
        if node.target == operator.getitem:
            return _resolve_keyed_tensor_source_module(model, node.args[0])
        if node.target == KeyedTensor:
            for attr_name in ("keys", "length_per_key", "values"):
                attr_node = node.kwargs.get(attr_name)
                source_module = _resolve_keyed_tensor_source_module(model, attr_node)
                if source_module is not None:
                    return source_module
    if getattr(node, "op", None) == "call_method" and node.target in (
        "keys",
        "length_per_key",
        "values",
        "tile",
    ):
        return _resolve_keyed_tensor_source_module(model, node.args[0])
    return None


def _get_embedding_bag_configs(module: torch.nn.Module) -> Optional[List[Any]]:
    """Get EmbeddingBag configs from EBC or MC_EBC modules by duck typing.

    Handles unsharded and sharded modules: torchrec's
    ``ShardedEmbeddingBagCollection`` keeps the original-order configs only in
    the private ``_embedding_bag_configs`` attribute, and (sharded) MC-EBC
    modules nest their embedding module under ``_embedding_module``.
    """
    if hasattr(module, "embedding_bag_configs"):
        return list(module.embedding_bag_configs())
    configs = getattr(module, "_embedding_bag_configs", None)
    if configs is not None:
        return list(configs)
    inner = getattr(module, "_embedding_module", None)
    if inner is not None:
        return _get_embedding_bag_configs(inner)
    return None


def _infer_keyed_tensor_attrs_from_module(
    module: torch.nn.Module,
) -> Optional[Tuple[List[str], List[int]]]:
    """Infer KeyedTensor keys/length_per_key from embedding module configs.

    Derives attrs exactly as torchrec's ``EmbeddingBagCollection`` does: one
    key per feature name (shared features get an ``@table`` suffix) with one
    ``length_per_key`` entry per key, so the reconstructed KeyedTensor matches
    the module's runtime output and ``regroup_as_dict`` group names.
    """
    configs = _get_embedding_bag_configs(module)
    if configs is None:
        return None

    keys = []
    length_per_key = []
    for config, embedding_names in zip(configs, get_embedding_names_by_table(configs)):
        keys.extend(embedding_names)
        length_per_key.extend([config.embedding_dim] * len(embedding_names))
    return keys, length_per_key


def _classify_serving_batch_node(
    key: str,
    feat_by_name: Dict[str, BaseFeature],
    hsk_feats: Set[str],
) -> Optional[str]:
    """Classify a serving placeholder key as 'item', 'user', or None."""
    if key.endswith("__ebc") or key.endswith("__mc_ebc"):
        return "item"
    if acc_utils.is_input_tile_user_keyed_tensor(key):
        return "user"
    if key.endswith("__lengths"):
        raw_name = key[: -len("__lengths")].split("@", 1)[0]
        if raw_name in hsk_feats:
            return None
        feat = feat_by_name.get(raw_name)
        if feat is not None and feat.is_user_feat:
            return "user"
        return "item"
    if key.endswith("__inverse_indices"):
        seq_name = key[: -len("__inverse_indices")]
        return "item" if seq_name else None
    if key.endswith(".values"):
        feat_name = key[: -len(".values")]
        if feat_name in hsk_feats:
            return None
        feat = feat_by_name.get(feat_name)
        if feat is not None and not feat.is_sparse and not feat.is_sequence:
            return "user" if feat.is_user_feat else "item"
        return None
    if key.endswith(".lengths"):
        feat_name = key[: -len(".lengths")]
        if feat_name in hsk_feats:
            return None
        feat = feat_by_name.get(feat_name)
        if feat is None:
            return None
        if not feat.is_sparse:
            if feat.is_sequence:
                return "user" if feat.is_user_feat else "item"
            return None
        if feat.is_passthrough or (feat.is_sequence and feat.value_dim != 1):
            return "user" if feat.is_user_feat else "item"
        return None
    return None


def _rewrite_tile_size_nodes(
    graph: torch.fx.Graph,
    root: torch.nn.Module,
    input_node: torch.fx.Node,
    features: List[BaseFeature],
    hsk_feats: Set[str],
    disable_input_tile: bool = False,
) -> None:
    """Replace remaining _tile_size / _infer_tile_size calls cleanly."""
    tile_nodes = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in (_tile_size, _infer_tile_size)
    ]
    if not tile_nodes:
        return
    if disable_input_tile or _should_disable_input_tile(root=root, features=features):
        for tile_node in tile_nodes:
            tile_node.replace_all_uses_with(1)
        return

    feat_by_name = {f.name: f for f in features}
    item_t: Optional[torch.fx.Node] = None
    user_t: Optional[torch.fx.Node] = None
    for node in graph.nodes:
        if (
            node.op == "call_function"
            and node.target == operator.getitem
            and len(node.args) == 2
            and node.args[0] is input_node
            and isinstance(node.args[1], str)
            and len(node.users) > 0
        ):
            side = _classify_serving_batch_node(node.args[1], feat_by_name, hsk_feats)
            if side == "item" and item_t is None:
                item_t = node
            elif side == "user" and user_t is None:
                user_t = node
        if item_t is not None and user_t is not None:
            break

    last_placeholder = [n for n in graph.nodes if n.op == "placeholder"][-1]
    if item_t is not None and user_t is not None:
        # Place item_t, user_t and _infer_tile_size right after placeholders so
        # the unified tile factor dominates all consumers in topological order.
        last_placeholder.append(item_t)
        item_t.append(user_t)
        with graph.inserting_after(user_t):
            unified_tile_node = graph.call_function(
                _infer_tile_size, args=(item_t, user_t)
            )
    else:
        if acc_utils.is_input_tile_3_online():
            missing_side = "item" if item_t is None else "user"
            raise ValueError(
                "INPUT_TILE_3_ONLINE=1 requires both user and item inputs in "
                f"the dense graph to infer a dynamic tile factor, but no "
                f"{missing_side} input remained."
            )
        with graph.inserting_after(last_placeholder):
            batch_size_node = graph.call_function(
                operator.getitem, args=(input_node, "batch_size")
            )
        with graph.inserting_after(batch_size_node):
            unified_tile_node = graph.call_function(_tile_size, args=(batch_size_node,))

    # Keep wrapped tile helpers opaque across downstream symbolic_trace(gm).
    unified_tile_node.meta["is_wrapped"] = True
    for tile_node in tile_nodes:
        tile_node.replace_all_uses_with(unified_tile_node)


def _verify_no_raw_sparse_keys(
    graph: torch.fx.Graph,
    root: torch.nn.Module,
    input_node: torch.fx.Node,
    features: List[BaseFeature],
    ec_weights: Optional[Set[str]] = None,
) -> None:
    """Ensure raw sparse keys are eliminated from non-GenRec dense graphs."""
    if any(
        type(mod).__name__ in ("PromptAssembler", "HoleKeyBuilder")
        for mod in root.modules()
    ):
        return
    disallowed: Set[str] = set()
    for feat in features:
        if not feat.is_sparse or feat.is_passthrough or feat.stub_type:
            continue
        disallowed.add(f"{feat.name}.values")
        if not ec_weights or feat.name not in ec_weights:
            disallowed.add(f"{feat.name}.weights")
        if not (feat.is_sequence and feat.value_dim != 1):
            disallowed.add(f"{feat.name}.lengths")
    if not disallowed:
        return

    leftover = sorted(
        {
            cast(str, node.args[1])
            for node in graph.nodes
            if (
                node.op == "call_function"
                and node.target == operator.getitem
                and len(node.args) == 2
                and node.args[0] is input_node
                and isinstance(node.args[1], str)
                and len(node.users) > 0
                and node.args[1] in disallowed
            )
        }
    )
    if leftover:
        raise RuntimeError(
            "Unexpected raw sparse keys remain in dense serving graph: "
            + ", ".join(leftover)
        )


def _rewrite_dense_serving_graph(
    full_graph: torch.fx.Graph,
    root: torch.nn.Module,
    sparse_attrs: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.fx.GraphModule, Dict[str, Any]]:
    """Rewrite a traced full graph into the serving-style dense graph module.

    Replaces every fx-marked sparse KeyedTensor / sequence JaggedTensor with a
    reconstruction from serving-fed input placeholders using the provided
    keys/length_per_key attrs, prunes the now-unused embedding parameters, and
    freshly initializes the module on ``device``; the caller loads the real
    weights. Shared by the distributed-embedding export and the CPU dense
    export so their dense graphs and dense_meta cannot drift apart.

    Args:
        full_graph: pre-surgery traced graph; deep-copied, not modified.
        root: module owning the traced submodules and parameters.
        sparse_attrs: ``<name>__keys`` / ``<name>__length_per_key`` attrs to
            bake into the reconstructed KeyedTensor per marked name.
        device: device the rewritten graph module lives on.

    Returns:
        Tuple of (gm, dense_graph_config): the rewritten dense graph module
        and the dense_meta config mapping placeholder names to serving
        embedding names.
    """
    graph = copy.deepcopy(full_graph)
    output_keys = []
    output_values = []
    dense_graph_config = defaultdict()
    for node in graph.nodes:
        if node.op == "output":
            for k, v in sorted(node.args[0].items()):
                if k == TARGET_REPEAT_INTERLEAVE_KEY:
                    continue
                output_keys.append(k)
                output_values.append(v)
            graph.erase_node(node)
    input_node = next(node for node in graph.nodes if node.op == "placeholder")

    features = cast(List[BaseFeature], getattr(root, "features", []) or [])
    disable_input_tile = _should_disable_input_tile(root=root, features=features)
    dense_graph_config["sequence__ec"] = []
    ec_weights: Set[str] = set()
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target == fx_mark_keyed_tensor:
            name = cast(str, node.args[0])
            if node.kwargs.get("is_dense", False):
                continue
            node_kt = node.args[1]
            with graph.inserting_before(node_kt):
                getitem_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                values_node = getitem_node
                if not disable_input_tile and acc_utils.is_input_tile_user_keyed_tensor(
                    name
                ):
                    batch_size_node = graph.call_function(
                        operator.getitem, args=(input_node, "batch_size")
                    )
                    tile_size_node = graph.call_function(
                        _tile_size, args=(batch_size_node,)
                    )
                    # Keep _tile_size opaque when finalize_dense_export re-traces gm.
                    tile_size_node.meta["is_wrapped"] = True
                    values_node = graph.call_method(
                        "tile", args=(getitem_node, tile_size_node, 1)
                    )
                new_node = graph.call_function(
                    KeyedTensor,
                    kwargs={
                        "keys": sparse_attrs[name + "__keys"],
                        "length_per_key": sparse_attrs[name + "__length_per_key"],
                        "values": values_node,
                    },
                )
                dense_graph_config[name] = [
                    k + "__ebc" for k in cast(List[str], new_node.kwargs["keys"])
                ]
                node_kt.replace_all_uses_with(new_node)
        elif node.op == "call_function" and node.target == fx_mark_seq_ec_jt:
            name = node.args[0]
            node_jt = node.args[1]
            with graph.inserting_before(node_jt):
                getitem_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                getitem_lengths = graph.call_function(
                    operator.getitem, args=(input_node, name + "__lengths")
                )
                new_node = graph.call_function(
                    JaggedTensor,
                    kwargs={"values": getitem_node, "lengths": getitem_lengths},
                )
            node_jt.replace_all_uses_with(new_node)
            if len(node.args) > 2:
                # Read weights directly so the dense graph can drop the raw ID KJT.
                node_weights = node.args[2]
                raw_name = name.split("@", 1)[0]
                ec_weights.add(raw_name)
                with graph.inserting_before(node_weights):
                    getitem_weights = graph.call_function(
                        operator.getitem, args=(input_node, raw_name + ".weights")
                    )
                node_weights.replace_all_uses_with(getitem_weights)
            emb_name = name + "__ec"
            dense_graph_config["sequence__ec"].append(emb_name)
            dense_graph_config["sequence__ec"].append(name + "__lengths")
        elif (
            node.op == "call_function" and node.target == _expand_hard_search_input_tile
        ):
            blocks = (
                node.args[1] if len(node.args) > 1 else node.kwargs.get("blocks", [])
            )
            if not blocks:
                node.replace_all_uses_with(node.args[0])
            else:
                required_keys = {block[2] for block in blocks if block[2]}
                if len(node.args) > 2 and isinstance(node.args[2], dict):
                    new_args = list(node.args)
                    new_args[2] = {
                        k: v for k, v in node.args[2].items() if k in required_keys
                    }
                    node.args = tuple(new_args)
                elif isinstance(node.kwargs.get("additional_infos"), dict):
                    new_kwargs = dict(node.kwargs)
                    new_kwargs["additional_infos"] = {
                        k: v
                        for k, v in new_kwargs["additional_infos"].items()
                        if k in required_keys
                    }
                    node.kwargs = new_kwargs

    graph.output(dict(zip(output_keys, output_values)))
    eliminate_dense_dead_code(graph)
    hsk_feats = (
        set(get_hard_search_input_tile_features(features).keys()) if features else set()
    )
    _rewrite_tile_size_nodes(
        graph,
        root,
        input_node,
        features,
        hsk_feats,
        disable_input_tile=disable_input_tile,
    )
    eliminate_dense_dead_code(graph)
    _verify_no_raw_sparse_keys(graph, root, input_node, features, ec_weights)
    gm = torch.fx.GraphModule(root, graph)
    gm = _prune_unused_param_and_buffer(gm)

    init_parameters(gm, device)
    gm.to(device)
    return gm, dense_graph_config


def _is_fx_node(value: Any) -> bool:
    """Whether value is an FX node from the traced graph."""
    return getattr(value, "op", None) is not None and hasattr(value, "target")


def _get_rtp_feature_to_embedding_info(
    model: nn.Module,
) -> Dict[str, BaseEmbeddingConfig]:
    feature_to_embedding_info: Dict[str, BaseEmbeddingConfig] = dict()
    feature_to_module_path = dict()
    emb_name_to_module_path = dict()
    q = Queue()
    q.put(("", model))
    while not q.empty():
        child_path, m = q.get()
        if isinstance(m, EmbeddingBagCollectionInterface) or isinstance(
            m, EmbeddingCollectionInterface
        ):
            embedding_configs = (
                m.embedding_bag_configs()
                if isinstance(m, EmbeddingBagCollectionInterface)
                else m.embedding_configs()
            )
            for t in embedding_configs:
                if t.name in emb_name_to_module_path:
                    raise RuntimeError(
                        f"RTP do not support embedding name [{t.name}] used in "
                        f"two modules now. [{emb_name_to_module_path[t.name]}] vs "
                        f"{child_path}, you should specify new embedding names for "
                        "feature in conflict feature group."
                    )
                emb_name_to_module_path[t.name] = child_path
                for fname in t.feature_names:
                    if fname in feature_to_module_path:
                        raise RuntimeError(
                            f"RTP do not support feature [{fname}] used in two modules "
                            f"now. [{feature_to_module_path[fname]}] vs {child_path}, "
                            f"you should create a new feature with same feature_config "
                            f"as [{fname}] and use it in conflict feature group."
                        )
                    feature_to_embedding_info[fname] = t
                    feature_to_module_path[fname] = child_path
        else:
            for name, child in m.named_children():
                if child_path == "":
                    q.put((name, child))
                else:
                    q.put((f"{child_path}.{name}", child))
    return feature_to_embedding_info


def _add_module_by_dotted_path(
    root: nn.Module, dotted_path: str, module: nn.Module
) -> None:
    """Add a module to dotted_path in root model."""
    parts = dotted_path.split(".")
    parent = root
    for p in parts[:-1]:
        if not hasattr(parent, p):
            parent.add_module(p, nn.Module())  # create empty container
        parent = getattr(parent, p)
    parent.add_module(parts[-1], module)


def _prune_unused_param_and_buffer(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Prune unused parameters and buffers in GraphModule."""
    new_root = nn.Module()
    name_to_obj = {}
    for node in gm.graph.nodes:
        if node.op == "call_module":
            module_path = node.target
            if module_path not in name_to_obj:
                submodule = gm.get_submodule(module_path)
                _add_module_by_dotted_path(new_root, module_path, submodule)
                name_to_obj[module_path] = submodule
        elif node.op == "get_attr":
            param_path = node.target
            module_path, _, param_name = param_path.rpartition(".")

            if param_path not in name_to_obj:
                if module_path == "":
                    submodule = gm
                elif module_path not in name_to_obj:
                    submodule = gm.get_submodule(module_path)
                    _add_module_by_dotted_path(new_root, module_path, submodule)
                    name_to_obj[module_path] = submodule
                else:
                    submodule = name_to_obj[module_path]
                current_obj = getattr(submodule, param_name)
                parent = new_root.get_submodule(module_path)

                if isinstance(current_obj, nn.Parameter):
                    parent.register_parameter(param_name, current_obj)
                elif isinstance(current_obj, torch.Tensor):  # It's a buffer
                    parent.register_buffer(param_name, current_obj)
                name_to_obj[param_path] = current_obj

    new_gm = torch.fx.GraphModule(new_root, gm.graph)
    return new_gm


def _get_rtp_embedding_tensor(
    model: nn.Module, checkpoint_path: str, embedding_infos: List[BaseEmbeddingConfig]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Get Embedding Tensors for RTP."""
    emb_name_to_emb_dim = dict()
    for emb_info in embedding_infos:
        emb_name_to_emb_dim[emb_info.name] = emb_info.embedding_dim

    def _remove_prefix(src: str, prefix: str = "torch.") -> str:
        if src.startswith(prefix):
            return src[len(prefix) :]
        return src

    out = {}
    value_name_to_key = {}
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    for name, values in model.state_dict().items():
        emb_name = name.split(".")[-2]
        emb_dim = emb_name_to_emb_dim[emb_name]
        if isinstance(values, DTensor):
            raise ValueError("DTensors are not considered yet.")
        elif isinstance(values, ShardedTensor):
            _len_local_shards = len(values.local_shards())
            assert _len_local_shards in [0, 1], "other cases are not considered."
            num_shards = len(values.metadata().shards_metadata)
            if _len_local_shards == 1:
                for idx, shards_meta in enumerate(values.metadata().shards_metadata):
                    placement = shards_meta.placement
                    assert placement is not None
                    if placement.rank() == rank:
                        name = name + f"/part_{idx}_{num_shards}"
                        local_tensor = values.local_tensor()
                        if list(local_tensor.shape)[-1] == emb_dim:
                            # dynamicemb may have a dummy tensor in state_dict, skip it.
                            out[name] = local_tensor
                            value_name_to_key[name] = None
        elif list(values.shape)[-1] == emb_dim:
            # dynamicemb may have a dummy tensor in state_dict, skip it.
            out[name] = values
            value_name_to_key[name] = None

    dynamicemb_path = os.path.join(checkpoint_path, "dynamicemb")
    if os.path.exists(dynamicemb_path):
        key_files = sorted(
            glob.glob(os.path.join(dynamicemb_path, "*/*_emb_keys.rank_*.world_size_*"))
        )
        key_files = _dedup_key_files_by_realpath(key_files)
        key_pattern = re.compile(
            r"^(?P<emb_name>.+)_emb_keys\.rank_(?P<idx>\d+)\.world_size_(?P<num_shards>\d+)$"
        )
        for i in range(rank, len(key_files), world_size):
            key_file = key_files[i]
            path_parts = key_file.split(os.path.sep)
            match = key_pattern.match(path_parts[-1])
            if match:
                emb_name = match.group("emb_name")
                emb_dim = emb_name_to_emb_dim[emb_name]
                idx = match.group("idx")
                num_shards = match.group("num_shards")
                with open(key_file, "rb") as f:
                    keys = torch.tensor(
                        np.fromfile(f, dtype=np.int64), dtype=torch.int64
                    )
                with open(
                    os.path.join(
                        os.path.dirname(key_file),
                        f"{emb_name}_emb_values.rank_{idx}.world_size_{num_shards}",
                    ),
                    "rb",
                ) as f:
                    values = torch.tensor(
                        np.fromfile(f, dtype=np.float32), dtype=torch.float32
                    )
                key_name = f"{path_parts[-2]}.{emb_name}.keys/part_{idx}_{num_shards}"
                value_name = (
                    f"{path_parts[-2]}.{emb_name}.values/part_{idx}_{num_shards}"
                )
                out[key_name] = keys
                out[value_name] = values.view([-1, emb_dim])
                value_name_to_key[value_name] = key_name

    # TODO(hongsheng.jhs): support mczch

    meta = {}
    for name, key_name in value_name_to_key.items():
        values = out[name]
        dimension = list(values.shape)[-1]
        dtype = _remove_prefix(str(values.dtype))
        assert dtype == "float32", "RTP only support float32 sparse weights now."
        memory: int = int(values.nbytes)
        shape = list(values.shape)
        t_meta = {
            "name": name,
            "dense": False,
            "dimension": dimension,
            "dtype": dtype,
            "memory": memory,
            "shape": shape,
        }
        if key_name is not None:
            t_meta["hashmap_value"] = name
            t_meta["hashmap_key"] = key_name
            t_meta["hashmap_key_dtype"] = "int64"
            t_meta["is_hashmap"] = True
        else:
            t_meta["is_hashmap"] = False
        meta[name] = t_meta
    return out, meta


RTP_INVALID_BUCKET_KEYS = ["vocab_dict", "vocab_list", "vocab_file"]


def _adjust_one_feature_for_rtp(
    feature: Dict[str, Any], embedding_info: Optional[BaseEmbeddingConfig]
) -> None:
    assert feature["feature_type"] in [
        "id_feature",
        "raw_feature",
        "combo_feature",
        "match_feature",
        "lookup_feature",
        "overlap_feature",
    ]
    if embedding_info is not None:
        feature["shared_name"] = embedding_info.name
        feature["embedding_dimension"] = embedding_info.embedding_dim
        feature["gen_val_type"] = "lookup"
    else:
        feature["gen_val_type"] = "idle"

    if "value_dim" in feature:
        feature["value_dimension"] = feature["value_dim"]
        feature.pop("value_dim")
    if "need_discrete" in feature:
        feature["needDiscrete"] = feature["need_discrete"]
        feature.pop("need_discrete")
    if "boundaries" in feature:
        feature["boundaries"] = ",".join(map(str, feature["boundaries"]))
        feature["gen_key_type"] = "boundary"
    elif "hash_bucket_size" in feature:
        feature["gen_key_type"] = "hash"
    elif "num_buckets" in feature:
        # in RTP, hash_bucket_size and gen_key_type=mod equal to num_buckets
        feature["gen_key_type"] = "mod"
        feature["hash_bucket_size"] = feature["num_buckets"]
        feature.pop("num_buckets")
    else:
        for k in RTP_INVALID_BUCKET_KEYS:
            if k in feature:
                raise ValueError(f"{k} is not supported when use rtp.")
        feature["gen_key_type"] = "idle"


def _adjust_fg_json_for_rtp(
    fg_json: Dict[str, Any], feature_to_embedding_info: Dict[str, BaseEmbeddingConfig]
) -> None:
    """Adjust fg json to rtp style."""
    for feature in fg_json["features"]:
        if "features" not in feature:
            feature_name = feature["feature_name"]
            embedding_info = feature_to_embedding_info.get(feature_name, None)
            _adjust_one_feature_for_rtp(feature, embedding_info)
        else:
            sequence_name = feature["sequence_name"]
            if "sequence_table" not in feature:
                feature["sequence_table"] = "item"
            for sub_feature in feature["features"]:
                feature_name = sub_feature["feature_name"]
                embedding_info = feature_to_embedding_info.get(
                    f"{sequence_name}_{feature_name}", None
                )
                _adjust_one_feature_for_rtp(sub_feature, embedding_info)


@torch.fx.wrap
def _rtp_pad_to_max_seq_len(x: torch.Tensor, max_seq_len: int) -> torch.Tensor:
    pad_len = max_seq_len - x.size(1)
    x_padded = F.pad(x, (0, 0, 0, pad_len))
    return x_padded


@torch.fx.wrap
def _rtp_slice_with_seq_len(
    x: torch.Tensor, seq_len: torch.Tensor, max_seq_len: int
) -> torch.Tensor:
    seq_len_int = seq_len.max().item()
    torch._check(seq_len_int >= 0)
    torch._check(seq_len_int <= max_seq_len)
    return x[:, :seq_len_int, :]


@torch.fx.wrap
def _rtp_torch_asynchronous_complete_cumsum(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.zeros_like(x), x])


@torch.fx.wrap
def _rtp_torch_jagged_to_padded_dense(
    values: torch.Tensor,
    offsets: torch.Tensor,
    max_lengths: List[int],
    padding_value: float = 0,
) -> torch.Tensor:
    values = values.unsqueeze(0)
    # dummy pad for fix:
    #   Could not guard on data-dependent expression
    #   Eq((u12//(u6 + u7 + 6)), 1)
    pad_len = max_lengths[0] - values.size(1)
    return F.pad(values, (0, 0, 0, pad_len))


@torch.fx.wrap
def _rtp_torch_dense_to_jagged(
    dense: torch.Tensor, offsets: List[torch.Tensor], total_L: Optional[int] = None
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    return dense.squeeze(0), offsets


@torch.fx.wrap
def _rtp_torch_jagged_dense_elementwise_add_jagged_output(
    x_values: torch.Tensor, x_offsets: List[torch.Tensor], y: torch.Tensor
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    return x_values + y.squeeze(0), x_offsets


FBGEMM_RTP_TORCH_OP_MAPPING = {
    torch.ops.fbgemm.asynchronous_complete_cumsum: _rtp_torch_asynchronous_complete_cumsum,  # NOQA
    torch.ops.fbgemm.jagged_to_padded_dense: _rtp_torch_jagged_to_padded_dense,
    torch.ops.fbgemm.dense_to_jagged: _rtp_torch_dense_to_jagged,
    torch.ops.fbgemm.jagged_dense_elementwise_add_jagged_output: _rtp_torch_jagged_dense_elementwise_add_jagged_output,  # NOQA
}


def export_rtp_model(
    pipeline_config: EasyRecConfig,
    model: BaseModule,
    checkpoint_path: Optional[str],
    save_dir: str,
    assets: Optional[List[str]] = None,
    use_local_cache_dir: bool = False,
    data_input_path: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Export a EasyRec model on RTP."""
    try:
        from torch_fx_tool import ExportTorchFxTool
    except Exception as e:
        raise RuntimeError(
            "torch_fx_tool not exist. please install https://tzrec.oss-accelerate.aliyuncs.com/third_party/rtp/torch_fx_tool-0.0.1%2B20251201.8c109c4-py3-none-any.whl"
        ) from e

    device, _ = init_process_group()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_rank_zero = rank == 0
    is_local_rank_zero = local_rank == 0

    # RTP do not support fbgemm now. patch kt.regroup to slow path
    def _all_keys_used_once(
        keyed_tensors: List["KeyedTensor"], groups: List[List["str"]]
    ) -> bool:
        return False

    jagged_tensor._all_keys_used_once = _all_keys_used_once

    feature_to_embedding_info = _get_rtp_feature_to_embedding_info(model)

    graph_dir = os.path.join(save_dir, "graph")
    if is_rank_zero or (use_local_cache_dir and is_local_rank_zero):
        # when caching save_dir on local_rank, we need make save_dir
        # for each worker
        if not os.path.exists(save_dir):
            logger.info(f"make save dir {save_dir}")
            os.makedirs(save_dir)
    if is_rank_zero:
        if not os.path.exists(graph_dir):
            os.makedirs(graph_dir)
    dist.barrier()

    if not checkpoint_path:
        raise ValueError("checkpoint path should be specified.")

    # make dataparser to get user feats before create model
    data_config = copy.deepcopy(pipeline_config.data_config)
    features = cast(List[BaseFeature], model.features)
    data_config.num_workers = 1
    config_util.set_inference_batch_size(
        data_config, acc_utils.get_max_export_batch_size()
    )
    input_path = data_input_path or pipeline_config.train_input_path
    dataloader = create_dataloader(data_config, features, input_path, mode=Mode.PREDICT)
    batch = next(dataloader.get_iterator())  # pyre-ignore[16]
    data = batch.to(device).to_dict(sparse_dtype=torch.int64)

    # Build Sharded Model
    with ShardedModelRuntime.open(pipeline_config, mode="export") as runtime:
        dmp_model = runtime.shard(
            model,
            device=device,
            # pyre-ignore [16]
            batch_size=dataloader.dataset.sampled_batch_size,
            checkpoint_path=checkpoint_path,
            init_parameters=False,
            init_data_parallel=False,
        )
        dmp_model.eval()

        # Trace Sharded Model
        unwrap_model = dmp_model.module
        tracer = Tracer(
            leaf_modules=_get_sharded_leaf_module_names(unwrap_model)
            + _get_dense_embedding_leaf_module_names(unwrap_model)
        )
        full_graph = tracer.trace(unwrap_model)  # , concrete_args=concrete_args)
        if is_rank_zero:
            with open(os.path.join(graph_dir, "gm_full.graph"), "w") as f:
                f.write(str(full_graph))

        def _seq_len_name(seq_name: str) -> str:
            return seq_name + "_sequence_length"

        def _seq_feat_name(seq_name: str) -> str:
            return seq_name + "_sequence"

        # Extract Sparse Model
        logger.info("exporting sparse model...")
        graph = copy.deepcopy(full_graph)
        for node in graph.nodes:
            if node.op == "output":
                graph.erase_node(node)
        outputs = {}
        output_attrs = {}
        for node in list(graph.nodes):
            if node.op == "call_function" and node.target == fx_mark_keyed_tensor:
                name = node.args[0]
                node_kt = node.args[1]
                with graph.inserting_after(node_kt):
                    outputs[name] = graph.call_method("values", args=(node_kt,))
                    output_attrs[name + "__length_per_key"] = graph.call_method(
                        "length_per_key", args=(node_kt,)
                    )
                    output_attrs[name + "__keys"] = graph.call_method(
                        "keys", args=(node_kt,)
                    )
            elif node.op == "call_function" and node.target == fx_mark_tensor:
                # query
                name = node.args[0]
                t = node.args[1]
                outputs[name] = t
            elif node.op == "call_function" and node.target == fx_mark_seq_tensor:
                # sequence
                seq_name = node.args[0]
                name = _seq_feat_name(seq_name)
                seq_node = node.args[1]
                assert node.kwargs["max_seq_len"] is not None, (
                    f"[{node.kwargs['keys']}] should config sequence_length."
                )
                if node.kwargs["is_jagged_seq"]:
                    assert data_config.batch_size == 1, (
                        "jagged sequence only support MAX_EXPORT_BATCH_SIZE=1 when export rtp."  # NOQA
                    )
                    with graph.inserting_after(seq_node):
                        seq_node = graph.call_function(
                            torch.unsqueeze, args=(seq_node, 0)
                        )
                # rtp table_api always padding sequence to max_seq_len
                with graph.inserting_after(seq_node):
                    seq_node = graph.call_function(
                        _rtp_pad_to_max_seq_len,
                        args=(seq_node, node.kwargs["max_seq_len"]),
                    )
                outputs[name] = seq_node
            elif node.op == "call_function" and node.target == fx_mark_seq_len:
                # sequence length
                seq_name = node.args[0]
                name = _seq_len_name(seq_name)
                t = node.args[1]
                with graph.inserting_after(t):
                    # RTP do not support rank=1 tensor
                    unsqueeze_t = graph.call_function(torch.unsqueeze, args=(t, 1))
                    outputs[name] = unsqueeze_t
        graph.output(tuple([outputs, output_attrs]))
        gm = torch.fx.GraphModule(unwrap_model, graph)
        gm.graph.eliminate_dead_code()
        gm = _prune_unused_param_and_buffer(gm)
        if is_rank_zero:
            with open(os.path.join(graph_dir, "gm_sparse.graph"), "w") as f:
                f.write(str(gm.graph))
        # The pruned sparse graph needs no sharding of its own: one sharded
        # trace DMP above already carries the plan. Materialize the pruned
        # module's parameters on the device, then restore the checkpoint
        # into this plain module.
        init_parameters(gm, device)
        sparse_model = gm.to(device)
        sparse_model.eval()
        runtime.checkpoints.restore(checkpoint_path, sparse_model)
        sparse_output, sparse_attrs = sparse_model(data, device=device)
        # Save Sparse Parameters
        logger.info("saving sparse parameters...")
        local_tensor, meta = _get_rtp_embedding_tensor(
            sparse_model, checkpoint_path, feature_to_embedding_info.values()
        )
        local_tensor_name = f"model-{rank:06d}-of-{world_size:06d}"
        local_tensor_path = os.path.join(save_dir, f"{local_tensor_name}.safetensors")
        logger.info(f"save safetensor to {local_tensor_path}")
        save_file(local_tensor, local_tensor_path)
        with open(os.path.join(save_dir, f"{local_tensor_name}.json"), "w") as f:
            json.dump(meta, f, indent=4)

    # Extract Dense Model
    logger.info("exporting dense model...")
    additional_fg = []

    graph = copy.deepcopy(full_graph)
    output_keys = []
    output_values = []
    mc_config = defaultdict()
    for node in graph.nodes:
        if node.op == "output":
            for k, v in sorted(node.args[0].items()):
                if k == TARGET_REPEAT_INTERLEAVE_KEY:
                    continue
                output_keys.append(k)
                output_values.append(v)
            graph.erase_node(node)
    input_node = next(node for node in graph.nodes if node.op == "placeholder")

    seq_len_nodes = {}
    for node in graph.nodes:
        if node.op == "call_function" and node.target == fx_mark_seq_len:
            # sequence_length
            seq_name = node.args[0]
            name = _seq_len_name(seq_name)
            node_t = node.args[1]
            with graph.inserting_before(node_t):
                get_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                # rtp do not support RANK=1 tensor
                new_node = graph.call_function(torch.squeeze, args=(get_node, 1))
                seq_len_nodes[seq_name] = new_node
                # add sequence_length into fg
                additional_fg.append(
                    {
                        "feature_name": name,
                        "feature_type": "raw_feature",
                        "expression": f"user:{name}",
                    }
                )
                logger.info(f"You should add additional feature [{name}] into qinfo.")
                mc_config[name] = [name]
            node_t.replace_all_uses_with(new_node)

    for node in list(graph.nodes):
        if node.op == "call_function" and node.target == fx_mark_keyed_tensor:
            name = node.args[0]
            node_kt = node.args[1]
            with graph.inserting_before(node_kt):
                getitem_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                new_node = graph.call_function(
                    KeyedTensor,
                    kwargs={
                        "keys": sparse_attrs[name + "__keys"],
                        "length_per_key": sparse_attrs[name + "__length_per_key"],
                        "values": getitem_node,
                    },
                )
                mc_config[name] = new_node.kwargs["keys"]
                node_kt.replace_all_uses_with(new_node)
        elif node.op == "call_function" and node.target == fx_mark_tensor:
            # query
            name = node.args[0]
            node_t = node.args[1]
            with graph.inserting_before(node_t):
                new_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                mc_config[name] = node.kwargs["keys"]
            node_t.replace_all_uses_with(new_node)
        elif node.op == "call_function" and node.target == fx_mark_seq_tensor:
            # sequence
            seq_name = node.args[0]
            name = _seq_feat_name(seq_name)
            node_t = node.args[1]
            with graph.inserting_before(node_t):
                new_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                new_node = graph.call_function(
                    _rtp_slice_with_seq_len,
                    args=(
                        new_node,
                        seq_len_nodes[seq_name],
                        node.kwargs["max_seq_len"],
                    ),
                )
                if node.kwargs["is_jagged_seq"]:
                    assert data_config.batch_size == 1, (
                        "jagged sequence only support MAX_EXPORT_BATCH_SIZE=1 when export rtp."  # NOQA
                    )
                    new_node = graph.call_function(torch.squeeze, args=(new_node, 0))
                mc_config[name] = node.kwargs["keys"]
            node_t.replace_all_uses_with(new_node)
        elif node.op == "call_function" and "fbgemm" in str(node.target):
            # rtp do not support fbgemm op now.
            if node.target in FBGEMM_RTP_TORCH_OP_MAPPING.keys():
                assert data_config.batch_size == 1, (
                    "{node.target} op only support MAX_EXPORT_BATCH_SIZE=1 when export rtp."  # NOQA
                )
                with graph.inserting_before(node):
                    new_node = graph.call_function(
                        FBGEMM_RTP_TORCH_OP_MAPPING[cast(Any, node.target)],
                        args=node.args,
                        kwargs=node.kwargs,
                    )
                node.replace_all_uses_with(new_node)
            else:
                raise RuntimeError(f"{node.target} op is not supported by rtp")
    graph.output(tuple(output_values))
    gm = torch.fx.GraphModule(unwrap_model, graph)
    eliminate_dense_dead_code(gm.graph)
    gm = _prune_unused_param_and_buffer(gm)
    init_parameters(gm, device)
    gm.to(device)
    checkpoint_util.restore_model(
        checkpoint_path,
        gm,
        use_dense_ema=config_util.use_dense_ema(
            pipeline_config.export_config,
            pipeline_config.train_config,
        ),
    )

    if is_rank_zero:
        with open(os.path.join(graph_dir, "gm_dense.graph"), "w") as f:
            f.write(str(gm.graph))
        _ = gm(sparse_output)

        # Save Dense Model
        # when batch_size=1, we assume gr model.
        dynamic = data_config.batch_size > 1
        # remove device metadata assert to fix: torch._dynamo.exc.TorchRuntimeError: Dynamo failed to run FX node with fake tensors: call_function aten._assert_tensor_metadata.default*(FakeTensor(..., device-'cuda:0', size-(u1, 512)), None, None, torch. float32), **{'device': device(type-'cuda", index-0), 'layout': torch.strided}): got RuntimeError(Tensor device mismatch!')   # NOQA
        with torch._export.utils._disable_aten_to_metadata_assertions():
            fx_tool = ExportTorchFxTool(
                os.path.join(save_dir, "fx_user_model"), dynamic=dynamic
            )
            fx_tool.set_output_nodes_name(output_keys)
            fx_tool.export_fx_model(gm, sparse_output, mc_config)

        has_fg_asset = False
        if assets is not None:
            for asset in assets:
                if asset.endswith("fg.json"):
                    has_fg_asset = True
                shutil.copy(asset, save_dir)

        # Save FG
        if not has_fg_asset:
            logger.info("saving fg json...")
            fg_json = create_fg_json(features, asset_dir=save_dir)
            fg_json["features"].extend(additional_fg)
            _adjust_fg_json_for_rtp(fg_json, feature_to_embedding_info)
            with open(os.path.join(save_dir, "fg.json"), "w") as f:
                json.dump(fg_json, f, indent=4)


def _compute_seq_share_groups(
    features: List[BaseFeature],
    feature_groups: List[model_pb2.FeatureGroupConfig],
) -> Dict[str, str]:
    """Map ``{group_name}__sequence`` to a share_key.

    Feature groups whose first feature comes from the same parent
    SequenceFeature share per-sample lengths and therefore must share
    a torch.export.Dim on the lengths-derived axis.
    """
    from tzrec.protos.model_pb2 import FeatureGroupType

    feat_by_name = {f.name: f for f in features}
    share: Dict[str, str] = {}
    for fg in feature_groups:
        if fg.group_type not in (
            FeatureGroupType.SEQUENCE,
            FeatureGroupType.JAGGED_SEQUENCE,
        ):
            continue
        if not fg.feature_names:
            continue
        first = feat_by_name.get(fg.feature_names[0])
        if first is not None and getattr(first, "_is_grouped_seq", False):
            share_key = f"seq_{first.sequence_name}"
        else:
            share_key = f"fg_{fg.group_name}"
        share[f"{fg.group_name}__sequence"] = share_key
    return share


def split_model(
    data: Dict[str, torch.Tensor], model: BaseModule, save_dir: str
) -> Tuple[nn.Module, nn.Module, Dict[str, Any]]:
    """Split an EasyRec model into sparse part and dense part."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    graph_dir = os.path.join(save_dir, "graph")
    if is_rank_zero:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        if not os.path.exists(graph_dir):
            os.makedirs(graph_dir)

    model.eval()

    tracer = Tracer()
    full_graph = tracer.trace(model)  # , concrete_args=concrete_args)
    if is_rank_zero:
        with open(os.path.join(graph_dir, "gm_full.graph"), "w") as f:
            f.write(str(full_graph))

    def _seq_len_name(seq_name: str) -> str:
        return seq_name + "__sequence_length"

    def _seq_feat_name(seq_name: str) -> str:
        return seq_name + "__sequence"

    # Extract Sparse Model
    logger.info("exporting sparse model...")
    graph = copy.deepcopy(full_graph)
    for node in graph.nodes:
        if node.op == "output":
            graph.erase_node(node)
    outputs = {}
    output_attrs = {}
    jagged_seq_tensor_names = []
    seq_tensor_names = []
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target == fx_mark_keyed_tensor:
            name = node.args[0]
            node_kt = node.args[1]
            with graph.inserting_after(node_kt):
                outputs[name] = graph.call_method("values", args=(node_kt,))
                output_attrs[name + "__length_per_key"] = graph.call_method(
                    "length_per_key", args=(node_kt,)
                )
                output_attrs[name + "__keys"] = graph.call_method(
                    "keys", args=(node_kt,)
                )
        elif node.op == "call_function" and node.target == fx_mark_tensor:
            # query
            name = node.args[0]
            t = node.args[1]
            outputs[name] = t
        elif node.op == "call_function" and node.target == fx_mark_seq_tensor:
            # sequence
            name = _seq_feat_name(node.args[0])
            t = node.args[1]
            outputs[name] = t
            if node.kwargs["is_jagged_seq"]:
                jagged_seq_tensor_names.append(name)
            else:
                seq_tensor_names.append(name)
        elif node.op == "call_function" and node.target == fx_mark_seq_len:
            # sequence length
            name = _seq_len_name(node.args[0])
            t = node.args[1]
            outputs[name] = t
    graph.output(tuple([outputs, output_attrs]))
    sparse_gm = torch.fx.GraphModule(model, graph)
    sparse_gm.graph.eliminate_dead_code()
    sparse_gm = _prune_unused_param_and_buffer(sparse_gm)
    if is_rank_zero:
        with open(os.path.join(graph_dir, "gm_sparse.graph"), "w") as f:
            f.write(str(sparse_gm.graph))
    _, sparse_attrs = sparse_gm(data, device=device)

    # Extract Dense Model
    logger.info("exporting dense model...")

    graph = copy.deepcopy(full_graph)
    input_node = next(node for node in graph.nodes if node.op == "placeholder")
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target == fx_mark_keyed_tensor:
            name = node.args[0]
            node_kt = node.args[1]
            with graph.inserting_before(node_kt):
                getitem_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
                new_node = graph.call_function(
                    KeyedTensor,
                    kwargs={
                        "keys": sparse_attrs[name + "__keys"],
                        "length_per_key": sparse_attrs[name + "__length_per_key"],
                        "values": getitem_node,
                    },
                )
                node_kt.replace_all_uses_with(new_node)
        elif node.op == "call_function" and node.target in (
            fx_mark_tensor,
            fx_mark_seq_tensor,
        ):
            # sequence or query name
            name = (
                node.args[0]
                if node.target == fx_mark_tensor
                else _seq_feat_name(node.args[0])
            )
            node_t = node.args[1]
            with graph.inserting_before(node_t):
                new_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )
            node_t.replace_all_uses_with(new_node)
        elif node.op == "call_function" and node.target == fx_mark_seq_len:
            # sequence_length
            name = _seq_len_name(node.args[0])
            node_t = node.args[1]
            with graph.inserting_before(node_t):
                get_node = graph.call_function(
                    operator.getitem, args=(input_node, name)
                )

            node_t.replace_all_uses_with(get_node)
    dense_gm = torch.fx.GraphModule(model, graph)
    eliminate_dense_dead_code(dense_gm.graph)
    dense_gm = _prune_unused_param_and_buffer(dense_gm)

    seq_share_groups = _compute_seq_share_groups(
        features=cast(List[BaseFeature], model.features),
        feature_groups=model.feature_groups,
    )
    meta_info = {
        "seq_tensor_names": seq_tensor_names,
        "jagged_seq_tensor_names": jagged_seq_tensor_names,
        "seq_share_groups": seq_share_groups,
    }
    return sparse_gm, dense_gm, meta_info


def _resolve_dense_export_device(
    pipeline_config: EasyRecConfig,
) -> Tuple[torch.device, Optional[str]]:
    """Select the dense export target device and mixed-precision setting."""
    dense_device = torch.device("cpu")
    if pipeline_config.model_config.kernel != model_pb2.PYTORCH or acc_utils.is_aot():
        if not torch.cuda.is_available():
            raise RuntimeError("TRITON/CUTLASS/AOT dense export requires a CUDA device")
        dense_device = torch.device("cuda:0")
        torch.cuda.set_device(dense_device)
    if acc_utils.is_aot():
        acc_utils.allow_tf32_for_export(pipeline_config)
    return dense_device, acc_utils.mixed_precision_for_export(pipeline_config)


def _collect_static_sparse_specs(
    model: nn.Module,
    dimensions: Mapping[str, int],
    dynamic_names: Set[str],
    read_chunk_bytes: int,
    quant_format: str,
) -> Dict[str, Tuple[str, Tuple[int, int], torch.dtype]]:
    """Collect checkpoint keys, shapes, and dtypes for static sparse tables.

    Args:
        model: Export model before sparse table shrinking.
        dimensions: Export table FQN to logical embedding dimension.
        dynamic_names: Export table FQNs handled by dynamic embedding shards.
        read_chunk_bytes: Per-chunk byte budget for key/value reads.
        quant_format: Distributed quantization format, or empty for FP32.

    Returns:
        Mapping ``{export_table_fqn: (state_dict_key, (num_rows, emb_dim), dtype)}``.

    Raises:
        ValueError: On unsupported tensor types, insufficient chunk budget, or
            incompatible quantization dimensions.
    """
    specs: Dict[str, Tuple[str, Tuple[int, int], torch.dtype]] = {}
    for name, value in model.state_dict().items():
        if not name.endswith(".weight"):
            continue
        raw_fqn = name[: -len(".weight")]
        export_name = checkpoint_util.remap_input_tile_user_key(raw_fqn)
        if export_name not in dimensions or export_name in dynamic_names:
            continue
        if isinstance(value, DTensor):
            raise ValueError("DTensors are not considered yet.")
        if isinstance(value, ShardedTensor):
            raise ValueError("ShardedTensor is not supported in single-rank export.")
        emb_dim = dimensions[export_name]
        if value.dim() != 2 or int(value.shape[1]) != emb_dim:
            continue
        sparse_export_chunk_rows(read_chunk_bytes, emb_dim, export_name)
        if quant_format:
            # NOTE: Dry-run on 0 rows validates even embedding_dim before dense export.
            quant_util.distributed_quantize_embeddings(
                np.empty((0, emb_dim), dtype=np.float32),
                emb_dim,
                export_name,
                quant_format,
            )
        # NOTE: Prefer canonical non-user key over INPUT_TILE=3 user twin.
        if export_name not in specs or raw_fqn == export_name:
            specs[export_name] = (
                name,
                (int(value.shape[0]), emb_dim),
                value.dtype,
            )
    return specs


def _prepare_static_sparse_reader(
    checkpoint_path: str,
    static_specs: Mapping[str, Tuple[str, Tuple[int, int], torch.dtype]],
) -> Optional[checkpoint_util.FileSystemReader]:
    """Validate static checkpoint keys upfront without materializing host weights."""
    if not static_specs:
        return None
    reader = checkpoint_util.FileSystemReader(os.path.join(checkpoint_path, "model"))
    # NOTE: 0-stride CPU views avoid meta-tensor PG lookups without allocating rows.
    placeholder_state = {
        state_key: torch.empty((), dtype=dtype, device="cpu").expand(shape)
        for state_key, shape, dtype in static_specs.values()
    }
    planner = checkpoint_util.PartialLoadPlanner()
    planner.set_up_planner(
        placeholder_state, reader.read_metadata(), is_coordinator=True
    )
    planner.create_local_plan()
    if planner.skipped_keys:
        raise RuntimeError(
            "sparse export checkpoint is missing states: "
            + ", ".join(sorted(planner.skipped_keys))
        )
    return reader


def _stream_static_sparse_tables(
    reader: Optional[checkpoint_util.FileSystemReader],
    static_specs: Mapping[str, Tuple[str, Tuple[int, int], torch.dtype]],
    read_chunk_bytes: int,
    quant_format: str,
    on_values: Callable[[str, np.ndarray, np.ndarray], None],
) -> None:
    """Restore one static sparse table at a time on CPU and stream chunks."""
    if reader is None or not static_specs:
        return
    for export_name, (state_key, (num_rows, emb_dim), dtype) in static_specs.items():
        weight = torch.empty((num_rows, emb_dim), dtype=dtype, device="cpu")
        planner = checkpoint_util.PartialLoadPlanner()
        checkpoint_util.load(
            {state_key: weight},
            storage_reader=reader,
            planner=planner,
        )
        if planner.skipped_keys:
            raise RuntimeError(
                "sparse export checkpoint is missing states: "
                + ", ".join(sorted(planner.skipped_keys))
            )
        chunk_rows = sparse_export_chunk_rows(read_chunk_bytes, emb_dim, export_name)
        for start in range(0, num_rows, chunk_rows):
            stop = min(start + chunk_rows, num_rows)
            keys = np.arange(start, stop, dtype=np.int64)
            chunk = weight[start:stop]
            if chunk.dtype != torch.float32:
                chunk = chunk.to(torch.float32)
            if quant_format:
                values = quant_util.distributed_quantize_embeddings(
                    chunk,
                    emb_dim=emb_dim,
                    emb_name=export_name,
                    quant_format=quant_format,
                )
            else:
                values = np.ascontiguousarray(chunk.numpy(), dtype=np.float32)
            on_values(export_name, keys, values)
        del weight


def export_distributed_embedding(
    pipeline_config: EasyRecConfig,
    model: BaseModule,
    checkpoint_path: Optional[str],
    save_dir: str,
    assets: Optional[List[str]] = None,
    use_local_cache_dir: bool = False,
    additional_export_config: Optional[Dict[str, Union[bool, str]]] = None,
    data_input_path: Optional[str] = None,
    config_asset_dir: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Export dense and sparse artifacts for distributed embedding serving.

    Native dynamic tables are streamed from checkpoint shards. Ordinary sparse
    and ZCH state are restored on CPU and exported before dense graph tracing
    shrinks their tables. When ``export_config.export_sparse_to_feature_store``
    is enabled, all static and native dynamic sparse tables are uploaded to
    FeatureStore and the local ``sparse/`` directory is omitted.

    Args:
        pipeline_config: Full pipeline configuration.
        model: Inference-wrapped model or module to export.
        checkpoint_path: Checkpoint directory to restore from.
        save_dir: Local output or remote-upload staging directory.
        assets: Optional extra asset file paths to copy into ``save_dir``.
        use_local_cache_dir: Accepted for shared exporter dispatch compatibility.
        additional_export_config: Optional extra key/value pairs written into
            ``model_acc.json``.
        data_input_path: Optional warm-up dataloader input path override.
        config_asset_dir: Optional final asset directory written into exported
            ``pipeline.config`` feature configs when ``save_dir`` is a temporary
            remote-upload cache directory.
        **kwargs: Ignored extra keyword arguments for dispatcher compatibility.
    """
    del use_local_cache_dir, kwargs
    if not _prepare_single_rank_distributed_embedding_export():
        return
    if not checkpoint_path:
        raise ValueError("checkpoint path should be specified.")

    bag_infos, embedding_infos = _get_sparse_table_to_embedding_info(model)
    export_cfg = pipeline_config.export_config
    settings = export_cfg.dynamic_embedding
    if settings.read_chunk_size_mb <= 0:
        raise ValueError("dynamic_embedding.read_chunk_size_mb must be > 0")
    if settings.upload_max_in_flight_batches <= 0:
        raise ValueError("dynamic_embedding.upload_max_in_flight_batches must be > 0")
    if settings.max_num_parts <= 0:
        raise ValueError("dynamic_embedding.max_num_parts must be > 0")
    infos = {**bag_infos, **embedding_infos}
    dimensions = {
        checkpoint_util.remap_input_tile_user_key(name): info.embedding_dim
        for name, info in infos.items()
    }
    expected_dynamic = {
        checkpoint_util.remap_input_tile_user_key(name)
        for name, info in infos.items()
        if getattr(info, "use_dynamicemb", False)
    }
    read_chunk_bytes = int(settings.read_chunk_size_mb) * 1024 * 1024
    quant_format = acc_utils.distributed_sparse_quant_format()
    embedding_field_type = "ARRAY<UINT8>" if quant_format else "ARRAY<FLOAT>"

    if export_cfg.export_sparse_to_feature_store:
        if env_util.use_rtp():
            raise ValueError(_EXPORT_SPARSE_FS_MODE_ERR)
        if not export_cfg.HasField("feature_store_config"):
            raise ValueError(
                "export_sparse_to_feature_store requires "
                "export_config.feature_store_config"
            )
        if settings.HasField("feature_store_config"):
            raise ValueError(
                "Conflicting feature_store_config: configure "
                "export_config.feature_store_config, not "
                "export_config.dynamic_embedding.feature_store_config, when "
                "export_sparse_to_feature_store is enabled"
            )
        zch_tables = _get_zch_export_tables(model, dimensions)
        if zch_tables:
            raise ValueError(
                "export_sparse_to_feature_store does not support ZCH tables "
                "(trained default_value rows require local sparse/ NPZs): "
                + ", ".join(sorted(zch_tables))
            )
        uploader = FeatureStoreFullUploader(
            export_cfg.feature_store_config,
            dimensions,
            embedding_field_type=embedding_field_type,
            max_in_flight_batches=settings.upload_max_in_flight_batches,
        )
        dynamic_row_counts, stream_dynamic = prepare_dynamic_embedding_upload(
            checkpoint_path,
            dimensions,
            read_chunk_bytes=read_chunk_bytes,
            quant_format=quant_format,
            on_values=uploader.write,
        )
        missing_tables = expected_dynamic - dynamic_row_counts.keys()
        if missing_tables:
            raise ValueError(
                "dynamic embedding checkpoint is missing tables: "
                + ", ".join(sorted(missing_tables))
            )
        dynamic_names = set(dynamic_row_counts) | expected_dynamic
        static_specs = _collect_static_sparse_specs(
            model,
            dimensions,
            dynamic_names,
            read_chunk_bytes=read_chunk_bytes,
            quant_format=quant_format,
        )
        missing_static = (set(dimensions) - dynamic_names) - set(static_specs)
        if missing_static:
            raise ValueError(
                "static sparse export is missing tables: "
                + ", ".join(sorted(missing_static))
            )
        static_records = sum(shape[0] for _, shape, _ in static_specs.values())
        dynamic_records = sum(dynamic_row_counts.values())
        total_records = static_records + dynamic_records
        logger.info(
            "Distributed embedding full FeatureStore export: static_tables=%s "
            "static_rows=%s dynamic_tables=%s dynamic_rows=%s "
            "read_chunk_size_mb=%s",
            len(static_specs),
            static_records,
            len(dynamic_row_counts),
            dynamic_records,
            settings.read_chunk_size_mb,
        )
        dense_device, mixed_precision = _resolve_dense_export_device(pipeline_config)
        export_dense_model(
            pipeline_config,
            model,
            checkpoint_path,
            save_dir,
            dense_device,
            data_input_path=data_input_path,
            mixed_precision=mixed_precision,
        )
        static_reader = _prepare_static_sparse_reader(checkpoint_path, static_specs)
        try:
            uploader.start(total_records=total_records)
            _stream_static_sparse_tables(
                static_reader,
                static_specs,
                read_chunk_bytes=read_chunk_bytes,
                quant_format=quant_format,
                on_values=uploader.write,
            )
            stream_dynamic()
            uploader.close()
        except BaseException:
            uploader.close(raise_on_error=False)
            raise
        _write_export_metadata(
            pipeline_config,
            cast(List[BaseFeature], model.features),
            save_dir,
            assets,
            additional_export_config,
            config_asset_dir=config_asset_dir,
        )
        logger.info("Completed distributed embedding export to %s", save_dir)
        return

    if export_cfg.HasField("feature_store_config"):
        logger.info(
            "Ignoring export_config.feature_store_config because "
            "export_config.export_sparse_to_feature_store is false."
        )
    uploader = None
    if settings.HasField("feature_store_config"):
        uploader = FeatureStoreFullUploader(
            settings.feature_store_config,
            dimensions,
            embedding_field_type=embedding_field_type,
            max_in_flight_batches=settings.upload_max_in_flight_batches,
        )
    sharded_dynamic_arrays: Optional[List[Dict[str, npz_util.StreamingArray]]] = None
    if uploader is not None:
        dynamic_export = get_dynamic_embedding_export(
            checkpoint_path,
            dimensions,
            read_chunk_bytes=read_chunk_bytes,
            quant_format=quant_format,
            on_values=uploader.write,
        )
    else:
        part_arrays, dynamic_meta = get_sharded_dynamic_embedding_export(
            checkpoint_path,
            dimensions,
            read_chunk_bytes=read_chunk_bytes,
            quant_format=quant_format,
            max_num_parts=int(settings.max_num_parts),
        )
        if len(part_arrays) > 1:
            sharded_dynamic_arrays = part_arrays
            dynamic_export = (part_arrays[0], dynamic_meta)
        else:
            dynamic_export = (
                part_arrays[0] if part_arrays else {},
                dynamic_meta,
            )
    missing_tables = expected_dynamic - dynamic_export[1].keys()
    if missing_tables:
        raise ValueError(
            "dynamic embedding checkpoint is missing tables: "
            + ", ".join(sorted(missing_tables))
        )
    total_records = sum(meta["shape"][0] for meta in dynamic_export[1].values())
    logger.info(
        "Distributed embedding export: dynamic_tables=%s rows=%s "
        "read_chunk_size_mb=%s feature_store_upload=%s",
        len(dynamic_export[1]),
        total_records,
        settings.read_chunk_size_mb,
        uploader is not None,
    )

    features = cast(List[BaseFeature], model.features)
    try:
        _restore_export_sparse_state(
            model, checkpoint_path, set(dimensions), set(dynamic_export[1])
        )
        sparse_arrays, dynamic_arrays, embedding_meta, feature_meta = (
            _get_sparse_embedding_tensor(
                model,
                checkpoint_path,
                embedding_infos,
                bag_infos,
                features,
                dynamic_export=dynamic_export,
                rank=0,
            )
        )
        dense_device, mixed_precision = _resolve_dense_export_device(pipeline_config)
        sparse_dir = os.path.join(save_dir, "sparse")
        os.makedirs(sparse_dir, exist_ok=True)
        npz_util.savez_streaming(
            os.path.join(sparse_dir, "sparse_embeddings-00-of-01.npz"), sparse_arrays
        )
        export_dense_model(
            pipeline_config,
            model,
            checkpoint_path,
            save_dir,
            dense_device,
            data_input_path=data_input_path,
            mixed_precision=mixed_precision,
        )
        if uploader is not None:
            zch_tables = {
                name
                for name, meta in embedding_meta.items()
                if meta.get("is_dynamic") and name not in dynamic_export[1]
            }
            if zch_tables:
                logger.warning(
                    "FeatureStore full export uploads only native dynemb tables; "
                    "ZCH tables remain NPZ-only: %s",
                    ", ".join(sorted(zch_tables)),
                )
            uploader.start(total_records=total_records)
        if sharded_dynamic_arrays is not None:
            _save_sharded_dynamic_embedding_npz(
                sparse_dir,
                sharded_dynamic_arrays,
                dynamic_arrays,
                embedding_meta,
                set(dynamic_export[1]),
            )
        elif dynamic_arrays:
            npz_util.savez_streaming(
                os.path.join(sparse_dir, "sparse_dynamic_embedding-00-of-01.npz"),
                dynamic_arrays,
            )
        if uploader is not None:
            uploader.close()
    except BaseException:
        if uploader is not None:
            uploader.close(raise_on_error=False)
        raise

    for name in ("sparse_embeddings-00-of-01.json", "sparse_embedding.json"):
        with open(os.path.join(sparse_dir, name), "w") as output:
            json.dump(embedding_meta, output, indent=4)
    with open(os.path.join(sparse_dir, "sparse_features.json"), "w") as output:
        json.dump(feature_meta, output, indent=4)

    _write_export_metadata(
        pipeline_config,
        cast(List[BaseFeature], model.features),
        save_dir,
        assets,
        additional_export_config,
        config_asset_dir=config_asset_dir,
    )
    logger.info("Completed distributed embedding export to %s", save_dir)


def _write_dynamic_npz_worker(
    path: str,
    arrays: Dict[str, Any],
    error_queue: "mp.SimpleQueue[Tuple[str, str, str]]",
) -> None:
    """Write one dynamic embedding NPZ part in a forked child process."""
    # NOTE: worker must stay CPU/NumPy-only; the parent may hold a live CUDA context.
    try:
        npz_util.savez_streaming(path, arrays)
    except BaseException as exc:
        error_queue.put((type(exc).__name__, str(exc), traceback.format_exc()))
        raise


def _cleanup_dynamic_npz_artifacts(sparse_dir: str, paths: List[str]) -> None:
    """Remove published dynamic NPZ shards and any orphaned staging files."""
    candidates = list(paths) + glob.glob(
        os.path.join(sparse_dir, "sparse_dynamic_embedding-*.npz.part.*")
    )
    for path in candidates:
        try:
            os.unlink(path)
        except OSError:
            pass


def _save_sharded_dynamic_embedding_npz(
    sparse_dir: str,
    sharded_dynamic_arrays: List[Dict[str, npz_util.StreamingArray]],
    dynamic_arrays: Dict[str, Any],
    embedding_meta: Dict[str, Any],
    native_dynamic_names: Set[str],
) -> None:
    """Write sharded dynamic embedding NPZ files in parallel across processes.

    Native dynamic tables carry their respective checkpoint shard streams per
    part, and in-memory ZCH tables are sliced evenly across all parts so every
    ``sparse_dynamic_embedding-XX-of-YY.npz`` shard exposes the full
    key/value/score entry contract expected by the serving loader.
    """
    num_parts = len(sharded_dynamic_arrays)
    part_dicts: List[Dict[str, Any]] = [
        dict(sharded_dynamic_arrays[part_idx]) for part_idx in range(num_parts)
    ]
    for name, meta in embedding_meta.items():
        if not meta.get("is_dynamic") or name in native_dynamic_names:
            continue
        key_arr = dynamic_arrays[meta["key_name"]]
        val_arr = dynamic_arrays[meta["value_name"]]
        score_arr = dynamic_arrays[meta["score_name"]]
        if not isinstance(key_arr, np.ndarray):
            key_arr = key_arr.detach().cpu().numpy()
        if not isinstance(val_arr, np.ndarray):
            val_arr = val_arr.detach().cpu().numpy()
        if not isinstance(score_arr, np.ndarray):
            score_arr = score_arr.detach().cpu().numpy()
        total_rows = int(key_arr.shape[0])
        for part_idx in range(num_parts):
            start = (total_rows * part_idx) // num_parts
            end = (total_rows * (part_idx + 1)) // num_parts
            part_dicts[part_idx][meta["key_name"]] = key_arr[start:end]
            part_dicts[part_idx][meta["value_name"]] = val_arr[start:end]
            part_dicts[part_idx][meta["score_name"]] = score_arr[start:end]
        default_name = meta.get("default_value_name")
        if default_name and default_name in dynamic_arrays:
            default_arr = dynamic_arrays[default_name]
            if not isinstance(default_arr, np.ndarray):
                default_arr = default_arr.detach().cpu().numpy()
            part_dicts[0][default_name] = default_arr

    width = max(2, len(str(num_parts)))
    paths = [
        os.path.join(
            sparse_dir,
            f"sparse_dynamic_embedding-{part_idx:0{width}d}-of-{num_parts:0{width}d}.npz",
        )
        for part_idx in range(num_parts)
    ]

    if "fork" not in mp.get_all_start_methods():
        logger.info(
            "Multiprocessing 'fork' start method unavailable; writing %s dynamic "
            "NPZ parts sequentially.",
            num_parts,
        )
        try:
            for path, arrays in zip(paths, part_dicts):
                npz_util.savez_streaming(path, arrays)
        except BaseException:
            _cleanup_dynamic_npz_artifacts(sparse_dir, paths)
            raise
        return

    ctx = mp.get_context("fork")
    error_queue: mp.SimpleQueue[Tuple[str, str, str]] = ctx.SimpleQueue()
    processes = []
    try:
        for path, arrays in zip(paths, part_dicts):
            proc = ctx.Process(
                target=_write_dynamic_npz_worker,
                args=(path, arrays, error_queue),
            )
            proc.start()
            processes.append(proc)
        for proc in processes:
            proc.join()
    except BaseException:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        for proc in processes:
            proc.join()
        _cleanup_dynamic_npz_artifacts(sparse_dir, paths)
        raise

    failed = [proc.exitcode for proc in processes if proc.exitcode != 0]
    if failed:
        _cleanup_dynamic_npz_artifacts(sparse_dir, paths)
        if not error_queue.empty():
            exc_type, exc_msg, exc_tb = error_queue.get()
            raise RuntimeError(
                f"Dynamic embedding NPZ worker failed with {exc_type}: {exc_msg}\n"
                f"{exc_tb}"
            )
        raise RuntimeError(
            f"Dynamic embedding NPZ worker exited with non-zero code: {failed[0]}"
        )


def _restore_export_sparse_state(
    model: nn.Module,
    checkpoint_path: str,
    table_names: Set[str],
    dynamic_names: Set[str],
) -> None:
    """Restore ordinary sparse weights and ZCH buffers on CPU for export.

    Dynamic table weights remain on meta; their checkpoint files are consumed
    separately by the streaming writer. Ordinary sparse and ZCH state retain
    their existing in-memory export behavior. Restored ZCH bindings are sorted;
    unused output-segment buffers stay on meta and export checks row bounds.
    """
    mch_prefixes = tuple(
        f"{name}."
        for name, module in model.named_modules()
        if isinstance(module, MCHManagedCollisionModule)
    )
    sparse_state = {}
    for name, value in model.state_dict().items():
        table_name = (
            checkpoint_util.remap_input_tile_user_key(name[: -len(".weight")])
            if name.endswith(".weight")
            else ""
        )
        is_weight = table_name in table_names and table_name not in dynamic_names
        is_mch_buffer = name.startswith(mch_prefixes) and not name.endswith(
            "._output_segments_tensor"
        )
        if is_weight or is_mch_buffer:
            sparse_state[name] = torch.empty_like(value, device="cpu")
    if not sparse_state:
        return
    planner = checkpoint_util.PartialLoadPlanner()
    checkpoint_util.load(
        sparse_state,
        checkpoint_id=os.path.join(checkpoint_path, "model"),
        planner=planner,
    )
    if planner.skipped_keys:
        raise RuntimeError(
            "sparse export checkpoint is missing states: "
            + ", ".join(sorted(planner.skipped_keys))
        )
    for name, value in sparse_state.items():
        module_path, _, state_name = name.rpartition(".")
        module = model.get_submodule(module_path)
        if state_name in module._parameters:
            parameter = cast(nn.Parameter, module._parameters[state_name])
            module._parameters[state_name] = nn.Parameter(
                value, requires_grad=parameter.requires_grad
            )
        else:
            module._buffers[state_name] = value
    for module in model.modules():
        if isinstance(module, MCHManagedCollisionModule):
            for metadata_name in module._mch_metadata:
                module._mch_metadata[metadata_name] = module._buffers[
                    f"_mch_{metadata_name}"
                ]
            module._sort_mch_buffers()


class _SparseMarkCapture(Interpreter):
    """FX interpreter that records fx-marked sparse group outputs."""

    def __init__(
        self,
        module: torch.nn.Module,
        sparse_kts: Dict[str, KeyedTensor],
        seq_jts: Dict[str, JaggedTensor],
    ) -> None:
        super().__init__(module)
        self._sparse_kts = sparse_kts
        self._seq_jts = seq_jts

    def call_function(
        self, target: Target, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        """Capture mark arguments, then execute the node as usual."""
        if target is fx_mark_keyed_tensor and not kwargs.get("is_dense", False):
            self._sparse_kts[args[0]] = args[1]
        elif target is fx_mark_seq_ec_jt:
            jt = args[1]
            if len(args) > 2:
                jt = JaggedTensor(
                    values=jt.values(), lengths=jt.lengths(), weights=args[2]
                )
            self._seq_jts[args[0]] = jt
        return super().call_function(target, args, kwargs)


def _run_dense_graph_sanity_check(
    model: torch.nn.Module,
    full_graph: torch.fx.Graph,
    gm: torch.fx.GraphModule,
    data: Dict[str, torch.Tensor],
    device: torch.device,
    mixed_precision: Optional[str] = None,
) -> Tuple[Dict[str, KeyedTensor], Dict[str, JaggedTensor]]:
    """Run the pre-surgery graph once before scripting or AOTI export.

    Executes the full graph via an Interpreter to validate that the model
    runs end-to-end on the warm-up batch and returns captured sparse outputs.
    The pruned-graph forward is skipped to avoid OOM on large models.
    """
    sparse_kts: Dict[str, KeyedTensor] = {}
    seq_jts: Dict[str, JaggedTensor] = {}
    capture_gm = torch.fx.GraphModule(model, copy.deepcopy(full_graph))
    autocast_dtype = (
        acc_utils.mixed_precision_to_dtype(mixed_precision)
        if device.type == "cuda"
        else None
    )
    with (
        torch.no_grad(),
        torch.amp.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ),
    ):
        _SparseMarkCapture(capture_gm, sparse_kts, seq_jts).run(data, device)
    return sparse_kts, seq_jts


def _isolate_kafka_export_group(input_path: str) -> str:
    """Rewrite a kafka URI's group.id to an export-isolated group.

    The dense export reads one warm-up batch from the input. When that input
    is the live training Kafka topic, subscribing with the training group.id
    would join the training consumer group and rebalance it on every export.
    Swap group.id to an isolated export group so the training group is never
    disturbed; non-kafka inputs are returned unchanged.

    Args:
        input_path: Original input path, possibly a kafka:// URI.

    Returns:
        input_path with the kafka group.id replaced by an isolated export
        group, or the input unchanged for non-kafka URIs.
    """
    parsed = urlparse(input_path)
    if parsed.scheme != "kafka":
        return input_path
    params = dict(parse_qsl(parsed.query))
    gid = params.get("group.id")
    if not gid:
        return input_path
    params["group.id"] = f"{gid}__dense_export"
    return urlunparse(parsed._replace(query=urlencode(params)))


def _ensure_min_export_batch_rows(
    data: Dict[str, torch.Tensor],
    features: List[BaseFeature],
) -> Dict[str, torch.Tensor]:
    """Duplicate single-row AOT warm-up batches so item batch dim >= 2."""
    user_feats = {f.name for f in features if f.is_user_feat}
    hsk_feats = set(get_hard_search_input_tile_features(features).keys())
    is_tiled = acc_utils.is_input_tile()
    is_online = acc_utils.is_input_tile_3_online()
    preserve_user_1 = is_tiled and is_online

    item_rows: Optional[int] = None
    for feat in features:
        if feat.stub_type or feat.name in user_feats or feat.name in hsk_feats:
            continue
        if f"{feat.name}.lengths" in data:
            item_rows = int(data[f"{feat.name}.lengths"].numel())
            break
        if (
            not feat.is_sparse
            and not feat.is_sequence
            and f"{feat.name}.values" in data
        ):
            item_rows = int(data[f"{feat.name}.values"].size(0))
            break
    if item_rows is None:
        for key, val in data.items():
            if key.endswith("__inverse_indices") and val.dim() >= 1:
                item_rows = int(val.size(0))
                break
    if item_rows is None and not preserve_user_1:
        for feat in features:
            if feat.stub_type:
                continue
            if f"{feat.name}.lengths" in data:
                item_rows = int(data[f"{feat.name}.lengths"].numel())
                break
            if (
                not feat.is_sparse
                and not feat.is_sequence
                and f"{feat.name}.values" in data
            ):
                item_rows = int(data[f"{feat.name}.values"].size(0))
                break
    if item_rows is None and not features:
        for key, val in data.items():
            if key != "batch_size" and val.dim() >= 1:
                item_rows = int(val.size(0))
                break

    if item_rows is None or item_rows >= 2 or item_rows <= 0:
        return data

    new_data: Dict[str, torch.Tensor] = {}
    for key, val in data.items():
        if key == "batch_size":
            new_data[key] = val * 2 if preserve_user_1 else val
        elif key.endswith("__inverse_indices"):
            new_data[key] = (
                torch.cat([val, val + 1], dim=0) if val.numel() == 1 else val
            )
        else:
            prefix = key
            for suffix in (".values", ".lengths", ".weights", ".key_lengths"):
                if key.endswith(suffix):
                    prefix = key[: -len(suffix)]
                    break
            if preserve_user_1 and prefix in user_feats:
                new_data[key] = val
            elif val.dim() >= 1:
                new_data[key] = torch.cat([val, val], dim=0)
            else:
                new_data[key] = val
    return new_data


def create_dense_export_warmup_data(
    pipeline_config: EasyRecConfig,
    model: BaseModule,
    device: torch.device,
    data_input_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one warm-up batch for dense export.

    One batch from ``data_input_path`` (or ``pipeline_config.train_input_path``)
    materializes lazy-module shapes before FX tracing. Its sparse lookup
    values are zeroed so out-of-range values (e.g. a dynamicemb feature's
    64-bit FG hash) pass F.embedding_bag's strict CPU range-check -- the
    dynamicemb backend that would remap them is GPU/DMP-only, and the
    warm-up's lookup values are discarded anyway (real weights are loaded
    by the caller before finalizing).

    Args:
        pipeline_config: pipeline config whose data_config / train_input_path
            drive the warm-up dataloader.
        model: model to export; its features feed the dataloader.
        device: device the batch is moved to.
        data_input_path: optional warm-up input override; when unset the
            training input is used with an export-isolated Kafka group.

    Returns:
        The warm-up batch as a model-input dict.
    """
    input_path = data_input_path or pipeline_config.train_input_path
    if not input_path:
        raise ValueError("data input path should be specified.")
    if data_input_path is None:
        # isolate the export's Kafka group when falling back to train_input_path
        input_path = _isolate_kafka_export_group(input_path)
    data_config = copy.deepcopy(pipeline_config.data_config)
    if acc_utils.is_aot():
        inference_batch_size = max(
            2,
            min(
                config_util.get_inference_batch_size(data_config),
                acc_utils.get_max_export_batch_size(),
            ),
        )
        config_util.set_inference_batch_size(data_config, inference_batch_size)
    data_config.num_workers = 1
    features = cast(List[BaseFeature], model.features)
    with acc_utils.export_env_scope(world_size=1, rank=0):
        dataloader = create_dataloader(
            data_config,
            features,
            input_path,
            mode=Mode.PREDICT,
        )
    batch = next(iter(dataloader))
    batch = batch.to(device)
    for kjt in batch.sparse_features.values():
        kjt.values().zero_()
    data = batch.to_dict(sparse_dtype=torch.int64)
    if acc_utils.is_aot():
        data = _ensure_min_export_batch_rows(data, features)
    return data


def _shrink_sparse_embedding_tables(model: nn.Module) -> None:
    """Shrink sparse lookup tables to one row in place.

    The dense export never consumes sparse table values: warm-up input ids
    are zeroed, the sparse lookups are cut out of the traced graph, and
    their parameters are pruned before the caller loads real weights. But
    ``init_parameters`` materializes every meta parameter at full shape
    first, so dynamicemb / zch tables (100M+ rows) -- plus the zch-sized
    MCH buffers -- can exhaust host memory and get the process OOM-killed
    before the pruning ever runs.

    Replace each sparse table weight with a same-dtype 1-row parameter
    and each zch-sized MCH buffer (_mch_sorted_raw_ids,
    _mch_remapped_ids_mapping and the _mch_<metadata> eviction buffers)
    with a 1-row buffer. The zeroed warm-up batch looks up only id 0, and
    it lands on row 0 because _mch_sorted_raw_ids is zeroed (so id 0 hits
    the match branch at index 0) and _mch_remapped_ids_mapping is zeroed
    (so the match maps to row 0) -- not merely because zch_size is 1.
    Non-matching ids fall to _output_global_offset + zch_size - 1, which
    equals row 0 only because the export twin is unsharded
    (_output_global_offset == 0); a sharded twin would send them past the
    single row. Shape matching is avoided: sentinels like _mch_slots and
    _delimiter are (1,)-shaped but carry zch_size, and
    _output_segments_tensor is fixed-length 1025.

    Args:
        model: export-side model, mutated in place before its meta
            parameters are materialized.
    """
    for module in model.modules():
        if isinstance(module, EmbeddingBagCollection):
            tables = list(module.embedding_bags.values())
        elif isinstance(module, EmbeddingCollection):
            tables = list(module.embeddings.values())
        else:
            tables = None
        if tables is not None:
            for table in tables:
                weight = cast(torch.Tensor, table.weight)
                # zeros, not empty: if the model is already materialized,
                # init_parameters skips it and uninitialized memory would
                # flow through the warm-up and sanity forwards.
                table.weight = nn.Parameter(
                    torch.zeros(
                        (1, weight.shape[1]),
                        dtype=weight.dtype,
                        device=weight.device,
                    ),
                    requires_grad=weight.requires_grad,
                )
        elif isinstance(module, MCHManagedCollisionModule):
            zch_size = module._zch_size
            if zch_size <= 1:
                continue
            module._zch_size = 1

            # Select the zch-sized buffers by name: the shape heuristic
            # catches the (1,)-shaped _mch_slots sentinel when zch_size==2
            # and the fixed-length-1025 _output_segments_tensor when
            # zch_size is 1025/1026. In eval mode only remap() runs, and
            # with zch_size=1 it maps every id to row 0.
            def _shrink_buffer(buffer: torch.Tensor) -> torch.Tensor:
                return torch.zeros(
                    [1] + list(buffer.shape[1:]),
                    dtype=buffer.dtype,
                    device=buffer.device,
                )

            for name in ["_mch_sorted_raw_ids", "_mch_remapped_ids_mapping"]:
                module._buffers[name] = _shrink_buffer(module._buffers[name])
            # _init_metadata_buffers caches a reference to each eviction
            # buffer in _mch_metadata; refresh it alongside the buffer so
            # the module state stays self-consistent.
            for metadata_name in module._mch_metadata:
                name = f"_mch_{metadata_name}"
                module._buffers[name] = _shrink_buffer(module._buffers[name])
                module._mch_metadata[metadata_name] = module._buffers[name]


def build_dense_graph_module(
    model: BaseModule,
    data: Dict[str, Any],
    device: torch.device,
    mixed_precision: Optional[str] = None,
) -> Tuple[torch.fx.GraphModule, torch.fx.Graph, Dict[str, Any]]:
    """Trace the model and rewrite it into the serving-style dense graph.

    Runs a pre-trace warm-up forward to materialize lazy modules, traces the
    full graph, rewrites the sparse and sequence embedding lookups into
    serving-fed input placeholders, and prunes the now-unused embedding
    parameters. The graph module's parameters are freshly initialized on
    ``device``; the caller loads the real weights before finalizing.

    Args:
        model: model to export, switched to inference mode in place.
        data: warm-up batch dict (see create_dense_export_warmup_data).
        device: device the traced graph module lives on.
        mixed_precision: optional ``"BF16"``, ``"FP16"``, or None.

    Returns:
        Tuple of (gm, full_graph, dense_graph_config): the rewritten dense
        graph module, the pre-surgery graph (kept for the sanity check), and
        the dense_meta config mapping placeholder names to serving embedding
        names.
    """
    model.set_is_inference(True)
    model.eval()

    # Materialize lazy modules before FX tracing. Some modules build
    # submodules from concrete tensor shapes on their first forward; during
    # FX trace those shapes become Proxy objects and cannot construct
    # Parameters.
    logger.info("running pre-trace warm-up for dense export on %s...", device)
    # Shrink sparse tables to 1 row before materialization: their values are
    # never used by the dense graph (pruned after surgery), and full-size
    # dynamicemb / zch tables can OOM the host before the pruning runs.
    _shrink_sparse_embedding_tables(model)
    # Materialize meta params; real weights are loaded by the caller.
    init_parameters(model, device)
    model.to(device)
    autocast_dtype = (
        acc_utils.mixed_precision_to_dtype(mixed_precision)
        if device.type == "cuda"
        else None
    )
    with (
        torch.no_grad(),
        torch.amp.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ),
    ):
        model(data, device=device)

    leaf_modules = (
        _get_sparse_embedding_leaf_module_names(model)
        + _get_dense_embedding_leaf_module_names(model)
        + _get_untraceable_leaf_module_names(model)
    )
    tracer = Tracer(leaf_modules=leaf_modules)
    full_graph = tracer.trace(model)

    logger.info("collecting sparse attrs statically for dense export...")
    sparse_attrs = {}
    for node in list(full_graph.nodes):
        if node.op != "call_function" or node.target != fx_mark_keyed_tensor:
            continue
        name = node.args[0]
        if node.kwargs.get("is_dense", False):
            continue
        node_kt = node.args[1]
        node_kt_kwargs = getattr(node_kt, "kwargs", {})
        keys = node_kt_kwargs.get("keys")
        length_per_key = node_kt_kwargs.get("length_per_key")
        need_infer_attrs = (
            keys is None
            or length_per_key is None
            or _is_fx_node(keys)
            or _is_fx_node(length_per_key)
        )
        if need_infer_attrs:
            source_module = _resolve_keyed_tensor_source_module(model, node_kt)
            inferred_attrs = (
                _infer_keyed_tensor_attrs_from_module(source_module)
                if source_module is not None
                else None
            )
            if inferred_attrs is not None:
                keys, length_per_key = inferred_attrs
        if (
            keys is None
            or length_per_key is None
            or _is_fx_node(keys)
            or _is_fx_node(length_per_key)
        ):
            raise RuntimeError(
                "Dense export cannot statically infer KeyedTensor attrs "
                f"for feature group [{name}]."
            )
        sparse_attrs[name + "__keys"] = keys
        sparse_attrs[name + "__length_per_key"] = length_per_key

    logger.info("exporting dense model on %s...", device)
    gm, dense_graph_config = _rewrite_dense_serving_graph(
        full_graph, model, sparse_attrs, device
    )
    return gm, full_graph, dense_graph_config


def _classify_confirmed_feature_side(
    feature: BaseFeature, hard_search_features: Dict[str, str]
) -> Optional[str]:
    """Classify a feature as confirmed 'user' or 'item' for tile-size inference."""
    if feature.stub_type or feature.name in hard_search_features:
        return None
    try:
        side_inputs = feature.side_inputs
    except InvalidFgInputError:
        side_inputs = []
    has_side = any(side in ("user", "item") for side, _ in side_inputs)
    if feature._is_user_feat is None and not has_side:
        return None
    return "user" if feature.is_user_feat else "item"


def _collect_normal_export_tile_input_keys(
    features: List[BaseFeature],
) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
    """Collect confirmed user and item placeholder keys for normal export."""
    if not acc_utils.is_input_tile() or not features:
        return None, None
    hard_search_features = get_hard_search_input_tile_features(features)
    user_keys: Set[str] = set()
    item_keys: Set[str] = set()
    for feature in features:
        side = _classify_confirmed_feature_side(feature, hard_search_features)
        if side is None:
            continue
        key = (
            f"{feature.name}.lengths"
            if (feature.is_sparse or feature.is_sequence)
            else f"{feature.name}.values"
        )
        if side == "user":
            user_keys.add(key)
        else:
            item_keys.add(key)
    for seq_name in set(hard_search_features.values()):
        item_keys.add(f"{seq_name}__inverse_indices")
    return user_keys, item_keys


def _collect_dense_export_tile_input_keys(
    model: BaseModule, dense_graph_config: Dict[str, Any]
) -> Tuple[Set[str], Set[str]]:
    """Collect confirmed user and item placeholder keys for dense export."""
    features = list(cast(List[BaseFeature], getattr(model, "features", []) or []))
    name_to_feature = {f.name: f for f in features}
    hard_search_features = (
        get_hard_search_input_tile_features(features) if features else {}
    )
    user_keys: Set[str] = set()
    item_keys: Set[str] = set()

    for key, entries in dense_graph_config.items():
        if key == "sequence__ec":
            for entry in entries or []:
                if not entry.endswith("__lengths"):
                    continue
                raw_name = entry[: -len("__lengths")].split("@", 1)[0]
                feat = name_to_feature.get(raw_name)
                if feat is None:
                    continue
                side = _classify_confirmed_feature_side(feat, hard_search_features)
                if side == "user":
                    user_keys.add(entry)
                elif side == "item":
                    item_keys.add(entry)
        elif acc_utils.is_input_tile_user_keyed_tensor(key):
            user_keys.add(key)
        else:
            raw_names = [
                item[: -len("__ebc")].split("@", 1)[0]
                for item in (entries or [])
                if item.endswith("__ebc")
            ]
            if not raw_names or any(r not in hard_search_features for r in raw_names):
                item_keys.add(key)

    for feat in features:
        if (feat.is_sparse or feat.is_sequence) and not feat.is_passthrough:
            continue
        side = _classify_confirmed_feature_side(feat, hard_search_features)
        key = f"{feat.name}.lengths" if feat.is_passthrough else f"{feat.name}.values"
        if side == "user":
            user_keys.add(key)
        elif side == "item":
            item_keys.add(key)

    for seq_name in set(hard_search_features.values()):
        item_keys.add(f"{seq_name}__inverse_indices")

    return user_keys, item_keys


def finalize_dense_export(
    model: BaseModule,
    full_graph: torch.fx.Graph,
    gm: torch.fx.GraphModule,
    data: Dict[str, Any],
    device: torch.device,
    save_dir: str,
    dense_graph_config: Dict[str, Any],
    dense_model_traced: Optional[torch.fx.GraphModule] = None,
    mixed_precision: Optional[str] = None,
) -> torch.fx.GraphModule:
    """Sanity-check and script or AOTI-compile a dense graph carrying final weights.

    Runs the rewritten graph once on serving-style inputs rebuilt from the
    warm-up batch (so graph surgery or KeyedTensor regroup errors surface at
    export time instead of at serving time), then writes dense_meta.json,
    the graph dumps and either ``aoti/aoti_model.pt2`` (under ``is_aot()``) or
    ``scripted_model.pt`` under ``save_dir``.

    FX tracing patches ``torch.nn.Module.__call__`` process-wide for its
    duration, so it is not safe to run concurrently with eager forwards.
    Callers that export from a background thread (the online dense export)
    trace once up front and pass the result via ``dense_model_traced``,
    reusing it across versions; the traced module shares ``gm``'s parameters,
    so reloading ``gm``'s weights is reflected without re-tracing. When no
    traced module is supplied -- the standalone, single-threaded CLI path --
    it is traced here.

    Args:
        model: model the dense graph was traced from.
        full_graph: pre-surgery graph captured by build_dense_graph_module.
        gm: rewritten dense graph module with final weights loaded.
        data: warm-up batch dict.
        device: device of ``gm``.
        save_dir: directory the export artifacts are written to.
        dense_graph_config: dense_meta config from build_dense_graph_module.
        dense_model_traced: pre-traced ``gm`` to export/script; traced here if None.
        mixed_precision: optional ``"BF16"``, ``"FP16"``, or None.

    Returns:
        The traced module, so a caller can reuse it across exports without
        re-tracing.
    """
    graph_dir = os.path.join(save_dir, "graph")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(graph_dir, exist_ok=True)

    is_aot = acc_utils.is_aot()
    if is_aot:
        sparse_kts, seq_jts = _run_dense_graph_sanity_check(
            model, full_graph, gm, data, device, mixed_precision=mixed_precision
        )
    else:
        _run_dense_graph_sanity_check(
            model, full_graph, gm, data, device, mixed_precision=mixed_precision
        )
        sparse_kts, seq_jts = {}, {}

    with open(os.path.join(graph_dir, "gm_full.graph"), "w") as f:
        f.write(str(full_graph))
    with open(os.path.join(save_dir, "dense_meta.json"), "w") as f:
        json.dump(dense_graph_config, f, indent=4)
    with open(os.path.join(graph_dir, "gm_dense.graph"), "w") as f:
        f.write(str(gm.graph))

    if dense_model_traced is None:
        dense_model_traced = symbolic_trace(gm)
        if isinstance(dense_model_traced, torch.fx.GraphModule):
            eliminate_dense_dead_code(dense_model_traced.graph)
            dense_model_traced.recompile()

    if is_aot:
        aot_utils.export_distributed_dense_model_aot(
            model=model,
            dense_model_traced=dense_model_traced,
            data=data,
            sparse_kts=sparse_kts,
            seq_jts=seq_jts,
            dense_graph_config=dense_graph_config,
            save_dir=save_dir,
            device=device,
            mixed_precision=mixed_precision,
        )
        return dense_model_traced

    with open(os.path.join(save_dir, "gm_dense.code"), "w") as f:
        f.write(dense_model_traced.code)
    user_input_keys, item_input_keys = _collect_dense_export_tile_input_keys(
        model, dense_graph_config
    )
    opt_gm = optimize_fx_graph(
        dense_model_traced,
        emit_jit_anchors=True,
        user_input_keys=user_input_keys,
        item_input_keys=item_input_keys,
    )
    with open(os.path.join(save_dir, "gm_dense_opt.code"), "w") as f:
        f.write(opt_gm.code)
    dense_model_scripted = torch.jit.script(opt_gm)
    dense_model_scripted.save(os.path.join(save_dir, "scripted_model.pt"))
    return dense_model_traced


def export_dense_model(
    pipeline_config: EasyRecConfig,
    model: BaseModule,
    checkpoint_path: Optional[str],
    save_dir: str,
    device: torch.device,
    data_input_path: Optional[str] = None,
    mixed_precision: Optional[str] = None,
) -> None:
    """Export only the dense model from a checkpoint on ``device``.

    Args:
        pipeline_config: Pipeline configuration for input and export settings.
        model: Model instance to trace into a dense serving graph.
        checkpoint_path: Path to the checkpoint storing dense weights.
        save_dir: Destination directory for the exported dense artifacts.
        device: Target device for graph building, restoration, and export.
        data_input_path: Optional override path for warm-up batch reading.
        mixed_precision: Optional mixed precision mode for dense AOTI export.
    """
    if not checkpoint_path:
        raise ValueError("checkpoint path should be specified.")
    if acc_utils.is_aot() and device.type != "cuda":
        raise ValueError("AOTI dense export requires a CUDA device.")

    data = create_dense_export_warmup_data(
        pipeline_config,
        model,
        device,
        data_input_path,
    )
    gm, full_graph, dense_graph_config = build_dense_graph_module(
        model, data, device, mixed_precision=mixed_precision
    )
    checkpoint_util.restore_model(
        checkpoint_path,
        gm,
        error_on_missing_keys=True,
        use_dense_ema=config_util.use_dense_ema(
            pipeline_config.export_config,
            pipeline_config.train_config,
        ),
        load_dynamicemb=False,
    )
    finalize_dense_export(
        model,
        full_graph,
        gm,
        data,
        device,
        save_dir,
        dense_graph_config,
        mixed_precision=mixed_precision,
    )


def _get_sparse_table_to_embedding_info(
    model: nn.Module,
) -> Tuple[Dict[str, BaseEmbeddingConfig], Dict[str, BaseEmbeddingConfig]]:
    """Collect sparse embedding configs keyed by state-dict-style table FQN."""
    table_to_embedding_bag_info: Dict[str, BaseEmbeddingConfig] = dict()
    table_to_embedding_info: Dict[str, BaseEmbeddingConfig] = dict()
    q = Queue()
    q.put(("", model))
    while not q.empty():
        child_path, m = q.get()
        if isinstance(m, EmbeddingBagCollectionInterface):
            embedding_configs = m.embedding_bag_configs()
            for t in embedding_configs:
                table_fqn = ".".join(
                    filter(None, (child_path, "embedding_bags", t.name))
                )
                table_to_embedding_bag_info[table_fqn] = t

        elif isinstance(m, EmbeddingCollectionInterface):
            embedding_configs = m.embedding_configs()
            for t in embedding_configs:
                table_fqn = ".".join(filter(None, (child_path, "embeddings", t.name)))
                table_to_embedding_info[table_fqn] = t
        else:
            for name, child in m.named_children():
                if child_path == "":
                    q.put((name, child))
                else:
                    q.put((f"{child_path}.{name}", child))

    return table_to_embedding_bag_info, table_to_embedding_info


def _remove_torch_prefix(src: str) -> str:
    prefix = "torch."
    if src.startswith(prefix):
        return src[len(prefix) :]
    return src


def _value_nbytes(values: Any) -> int:
    if hasattr(values, "nbytes"):
        return int(values.nbytes)
    return int(values.numel() * values.element_size())


def _prepare_sparse_export_values(
    values: Any, emb_dim: int, emb_name: str
) -> Tuple[Any, Dict[str, Any]]:
    shape = list(values.shape)
    if len(shape) != 2 or shape[1] != emb_dim:
        raise ValueError(
            f"Expected a 2D sparse embedding tensor with dim={emb_dim}, "
            f"got shape={shape}"
        )

    quant_format = acc_utils.distributed_sparse_quant_format()
    if not quant_format:
        return values, {
            "dimension": emb_dim,
            "dtype": _remove_torch_prefix(str(values.dtype)),
            "memory": _value_nbytes(values),
            "shape": shape,
        }

    quantized_values = quant_util.distributed_quantize_embeddings(
        values,
        emb_dim=emb_dim,
        emb_name=emb_name,
        quant_format=quant_format,
    )
    return quantized_values, {
        "dimension": emb_dim,
        "dtype": quant_format,
        "storage_dtype": quant_util.DISTRIBUTED_SPARSE_QUANT_STORAGE_DTYPE,
        "storage_shape": list(quantized_values.shape),
        "row_bytes": int(quantized_values.shape[1]),
        "memory": int(quantized_values.nbytes),
        "shape": shape,
        "quant": {
            "enabled": True,
            "format": quant_format,
            "scale_offset_dtype": "float16",
            "output_dtype": "float16",
        },
    }


def _get_zch_export_tables(
    model: nn.Module, emb_name_to_emb_dim: Dict[str, int]
) -> Dict[str, MCHManagedCollisionModule]:
    """Collect ZCH modules keyed by the export name of the table they remap.

    Args:
        model: model to walk, sharded or not.
        emb_name_to_emb_dim: export name to dim of all sparse tables.

    Returns:
        Dict {export table name -> ZCH module}.
    """
    zch_tables: Dict[str, MCHManagedCollisionModule] = {}
    for zch_table in iter_zch_tables(model):
        mch = zch_table.mc_module
        if not isinstance(mch, MCHManagedCollisionModule):
            raise ValueError(
                f"unsupported managed collision module {type(mch).__name__} of "
                f"table {zch_table.table_name} in {zch_table.wrapper_fqn}."
            )
        export_emb_name = checkpoint_util.remap_input_tile_user_key(zch_table.table_fqn)
        if export_emb_name not in emb_name_to_emb_dim:
            raise ValueError(
                f"zch table {zch_table.table_name} in {zch_table.wrapper_fqn} has "
                f"no matching sparse embedding config, tried {export_emb_name}."
            )
        zch_tables[export_emb_name] = mch
    return zch_tables


def _zch_table_to_dynamic(
    mch: MCHManagedCollisionModule,
    weight: torch.Tensor,
    shard_offset: int,
    emb_name: str,
) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor, np.ndarray]:
    """Materialize the raw id to embedding binding of one ZCH table shard.

    ZCH remaps raw feature ids to compact table rows inside the model, but
    serving looks embeddings up by raw id, so a ZCH table is exported as a
    dynamic table whose keys are the raw ids kept by the ZCH module.

    ZCH reserves its last row as the embedding of every id it does not hold, and
    that row is trained on all such ids, so it is exported as the default value
    of the dynamic table instead of being dropped with the unused rows.

    The rows are selected on the weight's device and only the selected rows are
    copied to host; copying the whole shard to host first would need a second
    table-sized host array for the indexed rows.

    Args:
        mch: ZCH module holding the raw id to row mapping of this shard.
        weight: embedding rows of this shard.
        shard_offset: global row offset of this shard.
        emb_name: export table name, for error messages.

    Returns:
        keys: raw ids in the module's stored order.
        values: embedding row per key.
        scores: eviction score per key, zero when no eviction metadata is kept.
        default_value: single embedding row served for any other key.
    """
    raw_ids = mch._buffers["_mch_sorted_raw_ids"].to(weight.device)
    remapped_ids = mch._buffers["_mch_remapped_ids_mapping"].to(weight.device)
    # LFU keeps counts only, LRU keeps last access iter only, DistanceLFU keeps
    # both; the present one maps onto the dynamic table score. Export and serving
    # do not require score semantics, so a table with no eviction metadata emits
    # a zero score per key instead of failing the export.
    score_buffer = None
    for buffer_name in ("_mch_last_access_iter", "_mch_counts"):
        score_buffer = mch._buffers.get(buffer_name)
        if score_buffer is not None:
            break
    if score_buffer is not None:
        score_buffer = score_buffer.to(weight.device)

    valid_mask = raw_ids != torch.iinfo(torch.int64).max
    keys = raw_ids[valid_mask]
    rows = remapped_ids[valid_mask] - shard_offset
    if score_buffer is not None:
        scores = score_buffer[valid_mask].to(torch.int64)
    else:
        scores = torch.zeros(keys.numel(), dtype=torch.int64, device=weight.device)
    num_rows = weight.shape[0]
    if keys.numel() > 0 and (
        int(rows.min().item()) < 0 or int(rows.max().item()) >= num_rows
    ):
        raise ValueError(
            f"zch table {emb_name} remapped row range "
            f"[{int(rows.min().item())}, {int(rows.max().item())}] is out of "
            f"its {num_rows} embedding rows at shard offset {shard_offset}."
        )
    # the row MCHManagedCollisionModule.remap() sends unmatched ids to.
    default_row = mch._output_global_offset + mch._zch_size - 1 - shard_offset
    if default_row < 0 or default_row >= num_rows:
        raise ValueError(
            f"zch table {emb_name} default row {default_row} is out of its "
            f"{num_rows} embedding rows at shard offset {shard_offset}."
        )
    return (
        keys.cpu(),
        weight.index_select(0, rows).cpu().numpy(),
        scores.cpu(),
        weight[default_row : default_row + 1].cpu().numpy(),
    )


def _get_sparse_embedding_tensor(
    model: nn.Module,
    checkpoint_path: str,
    embedding_infos: Dict[str, BaseEmbeddingConfig],
    embedding_bag_info: Dict[str, BaseEmbeddingConfig],
    features: List[BaseFeature],
    dynamic_export: Optional[
        Tuple[Dict[str, npz_util.StreamingArray], Dict[str, Dict[str, Any]]]
    ] = None,
    rank: Optional[int] = None,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
]:
    """Get embedding tensors and per-feature serving metadata for the sparse part.

    Feature pooling describes the reduction over raw FG outputs before kernel
    rewrites. Weighted SUM uses raw, unnormalized weights. Weighted MEAN divides
    by the bag's weight sum, using one when the sum is zero; unweighted MEAN
    divides by the bag length. For weighted sequences, pooling and use_weight
    describe the dense reduction. EC lookups always return unpooled rows.

    Args:
        model: Model containing ordinary sparse weights and ZCH state.
        checkpoint_path: Training checkpoint directory containing dynemb shards.
        embedding_infos: Sparse embedding table configurations keyed by FQN.
        embedding_bag_info: Sparse embedding bag configurations keyed by FQN.
        features: Original model features defining pooling and input weight use.
        dynamic_export: Pre-scanned checkpoint arrays and metadata. The arrays
            contain single-use iterators that the NPZ writer must consume once.
            When None, scan all checkpoint shards with a 64 MiB read budget and
            the quantization format selected by DIST_QUANT.
        rank: Optional rank override for single-rank export without reading
            ``os.environ["RANK"]``.

    Returns:
        out: regular sparse embedding tensors keyed by table FQN.
        dynamic_out: streaming dynamic checkpoint arrays and in-memory ZCH
            keys/values/scores, plus a default value entry per ZCH table.
        emb_meta: per-table meta (shape/dtype/memory) for ALL sparse tables.
        feat_meta: feat_name_impl -> embedding_name / pooling / use_weight
            mapping (`<feature>__ebc/__ec`, or `<feature>@<table_name>__ebc/__ec`
            when shared across multiple tables of the same collection type,
            matching `dense_meta.json`).
    """
    emb_name_to_emb_dim: Dict[str, int] = dict()
    name_to_feature = {feature.name: feature for feature in features}
    feat_name_to_pooling = dict()
    feat_name_to_use_weight = dict()

    feat_name_impl_to_emb_name = dict()
    emb_name_to_feat_name_impl = dict()

    def _shared_feature_names(
        table_infos: Dict[str, BaseEmbeddingConfig],
    ) -> Set[str]:
        table_names_by_feat: Dict[str, Set[str]] = defaultdict(set)
        for table_fqn, emb_info in table_infos.items():
            export_emb_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
            for feat_name in emb_info.feature_names:
                table_names_by_feat[feat_name].add(export_emb_name)
        return {
            feat_name
            for feat_name, table_names in table_names_by_feat.items()
            if len(table_names) > 1
        }

    shared_ec_features = _shared_feature_names(embedding_infos)
    shared_ebc_features = _shared_feature_names(embedding_bag_info)

    for table_fqn, emb_info in embedding_infos.items():
        export_emb_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
        emb_name_to_emb_dim.setdefault(export_emb_name, emb_info.embedding_dim)
        feat_name_impl_list = emb_name_to_feat_name_impl.setdefault(export_emb_name, [])
        for feat_name in emb_info.feature_names:
            feat_key = (
                f"{feat_name}@{emb_info.name}"
                if feat_name in shared_ec_features
                else feat_name
            )
            feat_name_impl = feat_key + "__ec"
            if feat_name_impl not in feat_name_impl_list:
                feat_name_impl_list.append(feat_name_impl)
            feat_name_impl_to_emb_name[feat_name_impl] = export_emb_name
            feature = name_to_feature.get(feat_name)
            if feature is not None and feature.is_sequence and feature.use_weight:
                feat_name_to_pooling[feat_name_impl] = feature.pooling_type.name
                feat_name_to_use_weight[feat_name_impl] = True
            else:
                feat_name_to_pooling[feat_name_impl] = "NONE"
                feat_name_to_use_weight[feat_name_impl] = False

    for table_fqn, emb_info in embedding_bag_info.items():
        export_emb_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
        emb_name_to_emb_dim.setdefault(export_emb_name, emb_info.embedding_dim)
        feat_name_impl_list = emb_name_to_feat_name_impl.setdefault(export_emb_name, [])
        for feat_name in emb_info.feature_names:
            if feat_name not in name_to_feature:
                raise ValueError(
                    f"sparse feature [{feat_name}] in embedding table "
                    f"[{export_emb_name}] is not found in model features."
                )
            feat_key = (
                f"{feat_name}@{emb_info.name}"
                if feat_name in shared_ebc_features
                else feat_name
            )
            feat_name_impl = feat_key + "__ebc"
            if feat_name_impl not in feat_name_impl_list:
                feat_name_impl_list.append(feat_name_impl)
            feat_name_impl_to_emb_name[feat_name_impl] = export_emb_name
            feature = name_to_feature[feat_name]
            feat_name_to_pooling[feat_name_impl] = feature.pooling_type.name
            feat_name_to_use_weight[feat_name_impl] = feature.use_weight

    out: Dict[str, Any] = {}
    dynamic_out: Dict[str, Any] = {}
    if dynamic_export is None:
        dynamic_export = get_dynamic_embedding_export(
            checkpoint_path,
            emb_name_to_emb_dim,
            read_chunk_bytes=64 * 1024 * 1024,
            quant_format=acc_utils.distributed_sparse_quant_format(),
        )
    checkpoint_arrays, checkpoint_meta = dynamic_export

    # per-table export metadata (logical shape/dtype plus optional storage info).
    emb_name_to_export_meta: Dict[str, Any] = {}
    # set of emb_names that are dynamic embedding tables (loaded from
    # checkpoint's `dynamicemb/` directory rather than model state_dict).
    dynamic_emb_names: Set[str] = set()
    # per-emb_name npz entry names for dynamic tables on this rank.
    dynamic_key_names: Dict[str, List[str]] = defaultdict(list)
    dynamic_value_names: Dict[str, List[str]] = defaultdict(list)
    dynamic_score_names: Dict[str, List[str]] = defaultdict(list)
    # zch tables serve a trained default row on key miss, plain dynamic tables
    # have no such row, so this entry is optional.
    dynamic_default_value_names: Dict[str, List[str]] = defaultdict(list)
    resolved_rank = int(os.environ.get("RANK", 0)) if rank is None else rank
    zch_tables: Dict[str, MCHManagedCollisionModule] = _get_zch_export_tables(
        model, emb_name_to_emb_dim
    )

    def _add_sparse_table(
        export_emb_name: str, weight: torch.Tensor, shard_offset: int
    ) -> None:
        emb_dim = emb_name_to_emb_dim[export_emb_name]
        mch = zch_tables.get(export_emb_name)
        if mch is None:
            export_tensor, export_meta = _prepare_sparse_export_values(
                weight.detach().cpu().numpy(), emb_dim, export_emb_name
            )
            out[export_emb_name] = export_tensor
            emb_name_to_export_meta[export_emb_name] = export_meta
            return

        # zch rows are gathered on device, so only the exported rows reach host.
        keys, values, scores, default_value = _zch_table_to_dynamic(
            mch, weight.detach(), shard_offset, export_emb_name
        )
        export_tensor, export_meta = _prepare_sparse_export_values(
            values, emb_dim, export_emb_name
        )
        # rowwise quantization makes each row self-contained, so the default row
        # decodes the same way whether or not it is quantized with the others.
        export_default_value, _ = _prepare_sparse_export_values(
            default_value, emb_dim, export_emb_name
        )
        emb_name_to_export_meta[export_emb_name] = export_meta
        logger.info(
            f"convert zch table {export_emb_name} to dynamic embedding table, "
            f"{keys.numel()} of {mch._zch_size - 1} ids exported, ids not "
            "exported are served the exported default embedding."
        )
        key_name = f"{export_emb_name}.keys"
        value_name = f"{export_emb_name}.values"
        score_name = f"{export_emb_name}.scores"
        default_value_name = f"{export_emb_name}.default_value"
        dynamic_out[key_name] = keys
        dynamic_out[value_name] = export_tensor
        dynamic_out[score_name] = scores
        dynamic_out[default_value_name] = export_default_value
        dynamic_emb_names.add(export_emb_name)
        dynamic_key_names[export_emb_name].append(key_name)
        dynamic_value_names[export_emb_name].append(value_name)
        dynamic_score_names[export_emb_name].append(score_name)
        dynamic_default_value_names[export_emb_name].append(default_value_name)

    state_values_by_emb = {}
    for name, values in model.state_dict().items():
        if not name.endswith(".weight"):
            continue
        table_fqn = name[: -len(".weight")]
        export_emb_name = checkpoint_util.remap_input_tile_user_key(table_fqn)
        # a dense weight beside the tables, such as a genrec slot projection
        # head, which the sparse export does not carry
        if export_emb_name not in emb_name_to_emb_dim:
            continue
        if export_emb_name in checkpoint_meta:
            continue
        state_values_by_emb[export_emb_name] = values

    for export_emb_name, values in state_values_by_emb.items():
        emb_dim = emb_name_to_emb_dim[export_emb_name]
        if isinstance(values, DTensor):
            raise ValueError("DTensors are not considered yet.")
        elif isinstance(values, ShardedTensor):
            _len_local_shards = len(values.local_shards())
            assert _len_local_shards in [0, 1], "other cases are not considered."

            if _len_local_shards == 1:
                for _idx, shards_meta in enumerate(values.metadata().shards_metadata):
                    placement = shards_meta.placement
                    assert placement is not None
                    if placement.rank() == resolved_rank:
                        # name = name + f"/part_{idx}_{num_shards}"
                        if list(values.shape)[-1] == emb_dim:
                            # dynamicemb may have a dummy tensor in state_dict, skip it.
                            _add_sparse_table(
                                export_emb_name,
                                values.local_tensor(),
                                shards_meta.shard_offsets[0],
                            )
                            # shard_offsets[feat_name_impl] = shards_meta.shard_offsets
        elif list(values.shape)[-1] == emb_dim:
            # dynamicemb may have a dummy tensor in state_dict, skip it.
            _add_sparse_table(export_emb_name, values, 0)
            # shard_offsets[feat_name_impl] = shards_meta.shard_offsets

    dynamic_out.update(checkpoint_arrays)
    for emb_name, export_meta in checkpoint_meta.items():
        emb_name_to_export_meta[emb_name] = export_meta
        dynamic_emb_names.add(emb_name)
        dynamic_key_names[emb_name].append(export_meta["key_name"])
        dynamic_value_names[emb_name].append(export_meta["value_name"])
        dynamic_score_names[emb_name].append(export_meta["score_name"])

    emb_meta = {}
    for emb_name, feat_name_impl_list in emb_name_to_feat_name_impl.items():
        if emb_name not in emb_name_to_export_meta:
            # table not present on this rank (e.g. sharded to other ranks)
            continue
        export_meta = emb_name_to_export_meta[emb_name]
        is_dynamic = emb_name in dynamic_emb_names
        t_meta: Dict[str, Any] = {
            "feat_name_impl": feat_name_impl_list,
            "dense": False,
            "is_dynamic": is_dynamic,
            # "shard_offsets": shard_offsets[name],
            # "pooling": feat_name_to_pooling[name],
        }
        t_meta.update(export_meta)
        if is_dynamic:
            # Entry names inside sparse_dynamic_embedding-*.npz. The serving
            # processor expects one key/value/score entry triplet and applies it
            # to all dynamic npz shards. `default_value_name` is optional and
            # only written for zch tables, absent means zeros on key miss.
            t_meta["key_dtype"] = "int64"
            t_meta["score_dtype"] = "int64"
            key_names = list(dict.fromkeys(dynamic_key_names[emb_name]))
            value_names = list(dict.fromkeys(dynamic_value_names[emb_name]))
            score_names = list(dict.fromkeys(dynamic_score_names[emb_name]))
            if len(key_names) != 1 or len(value_names) != 1 or len(score_names) != 1:
                raise ValueError(
                    f"dynamic embedding {emb_name} expects one key/value/score "
                    f"npz entry triplet, got {key_names} / {value_names} / "
                    f"{score_names}"
                )
            t_meta["key_name"] = key_names[0]
            t_meta["value_name"] = value_names[0]
            t_meta["score_name"] = score_names[0]
            default_value_names = list(
                dict.fromkeys(dynamic_default_value_names[emb_name])
            )
            if len(default_value_names) > 1:
                raise ValueError(
                    f"dynamic embedding {emb_name} expects at most one "
                    f"default value npz entry, got {default_value_names}"
                )
            if default_value_names:
                t_meta["default_value_name"] = default_value_names[0]
        emb_meta[emb_name] = t_meta

    feat_meta = {}
    for feat_name_impl, emb_name in feat_name_impl_to_emb_name.items():
        t_meta = {
            "embedding_name": emb_name,
            "pooling": feat_name_to_pooling[feat_name_impl],
            "use_weight": feat_name_to_use_weight[feat_name_impl],
        }
        feat_meta[feat_name_impl] = t_meta
    return out, dynamic_out, emb_meta, feat_meta
