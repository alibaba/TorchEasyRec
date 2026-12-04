#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    create) init_flag=" --create-if-missing" ;;
    resume) init_flag="" ;;
    *) echo "Usage: bash scripts/submit_odps_keeper.sh {create|resume} [pai submit flags]" >&2; exit 2 ;;
esac
shift

: "${PAI_WORKSPACE_ID:?Set the DLC workspace ID}"
: "${PAI_RESOURCE_ID:?Set the dedicated DLC resource ID}"
: "${PAI_NAS_DATASET_ID:?Set the shared NAS dataset ID}"
: "${KEEPER_IMAGE:?Set the CPU image containing the patched tzrec package}"
: "${PIPELINE_CONFIG_PATH:?Set the pipeline config path on NAS}"
: "${SESSION_MANIFEST:?Set a versioned manifest path on NAS}"
: "${ODPS_ENDPOINT:?Set the MaxCompute endpoint used by the training jobs}"

command='python -u -m tzrec.tools.keep_odps_sessions --pipeline_config_path "$PIPELINE_CONFIG_PATH" --manifest "$SESSION_MANIFEST" --mode "$KEEPER_MODE"'
if [ -n "${KEEPER_INPUT_PATH:-}" ]; then
    command+=' --input_path "$KEEPER_INPUT_PATH"'
fi
exec pai dlc job submit \
    --name "${KEEPER_NAME:-tzrec-odps-keeper}" \
    --workspace-id "$PAI_WORKSPACE_ID" --resource-id "$PAI_RESOURCE_ID" \
    --worker-count 1 --cpu 1 --memory "${KEEPER_MEMORY:-8Gi}" \
    --image "$KEEPER_IMAGE" --data-source "$PAI_NAS_DATASET_ID:/mnt/data" \
    --env "ODPS_ENDPOINT=$ODPS_ENDPOINT" \
    --env "PIPELINE_CONFIG_PATH=$PIPELINE_CONFIG_PATH" \
    --env "SESSION_MANIFEST=$SESSION_MANIFEST" \
    --env "KEEPER_MODE=${KEEPER_MODE:-train}" \
    --env "KEEPER_INPUT_PATH=${KEEPER_INPUT_PATH:-}" \
    --command "$command$init_flag" "$@"
