#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    create)
        : "${SESSION_DIR:?Set the NAS output directory for the session manifest}"
        target='--output_dir "$SESSION_DIR"'
        ;;
    resume)
        : "${SESSION_MANIFEST:?Set an existing session manifest on NAS}"
        target='--manifest "$SESSION_MANIFEST"'
        ;;
    *) echo "Usage: bash scripts/submit_odps_keeper.sh {create|resume} [pai submit flags]" >&2; exit 2 ;;
esac
shift

: "${PAI_WORKSPACE_ID:?Set the DLC workspace ID}"
: "${PAI_RESOURCE_ID:?Set the dedicated DLC resource ID}"
: "${PAI_NAS_DATASET_ID:?Set the shared NAS dataset ID}"
: "${KEEPER_IMAGE:?Set the CPU image containing the patched tzrec package}"
: "${PIPELINE_CONFIG_PATH:?Set the pipeline config path on NAS}"
: "${ODPS_ENDPOINT:?Set the MaxCompute endpoint used by the training jobs}"

command="python -u -m tzrec.tools.keep_odps_sessions --pipeline_config_path \"\$PIPELINE_CONFIG_PATH\" --mode \"\$KEEPER_MODE\" $target"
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
    --env "SESSION_DIR=${SESSION_DIR:-}" \
    --env "SESSION_MANIFEST=${SESSION_MANIFEST:-}" \
    --env "KEEPER_MODE=${KEEPER_MODE:-train}" \
    --env "KEEPER_INPUT_PATH=${KEEPER_INPUT_PATH:-}" \
    --command "$command" "$@"
