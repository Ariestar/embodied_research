#!/usr/bin/env bash
# Run an Isaac Sim/Isaac Lab Python command with the Ubuntu 26 compatibility
# libraries and the non-interactive EULA variables used by this workspace.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${HOME}/.local/lib-compat" ]]; then
    export LD_LIBRARY_PATH="${HOME}/.local/lib-compat${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
export ACCEPT_EULA="${ACCEPT_EULA:-Y}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-Y}"
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-Y}"

if [[ $# -eq 0 ]]; then
    echo "usage: $0 <python-script> [args ...]" >&2
    exit 2
fi
exec "${ROOT_DIR}/.venv/bin/python" "$@"
