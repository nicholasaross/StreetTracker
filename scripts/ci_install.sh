#!/usr/bin/env bash
# Set up CI's environment with the packages named, each at its version in uv.lock.
#
#   bash scripts/ci_install.sh numpy pytest ...
#
# What they need in turn is held to the lock too. Until 2026-12-27 CI took the
# newest version of everything, so a new release could turn it red with no change
# in this repo, and the tests ran on other versions than the PC and the Orin have.
# `uv sync` isn't the way either: it brings the CUDA build of torch and the rest of
# the image stack, gigabytes that the tests don't need.
#
# To move a package on, change the lock: uv lock --upgrade-package <name>
set -euo pipefail

# Since the lock decides, it has to say the same as pyproject.toml.
uv lock --check

uv venv

# CI has no graphics card. PyTorch's CPU build has the same version, with +cpu in
# place of +cu126.
locked=$(mktemp)
uv export --quiet --frozen --no-emit-project --no-hashes --no-annotate --no-header \
    --extra alpr --extra dev | sed 's/+cu[0-9]*//' > "$locked"
uv pip install --torch-backend cpu --constraint "$locked" "$@"

# A package that the lock doesn't know would have come in at its newest version.
strays=$(uv pip freeze | sed 's/+cpu$//' | grep -vxFf <(sed 's/ *;.*//' "$locked") || true)
if [ -n "$strays" ]; then
    echo "Not in uv.lock, so not at a fixed version:" $strays >&2
    exit 1
fi
