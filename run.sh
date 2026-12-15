#!/usr/bin/env bash
# CHRONOS-HybridNet V2 Flagship + SCRFD-10G Launcher (macOS / Linux)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
exec "$ROOT_DIR/run.command" "$@"
