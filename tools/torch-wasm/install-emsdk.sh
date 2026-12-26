#!/usr/bin/env bash
set -euo pipefail
git clone --quiet --depth 1 --branch 7.0.2 https://github.com/emscripten-core/emsdk.git "$RUNNER_TEMP/emsdk"
test "$(git -C "$RUNNER_TEMP/emsdk" rev-parse HEAD)" = d18346021965ececf2500a728fa45aaa1f6e6639
"$RUNNER_TEMP/emsdk/emsdk" install 7.0.2
"$RUNNER_TEMP/emsdk/emsdk" activate 7.0.2
