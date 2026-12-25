#!/bin/bash
# Rebuild webui/dist from llama.cpp's chat app (ui/apps/chat, MIT) at a pinned commit.
# dsx-metal embeds webui/dist at compile time and serves it at /.
set -euo pipefail
COMMIT=${1:-d5805a310}
LOCAL_REPO=${LLAMA_CPP_REPO:-/home/lxe/llama.cpp}
here="$(cd "$(dirname "$0")" && pwd)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [ -d "$LOCAL_REPO/.git" ] && git -C "$LOCAL_REPO" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
  mkdir -p "$tmp/llama.cpp"
  git -C "$LOCAL_REPO" archive "$COMMIT" LICENSE ui | tar -x -C "$tmp/llama.cpp"
else
  git clone -q --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp "$tmp/llama.cpp"
  cd "$tmp/llama.cpp"
  git checkout -q "$COMMIT"
  git sparse-checkout set --no-cone /LICENSE '/ui/*'
fi

cd "$tmp/llama.cpp/ui/apps/chat"
if [ -f src/lib/constants/pwa.constants.ts ]; then
  sed -i "s|'Local AI chat interface powered by llama.cpp'|'Local DeepSeek-V4.1-Flash chat with dsx-metal (web UI from llama.cpp)'|" src/lib/constants/pwa.constants.ts || true
fi
if [ -f "$here/patch_mobile_ui.py" ]; then
  python3 "$here/patch_mobile_ui.py" .
fi
NODE_ENV=development npm ci --no-audit --no-fund --include=dev
brand=node_modules/@ggml-org/llama-brand/logo/svg
if [ -d "$brand" ]; then
  python3 "$here/brand.py" "$here/logo.svg" "$brand/icon" "$brand/app/web"
fi
VITE_PUBLIC_APP_NAME=dsx npm run build
rm -rf "$here/dist"
cp -r dist "$here/dist"
cp "$tmp/llama.cpp/LICENSE" "$here/LICENSE-llama.cpp"
echo "dsx-metal webui/dist rebuilt from llama.cpp $COMMIT"
