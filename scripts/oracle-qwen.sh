#!/usr/bin/env bash
set -euo pipefail

# Run on a dedicated Ubuntu ARM64 VM after its DNS name points to its public IP.
hostname=${1:-}
if [[ $EUID != 0 || $(uname -m) != aarch64 || ! $hostname =~ ^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$ ]]; then
  echo "Run as root on Ubuntu ARM64 with a public DNS hostname as the first argument." >&2
  exit 1
fi

apt-get update
apt-get install -y caddy curl ca-certificates libgomp1 openssl
install -d -m 0755 /opt/passagecheck-qwen
install -d -m 0700 /etc/passagecheck-qwen

download() {
  local url=$1 hash=$2 destination=$3
  if [[ -f $destination ]] && printf '%s  %s\n' "$hash" "$destination" | sha256sum --check --status; then
    return
  fi
  curl --fail --location --retry 3 --output "$destination.partial" "$url"
  printf '%s  %s\n' "$hash" "$destination.partial" | sha256sum --check
  mv -- "$destination.partial" "$destination"
}

cd /opt/passagecheck-qwen
release=b13335
runtime="llama-$release-bin-ubuntu-arm64.tar.gz"
download "https://github.com/ggml-org/llama.cpp/releases/download/$release/$runtime" \
  c882dce6b98380fbcb271d067f107c28abcdd62ba8db6b2e9b119cf12a2b90c5 "$runtime"
tar -xzf "$runtime"
revision=bc640142c66e1fdd12af0bd68f40445458f3869b
model=Qwen3-4B-Q4_K_M.gguf
download "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/$revision/$model" \
  7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5 "$model"
test -x "llama-$release/llama-server"
if [[ ! -s /etc/passagecheck-qwen/api-key ]]; then
  (umask 077; openssl rand -hex 32 > /etc/passagecheck-qwen/api-key)
fi

cat > /etc/systemd/system/passagecheck-qwen.service <<'UNIT'
[Unit]
Description=PassageCheck Qwen inference
After=network-online.target

[Service]
DynamicUser=yes
NoNewPrivileges=yes
LoadCredential=api-key:/etc/passagecheck-qwen/api-key
Environment=LD_LIBRARY_PATH=/opt/passagecheck-qwen/llama-b13335
ExecStart=/opt/passagecheck-qwen/llama-b13335/llama-server --model /opt/passagecheck-qwen/Qwen3-4B-Q4_K_M.gguf --alias qwen3-4b-q4-k-m --host 127.0.0.1 --port 8080 --threads 2 --ctx-size 4096 --parallel 1 --n-gpu-layers 0 --cache-ram 0 --no-webui --api-key-file %d/api-key
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT

cat > /etc/caddy/Caddyfile <<CADDY
$hostname {
    @completions {
        method POST
        path /v1/chat/completions
    }
    handle @completions {
        reverse_proxy 127.0.0.1:8080
    }
    respond 404
}
CADDY
caddy validate --config /etc/caddy/Caddyfile
systemctl daemon-reload
systemctl enable passagecheck-qwen caddy
systemctl restart passagecheck-qwen caddy
