#!/usr/bin/env bash
# Forward localhost:8000 on this machine to the server on the Colab VM, over the CLI's SSH bridge.
set -euo pipefail
SESSION="${1:-qwen}"
# -i takes the public key: with IdentitiesOnly, ssh asks the SSH agent for the private key that matches it.
# Each runtime is a new VM with a new host key, so known_hosts cannot pin it. The colab proxy picks the VM.
exec ssh -N -L 8000:127.0.0.1:8000 \
  -i "$HOME/.ssh/id_ed25519.pub" -o IdentitiesOnly=yes \
  -o "ProxyCommand=colab ssh --proxy-mode -s $SESSION -i $HOME/.ssh/id_ed25519.pub" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
  root@colab-runtime
