#!/bin/sh
set -eu
python3 -m pip install --disable-pip-version-check -q 'numpy>=1.26' 'xxhash>=3.5' 'zstandard>=0.23' 'lz4>=4.3'
if ! command -v sshd >/dev/null 2>&1; then
 apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null
fi
