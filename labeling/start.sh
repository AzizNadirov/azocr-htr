#!/usr/bin/env bash
# Run Label Studio on this machine only. Database and login live in data/label-studio (git-ignored).
set -euo pipefail
cd "$(dirname "$0")/.."
home=${AZOCR_LS_HOME:-data/label-studio}
port=${AZOCR_LS_PORT:-8089}
mkdir -p "$home"
if [ ! -f "$home/login.env" ]; then
  (umask 077; printf 'LS_USER=azocr@localhost.local\nLS_PASSWORD=%s\nLS_TOKEN=%s\n' \
    "$(openssl rand -hex 8)" "$(openssl rand -hex 20)" > "$home/login.env")
fi
. "$home/login.env"
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data"
export LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK=true
export COLLECT_ANALYTICS=False
echo "http://127.0.0.1:$port  (login is in $home/login.env)"
# Pin: Label Studio 1.23.2 breaks with sentry-sdk 3.
exec uvx --python 3.12 --with 'sentry-sdk>=2.16,<3' \
  --from label-studio==1.23.2 label-studio start --no-browser --data-dir "$home" \
  --internal-host 127.0.0.1 --port "$port" --username "$LS_USER" --password "$LS_PASSWORD" \
  --user-token "$LS_TOKEN" --enable-legacy-api-token
