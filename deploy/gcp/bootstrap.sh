#!/usr/bin/env bash
# Set up DocuMind on a fresh Debian 12 e2-micro (1 GB RAM). Run on the VM as root:
#
#   sudo DOMAIN=documind-xyz.duckdns.org DUCKDNS_TOKEN=... bash bootstrap.sh
#
# What it does (idempotent, safe to re-run):
#   1. 2 GB swap, so model loading and PDF ingestion never hit the OOM killer
#   2. Python 3.11 venv with the app's pinned requirements (no PyTorch: ~300 MB RSS)
#   3. a locked-down `documind` system user; code in /opt/documind, data in /var/lib/documind
#   4. systemd service (1 uvicorn worker, restarts on failure, memory guard)
#   5. DuckDNS updater (if DUCKDNS_TOKEN is set), so $DOMAIN points here before HTTPS is requested
#   6. Caddy reverse proxy with automatic HTTPS (Let's Encrypt) for $DOMAIN, streaming-safe; unattended upgrades
set -euo pipefail

: "${DOMAIN:?set DOMAIN, e.g. documind-xyz.duckdns.org}"
REPO="${REPO:-https://github.com/cs-gitrp/documind-backend.git}"
BRANCH="${BRANCH:-main}"
APP=/opt/documind
DATA=/var/lib/documind
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
[[ $EUID -eq 0 ]] || { echo "run as root (sudo)"; exit 1; }

log "Swap (2 GB)"
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
sysctl -q -w vm.swappiness=10 && echo 'vm.swappiness=10' > /etc/sysctl.d/90-documind.conf

log "Packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q git python3 python3-venv python3-pip sqlite3 curl ca-certificates \
  debian-keyring debian-archive-keyring apt-transport-https gnupg unattended-upgrades
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q && apt-get install -y -q caddy
fi
dpkg-reconfigure -f noninteractive unattended-upgrades

log "User and directories"
id documind >/dev/null 2>&1 || useradd --system --home "$APP" --shell /usr/sbin/nologin documind
mkdir -p "$APP" "$DATA"/{uploads,indexes,hf}
chown -R documind:documind "$APP" "$DATA"
chmod 750 "$DATA"

log "Code ($BRANCH)"
if [[ -d "$APP/backend/.git" ]]; then
  sudo -u documind git -C "$APP/backend" fetch -q origin "$BRANCH"
  sudo -u documind git -C "$APP/backend" reset -q --hard "origin/$BRANCH"
else
  sudo -u documind git clone -q --branch "$BRANCH" "$REPO" "$APP/backend"
fi

log "Python environment"
[[ -x "$APP/venv/bin/python" ]] || sudo -u documind python3 -m venv "$APP/venv"
sudo -u documind "$APP/venv/bin/pip" install -q --no-cache-dir --upgrade pip
sudo -u documind "$APP/venv/bin/pip" install -q --no-cache-dir -r "$APP/backend/requirements.txt"

log "Configuration ($APP/backend/.env)"
ENV="$APP/backend/.env"
if [[ ! -f "$ENV" ]]; then
  cat > "$ENV" <<EOF
# Fill in GROQ_API_KEY (and optionally the Langfuse keys), then: sudo systemctl restart documind
GROQ_API_KEY=
# GEMINI_API_KEY=
# OPENROUTER_API_KEY=
# LANGFUSE_PUBLIC_KEY=
# LANGFUSE_SECRET_KEY=
# LANGFUSE_BASE_URL=https://cloud.langfuse.com
DATABASE_URL=sqlite:///$DATA/documind.db
UPLOAD_DIR=$DATA/uploads
INDEX_DIR=$DATA/indexes
HF_HOME=$DATA/hf
PUBLIC_HOSTNAME=$DOMAIN
EOF
  echo "Created $ENV: add your GROQ_API_KEY before using chat."
fi
chown documind:documind "$ENV" && chmod 600 "$ENV"

log "Models (downloaded once, ~120 MB)"
sudo -u documind env HF_HOME="$DATA/hf" bash -c "cd '$APP/backend' && '$APP/venv/bin/python' -c \
  'from services.embeddings import get_model; from services.retrieval import get_reranker; get_model(); get_reranker()'"

log "Service"
install -m 644 "$HERE/documind.service" /etc/systemd/system/documind.service 2>/dev/null || \
  install -m 644 "$APP/backend/deploy/gcp/documind.service" /etc/systemd/system/documind.service
systemctl daemon-reload
systemctl enable -q documind
systemctl restart documind

if [[ -n "${DUCKDNS_TOKEN:-}" ]]; then
  log "DuckDNS updater"
  SUB="${DOMAIN%%.duckdns.org}"
  install -d -m 700 /etc/documind
  printf 'SUB=%s\nTOKEN=%s\n' "$SUB" "$DUCKDNS_TOKEN" > /etc/documind/duckdns && chmod 600 /etc/documind/duckdns
  cat > /etc/cron.d/duckdns <<'EOF'
*/5 * * * * root . /etc/documind/duckdns && curl -fsS "https://www.duckdns.org/update?domains=$SUB&token=$TOKEN&ip=" -o /dev/null
EOF
  . /etc/documind/duckdns && curl -fsS "https://www.duckdns.org/update?domains=$SUB&token=$TOKEN&ip=" && echo
fi

log "HTTPS (Caddy for $DOMAIN)"
sed "s/{{DOMAIN}}/$DOMAIN/" "$APP/backend/deploy/gcp/Caddyfile" > /etc/caddy/Caddyfile
systemctl reload caddy || systemctl restart caddy

log "Health"
for i in $(seq 1 30); do curl -fsS http://127.0.0.1:8000/health >/dev/null && break; sleep 2; done
curl -fsS http://127.0.0.1:8000/health && echo "  (local OK)"
echo "Public: https://$DOMAIN/health (the first HTTPS request can take ~30 s while the certificate is issued)"
free -m | sed -n 1,3p
