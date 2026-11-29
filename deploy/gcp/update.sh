#!/usr/bin/env bash
# Deploy the latest main on the VM: pull, install changed requirements, restart, health-check.
#   sudo bash /opt/documind/backend/deploy/gcp/update.sh
# From your PC (Cloud SDK not needed: use Cloud Shell):
#   gcloud compute ssh documind --zone us-central1-a --tunnel-through-iap --command "sudo bash /opt/documind/backend/deploy/gcp/update.sh"
set -euo pipefail
APP=/opt/documind
BRANCH="${BRANCH:-main}"

before=$(sha256sum "$APP/backend/requirements.txt" | cut -d' ' -f1)
sudo -u documind git -C "$APP/backend" fetch -q origin "$BRANCH"
sudo -u documind git -C "$APP/backend" reset -q --hard "origin/$BRANCH"
after=$(sha256sum "$APP/backend/requirements.txt" | cut -d' ' -f1)
if [[ "$before" != "$after" ]]; then
  echo "requirements changed: installing"
  sudo -u documind "$APP/venv/bin/pip" install -q --no-cache-dir -r "$APP/backend/requirements.txt"
fi
install -m 644 "$APP/backend/deploy/gcp/documind.service" /etc/systemd/system/documind.service
systemctl daemon-reload
systemctl restart documind
for i in $(seq 1 30); do curl -fsS http://127.0.0.1:8000/health >/dev/null && break; sleep 2; done
curl -fsS http://127.0.0.1:8000/health && echo "  deployed $(git -C "$APP/backend" log --oneline -1)"
