#!/usr/bin/env bash
# Create DocuMind's Always Free VM. Run in Google Cloud Shell (browser, nothing to install):
#
#   PROJECT=my-project BILLING=XXXXXX-XXXXXX-XXXXXX BUDGET=100INR bash create-vm.sh
#
# Stays inside the Always Free tier: one e2-micro in us-central1, 30 GB *standard*
# persistent disk (the console defaults to "balanced", which is NOT free), HTTP/HTTPS
# open, everything else closed. Also creates a budget alert so any charge is visible
# early. Safe to re-run: existing resources are left alone.
set -euo pipefail

: "${PROJECT:?set PROJECT to your project id}"
ZONE="${ZONE:-us-central1-a}"          # free tier: us-central1, us-east1 or us-west1 only
NAME="${NAME:-documind}"
BUDGET="${BUDGET:-100INR}"             # amount + your billing account's currency, e.g. 100INR or 2USD

# Cost guard: anything outside the Always Free shape is refused, not silently billed.
case "$ZONE" in
  us-central1-*|us-east1-*|us-west1-*) ;;
  *) echo "ZONE=$ZONE is outside the free tier (use us-central1-*, us-east1-* or us-west1-*)"; exit 1 ;;
esac
EXISTING=$(gcloud compute instances list --project "$PROJECT" --filter="machineType~e2-micro" --format="value(name)" 2>/dev/null | grep -vx "$NAME" || true)
if [[ -n "$EXISTING" ]]; then
  echo "Another e2-micro already exists ($EXISTING): only ONE is free per billing account. Delete it or reuse it."; exit 1
fi

gcloud config set project "$PROJECT" >/dev/null
gcloud services enable compute.googleapis.com billingbudgets.googleapis.com

# Firewall: web traffic only. SSH works through the browser / IAP (Google's 35.235.240.0/20 range).
gcloud compute firewall-rules describe documind-web >/dev/null 2>&1 || \
  gcloud compute firewall-rules create documind-web --network=default --direction=INGRESS \
    --allow=tcp:80,tcp:443 --target-tags=documind --description="DocuMind HTTP/HTTPS"
gcloud compute firewall-rules describe documind-ssh-iap >/dev/null 2>&1 || \
  gcloud compute firewall-rules create documind-ssh-iap --network=default --direction=INGRESS \
    --allow=tcp:22 --source-ranges=35.235.240.0/20 --target-tags=documind --description="SSH via IAP only"

if ! gcloud compute instances describe "$NAME" --zone "$ZONE" >/dev/null 2>&1; then
  gcloud compute instances create "$NAME" \
    --zone="$ZONE" \
    --machine-type=e2-micro \
    --image-family=debian-12 --image-project=debian-cloud \
    --boot-disk-size=30GB --boot-disk-type=pd-standard \
    --tags=documind \
    --metadata=enable-oslogin=TRUE \
    --shielded-secure-boot --shielded-vtpm --shielded-integrity-monitoring \
    --no-service-account --no-scopes
fi

# Budget alert at 50/90/100% (emails the billing admins). Needs the billing account id.
if [[ -n "${BILLING:-}" ]]; then
  if ! gcloud billing budgets list --billing-account="$BILLING" --format="value(displayName)" | grep -qx "documind"; then
    gcloud billing budgets create --billing-account="$BILLING" --display-name="documind" \
      --budget-amount="$BUDGET" --filter-projects="projects/$PROJECT" \
      --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0
  fi
else
  echo "!! BILLING not set: create the budget alert in the console (Billing > Budgets & alerts)."
fi

# Cost audit: everything in the project that could bill, with what "free" looks like.
echo
echo "== Cost check (free tier = 1 e2-micro in us-central1/east1/west1, pd-standard <= 30 GB, no snapshots, no static IPs)"
gcloud compute instances list --format="table(name,zone.basename(),machineType.basename(),status)"
gcloud compute disks list --format="table(name,zone.basename(),type.basename(),sizeGb)"
SNAPS=$(gcloud compute snapshots list --format="value(name)" | wc -l)
ADDRS=$(gcloud compute addresses list --format="value(name)" | wc -l)
BADDISK=$(gcloud compute disks list --format="value(type.basename())" | grep -vc '^pd-standard$' || true)
DISKGB=$(gcloud compute disks list --format="value(sizeGb)" | paste -sd+ | bc 2>/dev/null || echo 0)
[[ "$SNAPS" -eq 0 ]] || echo "!! $SNAPS snapshot(s) exist: snapshots are billed. Delete them unless you need them."
[[ "$ADDRS" -eq 0 ]] || echo "!! $ADDRS reserved IP address(es): unused or static IPs are billed. Release them."
[[ "$BADDISK" -eq 0 ]] || echo "!! A disk is not pd-standard: only standard persistent disk is free."
[[ "${DISKGB:-0}" -le 30 ]] || echo "!! Disks total ${DISKGB} GB: only 30 GB is free."

IP=$(gcloud compute instances describe "$NAME" --zone "$ZONE" --format="get(networkInterfaces[0].accessConfigs[0].natIP)")
echo
echo "VM ready: $NAME ($ZONE), external IP $IP"
echo "Next: point your DuckDNS name at $IP, then:"
echo "  gcloud compute ssh $NAME --zone $ZONE --tunnel-through-iap"
echo "  curl -fsSL https://raw.githubusercontent.com/cs-gitrp/documind-backend/main/deploy/gcp/bootstrap.sh -o bootstrap.sh"
echo "  sudo DOMAIN=<name>.duckdns.org DUCKDNS_TOKEN=<token> bash bootstrap.sh"
