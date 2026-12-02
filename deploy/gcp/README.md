# Deploy on Google Cloud's Always Free tier (no Docker)

One e2-micro VM runs the API as a systemd service behind Caddy (automatic HTTPS). The Vercel
frontend points at it. Expected cost: **$0** inside the Always Free tier; a budget alert catches anything else.

```
Vercel (Next.js)  ──HTTPS──►  Caddy :443  ──►  uvicorn :8000 (1 worker)  ──►  Groq / Gemini / OpenRouter
                              <name>.duckdns.org     │
                                                     ├─ SQLite, uploads, FAISS indexes   /var/lib/documind
                                                     └─ ONNX models (MiniLM + reranker)  /var/lib/documind/hf
```

## Why it fits in 1 GB

| | Before | Now |
|---|---|---|
| Idle RSS | ~510 MB | ~200 MB |
| After RAG + agent requests | ~710 MB | ~370 MB |
| Peak while reranking a long document | +490 MB spike | +33 MB |
| Install size | ~2.5 GB (PyTorch) | ~0.6 GB |

Embeddings and reranking both run on ONNX Runtime (no PyTorch), onnxruntime's memory arena is off, and
rerank pairs are scored one at a time. Retrieval quality is unchanged on the benchmark. 2 GB of swap
absorbs anything unusual, and systemd throttles the service above 700 MB instead of letting it be killed.

## Free-tier rules (check these, they decide the bill)

- **Region:** `us-central1`, `us-east1` or `us-west1` only. **Machine:** `e2-micro`, one per account.
- **Disk:** 30 GB **standard** persistent disk. The console defaults to *balanced*, which is billed; the
  script sets `pd-standard`.
- **Egress:** 1 GB/month free from North America. API responses are small; uploads are ingress (free).
- **External IPv4:** Google's free-tier page says the free e2-micro isn't charged for an external IP, but
  some 2026 reports show about $3.65/month. Check **Billing → Reports** 48 hours after creating the VM. If
  the IP is billed, it falls within the $300 trial credits while you decide what to do.
- **Budget alert:** the script creates one (default ₹100) at 50/90/100%. An alert *emails* you; it doesn't cap
  spending, so act on it (Billing → Reports shows exactly what's billed).
- **Create the VM only with `create-vm.sh`,** not the console: the console defaults (balanced disk, sometimes a
  snapshot schedule) are billed. The script refuses non-free zones and a second e2-micro, and ends with a cost
  check of every disk, snapshot and reserved IP in the project.

## Steps (about 20 minutes)

1. **Project and billing.** In [console.cloud.google.com](https://console.cloud.google.com), create a project
   and link a billing account (UPI or card; needed even for free-tier resources). Note the project id and the
   billing account id (*Billing → Account management*).

2. **Free hostname.** Sign in at [duckdns.org](https://www.duckdns.org) (GitHub or Google, no card), add a
   subdomain such as `documind-yourname`, and copy your token. Leave the IP for now.

3. **Create the VM.** Open **Cloud Shell** (the `>_` icon at the top right of the console) and run:

   ```bash
   curl -fsSLO https://raw.githubusercontent.com/cs-gitrp/documind-backend/main/deploy/gcp/create-vm.sh
   PROJECT=<project-id> BILLING=<billing-account-id> BUDGET=100INR bash create-vm.sh
   ```

4. **Set up the server.** Still in Cloud Shell:

   ```bash
   gcloud compute ssh documind --zone us-central1-a --tunnel-through-iap
   # now on the VM:
   curl -fsSLO https://raw.githubusercontent.com/cs-gitrp/documind-backend/main/deploy/gcp/bootstrap.sh
   sudo DOMAIN=documind-yourname.duckdns.org DUCKDNS_TOKEN=<token> bash bootstrap.sh
   ```

   Bootstrap sets up swap, Python, the app, the service, HTTPS and the DuckDNS updater. Re-running it is safe.

5. **Secrets.** On the VM: `sudo -u documind nano /opt/documind/backend/.env`. Add `GROQ_API_KEY`, plus the
   Langfuse keys if you use tracing, then `sudo systemctl restart documind`.
   Check: `curl https://documind-yourname.duckdns.org/health`.

6. **Point the frontend at it.** In Vercel → Project → Settings → Environment Variables, set
   `NEXT_PUBLIC_API_URL=https://documind-yourname.duckdns.org` and redeploy. The Settings page's MCP
   connection panel picks up the new URL automatically.

7. **Retire Render** once the new URL has worked for a day (Render's free disk is ephemeral, so there's
   no data to move).

## Day 2

| Task | Command (on the VM) |
|---|---|
| Deploy latest `main` | `sudo bash /opt/documind/backend/deploy/gcp/update.sh` |
| Logs | `journalctl -u documind -f` · `sudo tail -f /var/log/caddy/documind.log` |
| Memory | `systemctl status documind` (shows memory) · `free -m` |
| Restart | `sudo systemctl restart documind` |
| Backup data | `sudo tar czf documind-data.tgz -C /var/lib documind` and copy it off with `gcloud compute scp` |

## Security notes

- Only ports 80/443 are open to the internet. SSH is reachable only through Google's IAP range, with OS Login.
- The VM has **no service account**, so a compromised app can't call Google Cloud APIs.
- The API runs as an unprivileged user under systemd hardening: read-only system and code, writable data
  directory only, and no privilege escalation.
- Unattended upgrades install Debian security patches automatically.
