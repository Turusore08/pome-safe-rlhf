#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo "ERROR: $HOME/.kaggle/kaggle.json not found!"
    exit 1
fi

KAGGLE_USER=$(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')
echo "Detected Kaggle username: $KAGGLE_USER"

python3 - "$KAGGLE_USER" <<'PY'
import json, sys
user = sys.argv[1]
with open("kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)
meta["id"] = f"{user}/pome-safe-rlhf-paper-experiments"
meta["title"] = "POME Safe RLHF Paper Experiments"
with open("kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("Updated kernel-metadata.json ->", meta["id"], "| title:", meta["title"])
PY

if ! command -v kaggle >/dev/null 2>&1; then
    echo "Installing kaggle CLI..."
    pip install -q --upgrade kaggle
fi

echo "Pushing notebook to Kaggle (with automatic SSL-EOF retry)..."
MAX_RETRIES=5
for attempt in $(seq 1 $MAX_RETRIES); do
    echo "  Attempt ${attempt}/${MAX_RETRIES}..."
    if kaggle kernels push -p "$SCRIPT_DIR"; then
        echo ""
        echo "SUCCESS! Open https://www.kaggle.com/code/${KAGGLE_USER}/pome-safe-rlhf-paper-experiments"
        echo "TIP: In the Kaggle Notebook Settings sidebar, select Accelerator -> GPU T4 x2 before clicking Save & Run All."
        exit 0
    fi
    echo "  Push failed (possible transient TLS/SSL EOF on api.kaggle.com). Retrying in $((attempt * 3))s..."
    sleep $((attempt * 3))
done

echo ""
echo "ERROR: Kaggle API push failed after ${MAX_RETRIES} attempts (SSLError: UNEXPECTED_EOF_WHILE_READING)."
echo "Common fixes on Linux/OpenSSL 3:"
echo "  1. Upgrade kaggle & certifi/urllib3:  pip install -U kaggle certifi urllib3 requests"
echo "  2. If behind a campus/ISP proxy or firewall dropping TLS 1.3 uploads, try mobile hotspot or Cloudflare WARP/VPN."
echo "  3. Instant Web UI fallback: Go to https://www.kaggle.com/code -> New Notebook -> File -> Import Notebook"
echo "     and upload: $SCRIPT_DIR/pome_safe_rlhf_paper_experiments.ipynb"
echo "     then add dataset 'melekbengi/data-kultivasi-mikroalga-k1-16' and select Accelerator -> GPU T4 x2."
exit 1
