#!/usr/bin/env bash
# Turnkey read-only S7_master_tier1 hourly paper-trading runner (zero API keys, zero live orders).
# Example:
#   ./s55/run_paper_s7.sh 1000 "KXBTCPERP"   # $1,000 paper book, excluding KXBTCPERP for other account
set -euo pipefail
EQUITY="${1:-1000}"
EXCLUDE="${2:-}"
ENV="${3:-prod}"
DIR="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$DIR/kalshi_paper_trader.py" --loop --interval 3600 --equity "$EQUITY" --env "$ENV" --exclude-tickers "$EXCLUDE"
