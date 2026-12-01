#!/bin/zsh
# Daily paper-trading run for AutoTrader: step every active deployment, then monitor.
# Simulation only. It places no orders anywhere and makes no Claude API calls.
cd "$(dirname "$0")/.." || exit 1
A=.venv/bin/autotrader
echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z')"
for id in $($A paper status | sed -n 's/^#\([0-9][0-9]*\) .*: active.*/\1/p'); do
  $A paper step "$id"
done
$A monitor
