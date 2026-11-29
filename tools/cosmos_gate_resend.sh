#!/usr/bin/env bash
# Re-send an alarm the Cosmos gate blocked (2026-11-29). Runs tools/cosmos_gate_resend.py inside zayed-inference.
#   tools/cosmos_gate_resend.sh list
#   tools/cosmos_gate_resend.sh show GATE-camera_02-1795958459293
#   tools/cosmos_gate_resend.sh send GATE-camera_02-1795958459293 --note "real fight, checked by ..."
if [ -t 0 ]; then tty=-it; else tty=-i; fi
exec docker exec $tty zayed-inference python3 /app/tools/cosmos_gate_resend.py "$@"
