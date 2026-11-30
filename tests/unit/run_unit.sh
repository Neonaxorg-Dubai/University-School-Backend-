#!/usr/bin/env bash
# Unit tests for the Zayed-specific inference modules. CPU only, no network.
#
#   tests/unit/run_unit.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
docker run --rm --network none --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  -v "$ROOT":/app:ro -w /app/tests/unit --entrypoint /bin/bash "${ZAYED_TEST_IMAGE:-zayed/inference:25.11}" -c '
set -u -o pipefail; status=0
for t in test_phone_use test_sleeping test_sleeping_face_hidden_fallback test_sleeping_event_path test_sleeping_hands_seat test_sleeping_shadow test_cosmos_shadow test_cosmos_worker test_cosmos_gate test_cosmos_gate_resend test_evacuation test_floor_plan test_occupancy_zones test_abandoned_spot_continuity test_unattended_episodes test_detection_routing test_cctv_stall test_fight_stream_clock test_fight_one_skeleton test_fight_assault test_fight_fall_event_path test_fight_negative_regression test_fight_fall_switches_off; do
  echo "== $t"; python -m unittest "$t" 2>&1 | tail -4 || status=1
done
exit $status' 2>&1 | grep -E "^(==|Ran|OK|FAILED|ERROR|FAIL:|AssertionError|Traceback|  File)"
