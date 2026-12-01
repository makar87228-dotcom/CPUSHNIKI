#!/bin/bash
# Host-side local T5 test: run_local pair + GT logger (ROS) in sim + drive in participant.
set -uo pipefail
SIM_REPO="${T5_SIM_REPO:-$HOME/go1-simulator-public}"
SOL_REPO="$HOME/CPUSHNIKI"
OUT="${1:-/tmp/t5-test-$(date +%H%M%S)}"
mkdir -p "$OUT"
PART_IMG=${T5_PARTICIPANT_IMAGE:-cpushniki:t5}
SIM_IMG=${T5_SIM_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' | grep go1-sim | head -1)}
[ -n "$SIM_IMG" ] || { echo "NO_SIM_IMAGE"; exit 1; }
cd "$SIM_REPO"
python3 run_local.py --task T5 --headless --course-width 1.0 \
  --sim-image "$SIM_IMG" --participant-image "$PART_IMG" >"$OUT/run.log" 2>&1 &
RP=$!
cleanup() {
  kill -INT "$RP" 2>/dev/null
  wait "$RP" 2>/dev/null
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for _ in $(seq 1 240); do
  grep -q 'Pair started' "$OUT/run.log" && break
  kill -0 $RP 2>/dev/null || break
  sleep 1
done
if ! grep -q 'Pair started' "$OUT/run.log"; then
  echo START_FAIL; tail -30 "$OUT/run.log"; exit 1
fi
SIM=$(grep -m1 '^Simulator=' "$OUT/run.log" | cut -d= -f2)
PART=$(grep -m1 '^Participant=' "$OUT/run.log" | cut -d= -f2)
echo "sim=$SIM part=$PART out=$OUT"
docker cp "$SOL_REPO/tools/t5_local_gt.sh" "$SIM":/tmp/t5_local_gt.sh
docker cp "$SOL_REPO/tools/t5_ground_truth_logger.py" "$SIM":/tmp/t5_ground_truth_logger.py
docker exec -d "$SIM" bash -c 'source /etc/go1_sim_env.sh 2>/dev/null; bash /tmp/t5_local_gt.sh'
docker cp "$SOL_REPO/tools/t5_local_drive.py" "$PART":/tmp/t5_local_drive.py || exit 1
docker cp "$SOL_REPO/tools/t5_contact_recorder.py" "$SIM":/tmp/t5_contact_recorder.py || exit 1
docker exec -d "$SIM" python3 /tmp/t5_contact_recorder.py || exit 1
docker exec "$PART" bash -c 'source /opt/ros/humble/setup.bash; exec python3 /tmp/t5_local_drive.py' 2>&1 | tee "$OUT/drive.log"
DRIVE_STATUS=${PIPESTATUS[0]}
docker exec "$SIM" bash -c '
  if [ -f /tmp/t5_contacts.pid ]; then
    kill -TERM "$(cat /tmp/t5_contacts.pid)"
    for _ in {1..30}; do
      [ -f /tmp/t5_contacts.pid ] || break
      sleep 0.1
    done
  fi
' 2>/dev/null
docker cp "$SIM":/tmp/gt_raw.log "$OUT/gt_raw.log" 2>/dev/null
docker cp "$SIM":/tmp/contacts_raw.log "$OUT/contacts_raw.log" 2>/dev/null
docker cp "$SIM":/tmp/t5_contact_capture.log "$OUT/t5_contact_capture.log" 2>/dev/null
docker cp "$PART":/tmp/t5_drive.json "$OUT/t5_drive.json" 2>/dev/null
docker logs "$PART" >"$OUT/participant.log" 2>&1
cleanup
trap - EXIT
if [ "$DRIVE_STATUS" -ne 0 ]; then
  exit "$DRIVE_STATUS"
fi
WORLD="$SIM_REPO/go1_ws/src/go1_simulation/worlds/course_w10.world"
python3 "$SOL_REPO/tools/t5_analyze.py" "$OUT" "$WORLD" | tee "$OUT/summary.txt"
