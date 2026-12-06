#!/bin/sh
# 사용: run_dev.sh <장애물모델.pt> <결과폴더>
W=$WORK; T=$REPO_TMP
cd $T/wt_merge || exit 1
for f in $W/dev/*_lanes.json; do v=$(basename $f _lanes.json)
  [ -f $2/$v/alerts.json ] && continue
  $W/venv/bin/python -m anomaly.system_lane --system $T/wt_merge --lanes $f --source $W/dev/$v.mp4 --out-dir $2/$v --min-vehicles 2 \
    --obstacle-imgsz 640,1280 --drop-on-vehicles --obstacle-model $1 --obstacle-classes dynamic_obstacle,static_obstacle \
    --tracker $T/wt_merge/anomaly/bytetrack_cctv.yaml --obstacle-persist 2 --recheck-vehicles --device cpu 2>&1 | grep -E "ALERT|Error|error|Traceback" | tail -5
  echo "done $v"
done
$W/venv/bin/python -m anomaly.make_testset score $W/dev $2
echo ALL_DONE
