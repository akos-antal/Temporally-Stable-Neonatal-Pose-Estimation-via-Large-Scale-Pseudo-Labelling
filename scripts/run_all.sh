#!/bin/bash
# Full pipeline of the study, in order. Each stage can be run on its own (STAGES="train eval ..." bash scripts/run_all.sh).
# Requires: DATA_ROOT (default ./data), CKPT_ROOT (default ./checkpoints), VIDEO_ROOT (default ./data/videos);
# outputs go to WORK (default ./work_dirs) and RESULTS (default ./results). See README.md for the data layout.
set -e
cd "$(dirname "$0")/.."
export DATA_ROOT=${DATA_ROOT:-data} CKPT_ROOT=${CKPT_ROOT:-checkpoints} VIDEO_ROOT=${VIDEO_ROOT:-data/videos}
WORK=${WORK:-work_dirs}
RESULTS=${RESULTS:-results}
DETECTOR=$CKPT_ROOT/detector/yolox_s_infant.onnx
ARCHS="darkpose32 darkpose48 hrnet_w32 hrnet_w48 vitpose_base vitpose_large"
VARIANTS="subset_010 subset_025 subset_050 conf_070 nofilter gtx1 gtx5"
STAGES=${STAGES:-"annotations train_supervised pseudo_labels train_students train_seed1 train_ablations eval offshelf compare temporal statistics figures"}
# OpenPose: set OPENPOSE_RESULTS to a COCO keypoint result file of OpenPose on the validation frames (optional).
best() { echo "$WORK/$1/best_CocoEval_AP_epoch_*.pth"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has annotations; then  # evaluation files (validation set, subsets, SyRIP without eyes)
    python scripts/data/prepare_annotations.py --rsd-dir $DATA_ROOT/rsd/annotations/source \
        --syrip $DATA_ROOT/syrip/annotations/person_keypoints_validate_infant.json \
        --out-rsd $DATA_ROOT/rsd/annotations --out-syrip $DATA_ROOT/syrip/annotations/syrip_val.json
fi

if has train_supervised; then  # supervised-only baselines (supervised-only DarkPose-32 = teacher)
    for a in $ARCHS; do
        python scripts/train.py configs/supervised_only/$a.py --work-dir $WORK/supervised_only/$a
    done
fi

if has pseudo_labels; then  # pseudo-labels: DarkPose-32 teacher (main); DarkPose-48 and ViTPose-L teachers (ablation)
    for t in darkpose32 darkpose48 vitpose_large; do
        P=$DATA_ROOT/pseudo_labels/teacher_$t
        python scripts/pseudo_labels/generate.py --teacher-config configs/supervised_only/$t.py \
            --teacher-checkpoint "$(best supervised_only/$t)" --detector $DETECTOR \
            --frames-dir $DATA_ROOT/lssd/frames --metadata $DATA_ROOT/lssd/frames_metadata.json --out $P/raw.json
        python scripts/pseudo_labels/filter.py --raw $P/raw.json --gt $DATA_ROOT/rsd/annotations/train.json \
            --out $P/train.json
    done
    P=$DATA_ROOT/pseudo_labels/teacher_darkpose32
    python scripts/pseudo_labels/make_ablation_sets.py --raw $P/raw.json --filtered $P/train.json \
        --gt $DATA_ROOT/rsd/annotations/train.json --metadata $DATA_ROOT/lssd/frames_metadata.json --out-dir $P/ablations
fi

if has train_students; then
    for a in $ARCHS; do
        python scripts/train.py configs/student/$a.py --work-dir $WORK/student/$a
    done
    for a in darkpose32 vitpose_base; do
        for t in darkpose48 vitpose_large; do
            python scripts/train.py configs/teacher_ablation/${a}_teacher_$t.py --work-dir $WORK/teacher_$t/$a
        done
    done
fi

if has train_seed1; then  # second training run of both arms (DarkPose-32, DarkPose-48)
    for a in darkpose32 darkpose48; do
        for r in supervised_only student; do
            python scripts/train.py configs/$r/$a.py --work-dir $WORK/seed1/$r/$a --cfg-options randomness.seed=1
        done
    done
fi

if has train_ablations; then
    for a in darkpose32 vitpose_base; do
        for v in $VARIANTS; do
            python scripts/train.py configs/ablations/${a}_$v.py --work-dir $WORK/ablations/${a}_$v
        done
    done
fi

# name | config | checkpoint (glob) of every trained model
models() {
    for a in $ARCHS; do
        echo "supervised_only_$a configs/supervised_only/$a.py $(best supervised_only/$a)"
        echo "student_$a configs/student/$a.py $(best student/$a)"
    done
    for a in darkpose32 darkpose48; do
        echo "supervised_only_${a}_seed1 configs/supervised_only/$a.py $(best seed1/supervised_only/$a)"
        echo "student_${a}_seed1 configs/student/$a.py $(best seed1/student/$a)"
    done
    for a in darkpose32 vitpose_base; do
        for t in darkpose48 vitpose_large; do
            echo "teacher_${t}_$a configs/teacher_ablation/${a}_teacher_$t.py $(best teacher_$t/$a)"
        done
        for v in $VARIANTS; do
            echo "ablation_${a}_$v configs/ablations/${a}_$v.py $(best ablations/${a}_$v)"
        done
    done
}

if has eval; then
    models | while read name cfg ckpt; do
        python scripts/evaluation/evaluate.py --config $cfg --checkpoint "$ckpt" --name $name --out-dir $WORK/eval/$name
    done
fi

if has offshelf; then
    for a in darkpose32 darkpose48 hrnet_w32 hrnet_w48; do
        ck=$(echo $a | sed 's/darkpose/DarkPose/; s/hrnet_w/HRNet/')
        [ -f $CKPT_ROOT/agma/${ck}_converted.pth ] || \
            python scripts/tools/convert_agma_checkpoint.py $CKPT_ROOT/agma/$ck.pth $CKPT_ROOT/agma/${ck}_converted.pth
        python scripts/evaluation/evaluate.py --config configs/off_the_shelf/agma_$a.py \
            --checkpoint $CKPT_ROOT/agma/${ck}_converted.pth --name agma_$a --out-dir $WORK/eval/agma_$a --no-syrip
    done
    for i in 1 2 3 4 5; do
        python scripts/evaluation/evaluate.py --config configs/off_the_shelf/jahn2025_vitpose_large.py \
            --checkpoint $CKPT_ROOT/jahn2025/retrainedViTPose_split$i.pth --name jahn2025_vitpose_large_split$i \
            --out-dir $WORK/eval/jahn2025_vitpose_large_split$i --no-syrip
    done
    python scripts/evaluation/mediapipe_eval.py --template-dir $WORK/eval/supervised_only_darkpose32 \
        --template-name supervised_only_darkpose32 --out-dir $WORK/eval/mediapipe_heavy
fi

if has compare; then
    python scripts/evaluation/compare_models.py --eval-root $WORK/eval --out $RESULTS/spatial
    python scripts/evaluation/pseudo_label_quality.py --eval-root $WORK/eval --out $RESULTS/pseudo_label_quality
    python scripts/analysis/full_metrics.py --eval-root $WORK/eval --out $RESULTS/spatial
    [ -n "$OPENPOSE_RESULTS" ] && python scripts/evaluation/evaluate_result_file.py --results "$OPENPOSE_RESULTS" \
        --name openpose --out $RESULTS/spatial/openpose.csv
fi

if has temporal; then  # clip lists: clips/sleep_clips.csv (select_sleep_clips.py), clips/cross_infant_clips.csv
    for set in sleep cross_infant; do
        T=$WORK/temporal/$set
        python scripts/temporal/detect_boxes.py --clips clips/${set}_clips.csv --detector $DETECTOR --out-dir $T/boxes
        models | while read name cfg ckpt; do
            [ $set = cross_infant ] && [[ $name != student_* && $name != supervised_only_* ]] && continue
            python scripts/temporal/infer_keypoints.py --clips clips/${set}_clips.csv --boxes $T/boxes \
                --config $cfg --checkpoint "$ckpt" --name $name --out-dir $T/keypoints
        done
        python scripts/temporal/clip_metrics.py --clips clips/${set}_clips.csv --keypoints $T/keypoints \
            --out $RESULTS/temporal/${set}_per_clip.csv
    done
    python scripts/temporal/infer_keypoints.py --clips clips/sleep_clips.csv --boxes $WORK/temporal/sleep/boxes \
        --mediapipe --name mediapipe_heavy --out-dir $WORK/temporal/sleep/keypoints
    python scripts/temporal/clip_metrics.py --clips clips/sleep_clips.csv --keypoints $WORK/temporal/sleep/keypoints \
        --out $RESULTS/temporal/sleep_per_clip.csv
    python scripts/temporal/cross_infant_analysis.py --per-clip $RESULTS/temporal/cross_infant_per_clip.csv \
        --boxes $WORK/temporal/cross_infant/boxes --out $RESULTS/temporal/cross_infant
    python scripts/temporal/interpolation_sensitivity.py --clips clips/sleep_clips.csv \
        --keypoints $WORK/temporal/sleep/keypoints --out $RESULTS/temporal/interpolation_sensitivity
    python scripts/temporal/swap_analysis.py --clips clips/sleep_clips.csv --keypoints $WORK/temporal/sleep/keypoints \
        --out $RESULTS/temporal/swaps
    if head -1 clips/sleep_clips.csv | grep -q posture; then  # posture labels (optional column of the clip list)
        python scripts/temporal/posture_analysis.py --clips clips/sleep_clips.csv \
            --per-clip $RESULTS/temporal/sleep_per_clip.csv \
            --confidence $RESULTS/temporal/interpolation_sensitivity/per_clip.csv --out $RESULTS/temporal/posture
    fi
fi

if has statistics; then
    python scripts/analysis/statistics.py --results $RESULTS
fi

if has figures; then
    python scripts/analysis/make_figures.py --results $RESULTS --out $RESULTS/figures
fi
