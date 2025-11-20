#!/bin/bash
# Launch I60 Monthly Pipeline
# Runs label generation in background, then automatically starts training when ready

set -e

PROJECT_ROOT="/u/erdos/csga/yt35/project"
LOGS_DIR="${PROJECT_ROOT}/logs"
LABELS_OUTPUT="${PROJECT_ROOT}/img_data/I60_monthly/I60_1993_2019_R1M_labels.feather"
LABEL_GEN_SCRIPT="${PROJECT_ROOT}/scripts/I60/create_monthly_labels.py"
TRAIN_SCRIPT="${PROJECT_ROOT}/scripts/I60/train_I60_monthly.py"

# Check which GPU to use (default to node001 device 0, or use CUDA_VISIBLE_DEVICES if set)
GPU_ID=${CUDA_VISIBLE_DEVICES:-0}
NODE=${1:-node001}

echo "======================================================================"
echo "I60 Monthly Pipeline Launcher"
echo "======================================================================"
echo "Label Generation: Background"
echo "Training: Auto-start when labels ready"
echo "Node: $NODE"
echo "GPU: Device $GPU_ID"
echo "======================================================================"
echo ""

# Create directories
mkdir -p "${LOGS_DIR}"
mkdir -p "${PROJECT_ROOT}/img_data/I60_monthly"

# Step 1: Launch label generation in background
echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting label generation in background..."
nohup python -u "${LABEL_GEN_SCRIPT}" > "${LOGS_DIR}/I60_monthly_labels_gen.log" 2>&1 &
LABEL_PID=$!
echo $LABEL_PID > "${LOGS_DIR}/I60_monthly_labels_gen.pid"
echo "  Label generation PID: $LABEL_PID"
echo "  Log: ${LOGS_DIR}/I60_monthly_labels_gen.log"
echo ""

# Step 2: Monitor for label file completion
echo "[$(date +'%Y-%m-%d %H:%M:%S')] Waiting for labels to be generated..."
echo "  Monitoring: $LABELS_OUTPUT"
echo ""

# Wait for file to be created and stable
while true; do
    if [ -f "$LABELS_OUTPUT" ]; then
        # Check if the process is still running
        if ! kill -0 $LABEL_PID 2>/dev/null; then
            # Process finished, check exit status
            wait $LABEL_PID
            EXIT_CODE=$?
            
            if [ $EXIT_CODE -eq 0 ]; then
                # Wait a bit more for file to be fully written
                sleep 5
                
                # Verify file is complete (non-zero size)
                if [ -s "$LABELS_OUTPUT" ]; then
                    echo "[$(date +'%Y-%m-%d %H:%M:%S')] ✅ Labels generated successfully!"
                    echo "  File size: $(du -h "$LABELS_OUTPUT" | cut -f1)"
                    break
                else
                    echo "[$(date +'%Y-%m-%d %H:%M:%S')] ❌ ERROR: Labels file is empty!"
                    exit 1
                fi
            else
                echo "[$(date +'%Y-%m-%d %H:%M:%S')] ❌ ERROR: Label generation failed with exit code $EXIT_CODE"
                echo "  Check log: ${LOGS_DIR}/I60_monthly_labels_gen.log"
                exit 1
            fi
        fi
    fi
    
    # Show progress
    if [ -f "${LOGS_DIR}/I60_monthly_labels_gen.log" ]; then
        LAST_LINE=$(tail -1 "${LOGS_DIR}/I60_monthly_labels_gen.log" 2>/dev/null || echo "")
        if [ ! -z "$LAST_LINE" ]; then
            echo "  [Label Gen] $LAST_LINE"
        fi
    fi
    
    sleep 30  # Check every 30 seconds
done

echo ""
echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting training automatically..."
echo ""

# Step 3: Launch training
if [ "$NODE" != "localhost" ] && [ "$NODE" != "$(hostname)" ]; then
    # Need to SSH to another node
    echo "  SSH to $NODE..."
    ssh $NODE "cd ${PROJECT_ROOT} && CUDA_VISIBLE_DEVICES=${GPU_ID} nohup python -u ${TRAIN_SCRIPT} > ${LOGS_DIR}/I60_monthly_training.log 2>&1 & echo \$! > ${LOGS_DIR}/I60_monthly_training.pid && echo 'Training launched on $NODE, GPU $GPU_ID, PID: \$(cat ${LOGS_DIR}/I60_monthly_training.pid)'"
else
    # Run on current node
    cd "${PROJECT_ROOT}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} nohup python -u "${TRAIN_SCRIPT}" > "${LOGS_DIR}/I60_monthly_training.log" 2>&1 &
    TRAIN_PID=$!
    echo $TRAIN_PID > "${LOGS_DIR}/I60_monthly_training.pid"
    echo "  Training launched on $(hostname), GPU $GPU_ID"
    echo "  Training PID: $TRAIN_PID"
fi

echo "  Training log: ${LOGS_DIR}/I60_monthly_training.log"
echo ""
echo "======================================================================"
echo "✅ Pipeline launched successfully!"
echo "======================================================================"
echo ""
echo "Monitor commands:"
echo "  Label generation: tail -f ${LOGS_DIR}/I60_monthly_labels_gen.log"
echo "  Training:         tail -f ${LOGS_DIR}/I60_monthly_training.log"
echo "  Both:             tail -f ${LOGS_DIR}/I60_monthly_labels_gen.log ${LOGS_DIR}/I60_monthly_training.log"
echo ""
echo "Check status:"
echo "  ps -p \$(cat ${LOGS_DIR}/I60_monthly_labels_gen.pid) \$(cat ${LOGS_DIR}/I60_monthly_training.pid 2>/dev/null || echo 1)"
echo ""





