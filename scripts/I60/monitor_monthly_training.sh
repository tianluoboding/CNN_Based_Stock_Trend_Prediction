#!/bin/bash
# Monitor I60 Monthly Training

PROJECT_ROOT="/u/erdos/csga/yt35/project"
LOGS_DIR="${PROJECT_ROOT}/logs"

echo "======================================================================"
echo "I60 Monthly Training Monitor"
echo "======================================================================"
echo ""

# Check label generation
if [ -f "${LOGS_DIR}/I60_monthly_labels_gen.pid" ]; then
    LABEL_PID=$(cat "${LOGS_DIR}/I60_monthly_labels_gen.pid")
    if ps -p $LABEL_PID > /dev/null 2>&1; then
        echo "✅ Label Generation: RUNNING (PID: $LABEL_PID)"
        echo "   Last 5 lines:"
        tail -5 "${LOGS_DIR}/I60_monthly_labels_gen.log" 2>/dev/null | sed 's/^/   /'
    else
        echo "⏹️  Label Generation: STOPPED"
        if [ -f "${LOGS_DIR}/I60_monthly_labels_gen.log" ]; then
            echo "   Last 5 lines:"
            tail -5 "${LOGS_DIR}/I60_monthly_labels_gen.log" | sed 's/^/   /'
        fi
    fi
else
    echo "❓ Label Generation: Not started"
fi

echo ""

# Check training
if [ -f "${LOGS_DIR}/I60_monthly_training.pid" ]; then
    TRAIN_PID=$(cat "${LOGS_DIR}/I60_monthly_training.pid")
    if ps -p $TRAIN_PID > /dev/null 2>&1; then
        echo "✅ Training: RUNNING (PID: $TRAIN_PID)"
        echo "   Last 5 lines:"
        tail -5 "${LOGS_DIR}/I60_monthly_training.log" 2>/dev/null | sed 's/^/   /'
        
        # Check GPU usage
        if command -v nvidia-smi &> /dev/null; then
            echo ""
            echo "   GPU Usage:"
            nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
                awk -F', ' '{printf "   GPU %s (%s): %s%% util, %s/%s MB\n", $1, $2, $3, $4, $5}' | \
                sed 's/^/   /'
        fi
    else
        echo "⏹️  Training: STOPPED"
        if [ -f "${LOGS_DIR}/I60_monthly_training.log" ]; then
            echo "   Last 5 lines:"
            tail -5 "${LOGS_DIR}/I60_monthly_training.log" | sed 's/^/   /'
        fi
    fi
else
    echo "❓ Training: Not started (waiting for labels)"
fi

echo ""
echo "======================================================================"
echo "Log Files:"
echo "  Label Generation: ${LOGS_DIR}/I60_monthly_labels_gen.log"
echo "  Training:         ${LOGS_DIR}/I60_monthly_training.log"
echo ""
echo "View logs:"
echo "  tail -f ${LOGS_DIR}/I60_monthly_labels_gen.log"
echo "  tail -f ${LOGS_DIR}/I60_monthly_training.log"
echo "======================================================================"





