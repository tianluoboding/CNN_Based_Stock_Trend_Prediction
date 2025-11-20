#!/bin/bash
# 自动化脚本：等待数据生成完成后自动启动训练

PROJECT_DIR="/u/erdos/csga/yt35/project"
DATA_GEN_PID_FILE="$PROJECT_DIR/logs/I60_mini_generation.pid"
DATA_GEN_LOG="$PROJECT_DIR/logs/I60_mini_generation.log"
TRAIN_SCRIPT="$PROJECT_DIR/scripts/I60/train_I60_mini.py"
TRAIN_LOG="$PROJECT_DIR/logs/I60_mini_training.log"
TRAIN_PID_FILE="$PROJECT_DIR/logs/I60_mini_training.pid"

echo "=========================================="
echo "I60 Mini自动化训练启动器"
echo "=========================================="
echo ""

# 检查数据生成是否完成
if [ -f "$DATA_GEN_PID_FILE" ]; then
    DATA_GEN_PID=$(cat "$DATA_GEN_PID_FILE")
    
    echo "检测到数据生成任务 (PID: $DATA_GEN_PID)"
    echo "等待数据生成完成..."
    echo ""
    
    # 等待数据生成进程结束
    while ps -p $DATA_GEN_PID > /dev/null 2>&1; do
        sleep 60  # 每分钟检查一次
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] 数据生成进行中..."
        tail -3 "$DATA_GEN_LOG"
        echo ""
    done
    
    echo "✓ 数据生成已完成！"
    echo ""
    
    # 检查数据生成是否成功
    if grep -q "全部完成" "$DATA_GEN_LOG"; then
        echo "✓ 数据生成成功，准备启动训练..."
        echo ""
        
        # 等待5秒
        sleep 5
        
        # 启动训练
        cd "$PROJECT_DIR"
        nohup python -u "$TRAIN_SCRIPT" > "$TRAIN_LOG" 2>&1 &
        TRAIN_PID=$!
        echo $TRAIN_PID > "$TRAIN_PID_FILE"
        
        echo "✓ 训练任务已启动！"
        echo "  PID: $TRAIN_PID"
        echo "  日志: $TRAIN_LOG"
        echo ""
        echo "监控命令:"
        echo "  tail -f $TRAIN_LOG"
        echo "  bash $PROJECT_DIR/scripts/I60/monitor_I60_mini.sh"
        
    else
        echo "✗ 数据生成失败，请检查日志:"
        echo "  tail -50 $DATA_GEN_LOG"
        exit 1
    fi
    
else
    echo "✗ 未找到数据生成PID文件"
    echo "请先运行数据生成脚本"
    exit 1
fi

echo ""
echo "=========================================="



