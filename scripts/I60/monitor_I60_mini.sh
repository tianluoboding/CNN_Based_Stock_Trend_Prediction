#!/bin/bash
# I60 Mini任务监控脚本

PROJECT_DIR="/u/erdos/csga/yt35/project"
LOG_FILE="$PROJECT_DIR/logs/I60_mini_generation.log"
PID_FILE="$PROJECT_DIR/logs/I60_mini_generation.pid"

echo "=========================================="
echo "I60 Mini数据生成 - 任务监控"
echo "=========================================="
echo ""

# 检查进程状态
if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if ps -p $PID > /dev/null 2>&1; then
        echo "✓ 任务运行中 (PID: $PID)"
        echo ""
        
        # 显示进程信息
        echo "进程信息:"
        ps -p $PID -o pid,ppid,cmd,%cpu,%mem,etime
        echo ""
        
        # 显示最新日志
        echo "最新日志 (最后20行):"
        echo "----------------------------------------"
        tail -20 "$LOG_FILE"
        echo "----------------------------------------"
        echo ""
        
        # 检查输出文件
        OUTPUT_DIR="$PROJECT_DIR/img_data/I60_mini"
        if [ -d "$OUTPUT_DIR" ]; then
            echo "输出目录内容:"
            ls -lh "$OUTPUT_DIR" 2>/dev/null || echo "  (暂无文件)"
        fi
        
    else
        echo "✗ 任务已结束 (PID: $PID)"
        echo ""
        echo "查看完整日志:"
        echo "  tail -100 $LOG_FILE"
    fi
else
    echo "✗ 未找到PID文件"
fi

echo ""
echo "=========================================="
echo "监控命令:"
echo "  实时查看: tail -f $LOG_FILE"
echo "  停止任务: kill \$(cat $PID_FILE)"
echo "=========================================="



