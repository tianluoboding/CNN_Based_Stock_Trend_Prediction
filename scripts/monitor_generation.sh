#!/bin/bash
# 监控脚本

PID_FILE=~/project/scripts/generation.pid
LOG_FILE=$(ls -t ~/project/scripts/generation_*.log 2>/dev/null | head -1)

echo "================================"
echo "图像生成监控报告"
echo "时间: $(date)"
echo "================================"

# 检查进程
if [ -f "$PID_FILE" ]; then
    PID=$(cat $PID_FILE)
    if ps -p $PID > /dev/null; then
        echo "✅ 进程状态: 运行中 (PID: $PID)"
        echo "   运行时间: $(ps -p $PID -o etime= | tr -d ' ')"
        echo "   内存使用: $(ps -p $PID -o rss= | awk '{printf "%.1f MB", $1/1024}')"
    else
        echo "❌ 进程状态: 已停止"
    fi
fi

# 检查日志
if [ -f "$LOG_FILE" ]; then
    echo ""
    echo "📊 进度信息:"
    COMPLETED=$(grep -c "批次.*完成" "$LOG_FILE")
    echo "   已完成批次: $COMPLETED / 7"
    echo ""
    echo "最近进展:"
    tail -5 "$LOG_FILE" | grep -E "(批次|✅|成功)"
fi

# 检查磁盘
echo ""
echo "💾 磁盘使用:"
df -h | grep erdos | awk '{print "   已用: "$3" / "$2" ("$5")"}'

# 检查输出
OUTPUT_DIR=~/project/img_data/monthly_20d
if [ -d "$OUTPUT_DIR" ]; then
    FILE_COUNT=$(ls $OUTPUT_DIR/*.dat 2>/dev/null | wc -l)
    TOTAL_SIZE=$(du -sh $OUTPUT_DIR 2>/dev/null | awk '{print $1}')
    echo ""
    echo "📁 输出文件:"
    echo "   已生成批次: $FILE_COUNT"
    echo "   总大小: $TOTAL_SIZE"
fi

echo "================================"
