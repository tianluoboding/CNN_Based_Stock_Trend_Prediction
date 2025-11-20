#!/bin/bash
# I60 Full训练监控脚本

echo "========================================================================"
echo "  I60 Full训练监控"
echo "========================================================================"

# 检查进程
if [ -f /u/erdos/csga/yt35/project/logs/I60_full_training.pid ]; then
    PID=$(cat /u/erdos/csga/yt35/project/logs/I60_full_training.pid)
    if ps -p $PID > /dev/null 2>&1; then
        echo "✅ 训练进程运行中 (PID: $PID)"
    else
        echo "❌ 训练进程已停止"
    fi
else
    echo "❌ 未找到PID文件"
fi

echo ""
echo "【最近训练日志】"
echo "------------------------------------------------------------------------"
if [ -f /u/erdos/csga/yt35/project/logs/I60_full_training.log ]; then
    tail -50 /u/erdos/csga/yt35/project/logs/I60_full_training.log
else
    echo "日志文件不存在"
fi

echo ""
echo "【GPU使用情况】"
echo "------------------------------------------------------------------------"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv
else
    echo "nvidia-smi 不可用"
fi

echo ""
echo "【磁盘空间】"
echo "------------------------------------------------------------------------"
df -h /u/erdos | tail -1

echo ""
echo "【Checkpoint文件】"
echo "------------------------------------------------------------------------"
ls -lh /u/erdos/csga/yt35/project/models/I60/I60_full_* 2>/dev/null | tail -5 || echo "暂无checkpoint"

echo ""
echo "========================================================================"
echo "  监控完成 - $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================================"


