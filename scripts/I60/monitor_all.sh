#!/bin/bash
# 统一监控I60训练和数据生成进度

echo "========================================================================"
echo "  I60 任务监控面板"
echo "========================================================================"
echo ""

# 检查node001训练任务
echo "【1】node001 - I60 Mini训练"
echo "------------------------------------------------------------------------"
if [ -f /u/erdos/csga/yt35/project/logs/I60_mini_training.pid ]; then
    TRAIN_PID=$(cat /u/erdos/csga/yt35/project/logs/I60_mini_training.pid)
    if ps -p $TRAIN_PID > /dev/null 2>&1; then
        echo "✅ 状态: 运行中 (PID: $TRAIN_PID)"
        echo ""
        echo "最新日志 (最后10行):"
        tail -10 /u/erdos/csga/yt35/project/logs/I60_mini_training.log
    else
        echo "❌ 状态: 已停止"
        echo ""
        echo "最后日志:"
        tail -5 /u/erdos/csga/yt35/project/logs/I60_mini_training.log
    fi
else
    echo "⚠️  未找到训练PID文件"
fi

echo ""
echo ""

# 检查node002数据生成任务
echo "【2】node002 - I60 Full数据生成"
echo "------------------------------------------------------------------------"
if [ -f /u/erdos/csga/yt35/project/logs/I60_full_generation.pid ]; then
    GEN_PID=$(cat /u/erdos/csga/yt35/project/logs/I60_full_generation.pid)
    if ps -p $GEN_PID > /dev/null 2>&1; then
        echo "✅ 状态: 运行中 (PID: $GEN_PID)"
        echo ""
        echo "最新日志 (最后10行):"
        tail -10 /u/erdos/csga/yt35/project/logs/I60_full_generation.log
    else
        echo "❌ 状态: 已停止"
        echo ""
        echo "最后日志:"
        tail -5 /u/erdos/csga/yt35/project/logs/I60_full_generation.log
    fi
else
    echo "⚠️  未找到数据生成PID文件"
fi

echo ""
echo ""

# 磁盘空间检查
echo "【3】磁盘空间使用"
echo "------------------------------------------------------------------------"
df -h /u/erdos/csga/yt35/project/ | grep -E "Filesystem|erdos"

echo ""
echo ""

# 数据集大小
echo "【4】数据集大小"
echo "------------------------------------------------------------------------"
if [ -d /u/erdos/csga/yt35/project/img_data/I60_mini ]; then
    echo "I60_mini: $(du -sh /u/erdos/csga/yt35/project/img_data/I60_mini | cut -f1)"
fi
if [ -d /u/erdos/csga/yt35/project/img_data/I60_full ]; then
    echo "I60_full: $(du -sh /u/erdos/csga/yt35/project/img_data/I60_full | cut -f1)"
fi

echo ""
echo "========================================================================"
echo "  监控完成 - $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================================"





