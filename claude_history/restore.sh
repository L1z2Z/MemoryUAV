#!/bin/bash
# 新服务器 clone 本仓库后运行一次：把 Claude Code 对话历史 + 记忆恢复到 ~/.claude/
#   bash claude_history/restore.sh
# 说明：
# - 对话转录（*.jsonl）与记忆（memory/）来自旧机器 ~/.claude/projects/<slug>/；
#   Claude Code 按"仓库绝对路径"生成 slug（/ 替换为 -，如
#   /home/hhl/TravelUAV/TravelUAV → -home-hhl-TravelUAV-TravelUAV），本脚本按新机器
#   的实际 clone 路径重算 slug 并落到正确位置，cd 进仓库后 claude 直接续用。
# - settings.json 只提供脱敏模板（含 ANTHROPIC_AUTH_TOKEN 占位符），不会覆盖本机已有配置。
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
SRC="$HERE/dot-claude"
OLD_SLUG="-home-hhl-TravelUAV-TravelUAV"
SLUG="$(printf '%s' "$REPO" | sed 's#/#-#g')"

mkdir -p ~/.claude/projects
DST=~/.claude/projects/"$SLUG"
if [ -e "$DST" ] && [ ! -e "$DST/.restored-from-repo" ]; then
    echo "跳过：$DST 已存在且不是本仓库恢复的副本（如需覆盖请先手动删除）"
else
    rm -rf "$DST"
    cp -r "$SRC/projects/$OLD_SLUG" "$DST"
    touch "$DST/.restored-from-repo"
    echo "已恢复对话历史 + 记忆 → $DST（memory/MEMORY.md 为记忆索引，claude 启动自动加载）"
fi

[ -e ~/.claude/history.jsonl ] || cp "$SRC/history.jsonl" ~/.claude/history.jsonl
if [ ! -e ~/.claude/settings.json ]; then
    cp "$SRC/settings.template.json" ~/.claude/settings.json
    echo "已生成 ~/.claude/settings.json 模板 —— 请把 ANTHROPIC_AUTH_TOKEN 换成你自己的 token"
fi
echo "完成：cd $REPO && claude"
