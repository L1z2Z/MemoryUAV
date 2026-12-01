# Claude Code 历史与记忆备份（服务器迁移用）

本目录是旧服务器 `~/.claude/` 中与本项目相关的 Claude Code 状态快照（2026-10-21），
放在仓库里随代码一起迁移；**所有 token/API key 已脱敏**（`[REMOVED_*]` / 占位符）。

```
claude_history/
├── restore.sh                 # 新机器恢复脚本（见下）
├── dot-claude/
│   ├── projects/-home-hhl-TravelUAV-TravelUAV/   # 对话转录 *.jsonl（含子目录）+ memory/ 记忆
│   ├── history.jsonl          # prompt 历史
│   └── settings.template.json # settings.json 脱敏模板（ANTHROPIC_AUTH_TOKEN 为占位符）
```

## 新服务器使用

```bash
git clone https://github.com/L1z2Z/MemoryUAV.git ~/TravelUAV/TravelUAV
bash ~/TravelUAV/TravelUAV/claude_history/restore.sh   # 恢复到 ~/.claude/
# 编辑 ~/.claude/settings.json 填入自己的 ANTHROPIC_AUTH_TOKEN
cd ~/TravelUAV/TravelUAV && claude
```

恢复后 Claude Code 会加载 `memory/MEMORY.md` 记忆索引；旧会话转录按新机器的仓库路径
重算 slug 落位（slug = 仓库绝对路径把 `/` 换成 `-`），路径不同也能生效。

## 更新快照

迁移前若在本机继续用了 Claude，重新同步一份再提交：
`rm -rf claude_history/dot-claude/projects/-home-hhl-TravelUAV-TravelUAV && cp -r ~/.claude/projects/-home-hhl-TravelUAV-TravelUAV claude_history/dot-claude/projects/`
（注意转录可能含敏感输出，提交前 grep 一遍 `sk-`/`token`。）
