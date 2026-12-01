---
name: servers-started-only-by-user
description: 绝不自己启动 AirSim simulator server（或任何 server），只能由用户启动；需要时提醒用户去启动
metadata: 
  node_type: memory
  type: feedback
  originSessionId: be1471fc-3675-43cd-a74f-849186e19d0f
  modified: 2026-09-29T05:17:46.212Z
---

2026-09-27：我帮用户顺手启动了 AirVLNSimulatorServerTool（30024），用户要求关掉并立规矩：以后 server 只能由用户本人启动。

**Why:** simulator server 会拉起 UE 地图二进制、占用 GPU 渲染资源，用户需要自己掌控 server 的生命周期（端口规划、GPU 分配、何时释放）；我代起会打乱他的资源调度，且他可能不知道多了一个后台服务在跑。

**How to apply:** eval/dagger 前检查端口（`ss -tln | grep 300xx`），没起就明确告诉用户"需要你启动 server"并给出确切命令（脚本尾部注释里有），等他启动；绝不自己 `nohup python AirVLNSimulatorServerTool.py`。相关：[[traveluav-memory-module-project]]
