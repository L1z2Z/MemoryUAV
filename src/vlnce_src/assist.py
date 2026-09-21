import numpy as np
import math
import torch
import cv2
import os
from PIL import Image
from src.vlnce_src.env_uav import RGB_FOLDER, DEPTH_FOLDER
from collections import deque
class Assist:
    def __init__(self, always_help = False, use_gt = False, device=0,
                 no_help=False, memory_help=False, memory_help_radius=15.0):
        self.always_help = always_help
        self.use_gt = use_gt
        # no_help: 完全不提供任何帮助（notices 全 None，走默认 stage）
        # memory_help: 用记忆点进度词表（替代目标导航 5 词表），每步都给
        self.no_help = no_help
        self.memory_help = memory_help
        self.memory_help_radius = memory_help_radius
        self.dino_monitor = None
        self.dino_results = []
        self.depth_results = []
        self.recent_help_deque = deque(maxlen=9)
    
    def find_shortest_pos(self, cur_pos, traj):
        x, y, z = cur_pos[0], cur_pos[1], cur_pos[2]
        shortest_distance = 99999
        shortest_pos = None
        true_index = -1
        for i in range(len(traj)):
            pos = traj[i]['position']
            cur_distance = math.sqrt((pos[0]-x)**2 + (pos[1]-y)**2)
            if cur_distance < shortest_distance:
                shortest_distance = cur_distance
                shortest_pos = pos
                true_index = i

        shortest_distance = 99999
        shortest_pos = None
        for i in range(min(true_index, len(traj)-1), len(traj)):
            pos = traj[i]['position']
            cur_distance = math.sqrt((pos[0]-x)**2 + (pos[1]-y)**2)
            if (cur_distance < shortest_distance and cur_distance > 3) or (i == len(traj) - 1):
                shortest_distance = cur_distance
                shortest_pos = pos
                break

        return shortest_pos

    def check_collision_by_depth(self, episodes, current_observations, collisions, dones):
        for i, prev_episode in enumerate(episodes):
            collision_type = None
            if collisions[i]:
                collision_type = 'already'
                if not dones[i]:
                    dones[i] = True
                continue
            
            diffs = []
            close_collision = False
            current_episode = current_observations[i]
            for cid, camera_name in enumerate(DEPTH_FOLDER):
                diff = np.mean(np.abs(prev_episode[-1]['depth'][cid] - current_episode[-1]['depth'][cid]))
                zero_cnt  = (current_episode[-1]['depth'][cid] <= 1).sum()
                if zero_cnt > 0.1 * current_episode[-1]['depth'][cid].size:
                    close_collision = True
                diffs.append(diff)
            distance = np.array(prev_episode[-1]["sensors"]["state"]["position"]) - np.array(current_episode[-1]["sensors"]["state"]["position"])
            distance = np.linalg.norm(np.array(distance))
            diffs = np.array(diffs)
            # 注：原 'tiny diff'（深度图几乎不变）与 'distance'（位移<0.1m）两类
            # "静止=碰撞" 判定已删除——静止现在是合法终止信号（静止终止判据），
            # 把悬停判成坠机会屠杀慢启动/收尾悬停的 episode（实测 45% 首步被判死）。
            # 真实贴近碰撞由深度零值占比（close）捕捉。
            if close_collision:
                collision_type = 'close'
            else:
                collision_type = None
            
            if collision_type is not None:
                print('collision type: ', collision_type)
            collisions[i] = close_collision
            if collisions[i] and not dones[i]:
                dones[i] = True
        return collisions, dones
    
    def apply_avoidance(self, waypoints_world, episodes):
        """仅避障辅助（L3，动作层）：深度检测贴近障碍时，收缩该步水平推进并
        强制爬升。任务无关——不依赖指令/目标语义，不碰 prompt。原地修改并返回。
        深度约定与 depth_detection 一致（中心裁剪最小值 /2.55 = 米）。"""
        for i, wps in enumerate(waypoints_world):
            ep = episodes[i]
            if "depth" not in ep[-1] or "sensors" not in ep[-1]:
                continue
            depths = []
            for cid in range(len(RGB_FOLDER)):
                img = np.array(ep[-1]["depth"][cid])[64:192, 64:192]
                depths.append(float(img.min()) / 2.55)  # [front,left,right,rear,down]
            cur = np.array(ep[-1]["sensors"]["state"]["position"], dtype=float)
            stop_and_climb = depths[0] < 8.0 or depths[1] < 5.0 or depths[2] < 5.0
            climb_only = depths[4] < 4.0
            if not (stop_and_climb or climb_only):
                continue
            for k in range(len(wps)):
                wp = np.array(wps[k], dtype=float)
                if stop_and_climb:
                    wp[0], wp[1] = cur[0], cur[1]  # 取消水平推进
                # NED 下 z 越小越高：至少爬升 2m 应取 min(cur-2)。原 max(cur+2)
                # 是符号反了的"下潜 2m"——counting 固定出生点下方 1.96m 有灌木，
                # 触发后直接扎进灌木（down 相机 100% 零值→误判坠机），19/19 全灭。
                wp[2] = min(wp[2], cur[2] - 2.0)
                wps[k] = wp.tolist()
        return waypoints_world

    def depth_detection(self, episodes):
        self.depth_results = []
        is_helps = [False for _ in range(len(episodes))]
        for i in range(len(episodes)):
            depth_result = []
            for cid, camera_name in enumerate(RGB_FOLDER):       
                img_src = episodes[i][-1]['depth'][cid]
                img_src = np.array(img_src[64:192, 64:192])
                depth = min(min(row) for row in img_src) / 2.55
                depth_result.append(depth)
                if 'down' in camera_name and depth < 7:
                    is_helps[i] = True
                elif ('left' in camera_name or 'right' in camera_name) and depth < 7:
                    is_helps[i] = True
                elif 'front' in camera_name and depth < 10:
                    is_helps[i] = True
            self.depth_results.append(depth_result)
        return is_helps
    
    def judge_helps(self, episodes, object_infos):
        is_helps = self.depth_detection(episodes)
        self.dino_target_detection(episodes, object_infos)
        for i in range(len(episodes)):
            if any(self.dino_results[i]):
                is_helps[i] = True
        print("judge_helps:", is_helps)
        print("dino_results:", self.dino_results)
        print("depth_reslts:", self.depth_results)
        return is_helps
    
    def get_assist_notice_with_gt(self, episodes, trajs, is_helps):
        try:
            assist_notices = [None for _ in range(len(episodes))]
            for i in range(len(episodes)):
                if not is_helps[i]:
                    continue
                ep = episodes[i]
                if len(ep) < 6:
                    assist_notices[i] = 'take off'
                    continue
                traj = trajs[i]

                pre_pos = ep[-6]["sensors"]["state"]["position"]
                cur_pos = ep[-1]["sensors"]["state"]["position"]
                shortest_pos = self.find_shortest_pos(cur_pos=cur_pos, traj=traj)
                pre_vec = np.array(cur_pos) - np.array(pre_pos)
                cur_vec = np.array(shortest_pos) - np.array(cur_pos)
                axis_ratio = np.abs(cur_vec) / np.linalg.norm(cur_vec)

                last_pos = traj[-1]['position']
                distance_to_end = np.linalg.norm(np.array(cur_pos[0:2]) - np.array(last_pos[0:2]))
                state = 'cruise'

                if np.argmax(axis_ratio) == 2 or cur_vec[2] < 0 or distance_to_end < 10: 
                    if cur_vec[2] < -3:
                        state = 'take off'
                    elif cur_vec[2] < 0:
                        if self.always_help:
                            self.depth_detection(episodes)
                        if self.depth_results[i][-1] < 7:
                            state = 'take off' 
                        else:
                            pre_vec = pre_vec[0:2] 
                            cur_vec = cur_vec[0:2]
                            delta_angle = np.arccos(np.dot(pre_vec, cur_vec) / (np.linalg.norm(pre_vec) + 1e-6) / (np.linalg.norm(cur_vec) + 1e-6)) * 180 / np.pi
                            if delta_angle > 20:
                                if int(np.cross(pre_vec, cur_vec)) > 0:
                                    state = 'right'
                                else:
                                    state = 'left'  
                    elif cur_vec[2] > 7 or distance_to_end < 10:
                        state = 'landing'
                    else:
                        pre_vec = pre_vec[0:2] 
                        cur_vec = cur_vec[0:2]
                        delta_angle = np.arccos(np.dot(pre_vec, cur_vec) / (np.linalg.norm(pre_vec) + 1e-6) / (np.linalg.norm(cur_vec) + 1e-6)) * 180 / np.pi
                        if delta_angle > 20:
                            if int(np.cross(pre_vec, cur_vec)) > 0:
                                state = 'right'
                            else:
                                state = 'left'  
                else:
                    pre_vec = pre_vec[0:2] 
                    cur_vec = cur_vec[0:2]
                    delta_angle = np.arccos(np.dot(pre_vec, cur_vec) / (np.linalg.norm(pre_vec) + 1e-6) / (np.linalg.norm(cur_vec) + 1e-6)) * 180 / np.pi
                    if delta_angle > 20:
                        if int(np.cross(pre_vec, cur_vec)) > 0:
                            state = 'right'
                        else:
                            state = 'left'
                assist_notices[i] = state
        except Exception as e:
            import pdb; pdb.set_trace()
            print(f'Debug: {e}')
        
        return assist_notices
    
    def get_assist_notice_with_rule(self, episodes, object_infos, target_positions, is_helps):
        assist_notices = [None for _ in range(len(episodes))]
        if self.always_help:
            self.depth_detection(episodes)
            self.dino_target_detection(episodes, object_infos)
        for i in range(len(episodes)):
            if not is_helps[i]:
                continue
            ep = episodes[i]
            depth_result = self.depth_results[i]
            dino_result = self.dino_results[i]
            target_position = target_positions[i]
            if dino_result[RGB_FOLDER.index('frontcamera')] or dino_result[RGB_FOLDER.index('downcamera')]:
                assist_notices[i] = 'landing'
            elif depth_result[RGB_FOLDER.index('leftcamera')] < 7 or depth_result[RGB_FOLDER.index('rightcamera')] < 7:
                if depth_result[RGB_FOLDER.index('leftcamera')] < depth_result[RGB_FOLDER.index('rightcamera')]:
                    assist_notices[i] = 'right'
                elif depth_result[RGB_FOLDER.index('leftcamera')] > depth_result[RGB_FOLDER.index('rightcamera')]:
                    assist_notices[i] = 'left'
            elif dino_result[RGB_FOLDER.index('leftcamera')] or dino_result[RGB_FOLDER.index('rightcamera')]:
                if dino_result[RGB_FOLDER.index('leftcamera')] and dino_result[RGB_FOLDER.index('rightcamera')]:
                    assist_notices[i] = 'cruise'
                elif dino_result[RGB_FOLDER.index('leftcamera')]:
                    assist_notices[i] = 'left'
                else:
                    assist_notices[i] = 'right'
            elif depth_result[RGB_FOLDER.index('downcamera')] < 7:
                assist_notices[i] = 'take off'
            elif depth_result[RGB_FOLDER.index('frontcamera')] < 10:
                cur_rot = ep[-1]['sensors']['imu']["rotation"]
                cur_pos = ep[-1]['sensors']['state']['position']
                target_position = np.array(cur_rot).T @ np.array(np.array(target_position) - np.array(cur_pos))
                if target_position[1] < 0:
                    assist_notices[i] = 'left'
                else:
                    assist_notices[i] = 'right'
        return assist_notices

    def get_assist_notice(self, episodes, trajs, object_infos, target_positions, units_raw=None):
        if self.no_help:
            return [None for _ in range(len(episodes))]
        if self.memory_help:
            return self.get_assist_notice_memory(episodes, trajs, units_raw)
        assist_notices = [None for _ in range(len(episodes))]
        is_helps = [False for _ in range(len(episodes))]
        if not self.always_help:
            is_helps = self.judge_helps(episodes, object_infos)
        else:
            is_helps = [True for _ in range(len(episodes))]
        forced_help = [not all([helps[idx] for helps in self.recent_help_deque]) for idx, _ in enumerate(episodes)]
        is_helps = [forced_help[idx] or is_helps[idx] for idx, _ in enumerate(episodes)]
        self.recent_help_deque.append(is_helps)
        if self.use_gt:
            assist_notices = self.get_assist_notice_with_gt(episodes, trajs, is_helps)
        else:
            assist_notices = self.get_assist_notice_with_rule(episodes, object_infos, target_positions, is_helps)
        return assist_notices

    def get_assist_notice_memory(self, episodes, trajs, units_raw):
        """记忆基准的记忆点进度提示。
        记忆点 = instruction_units 中带 traj_idx 的单元（GT 轨迹 0-based 行号）。
        无状态统计：UAV 已飞路径（episodes 内全部历史观测位置）中，落入各记忆点
        memory_help_radius 半径内的个数 x，提示"已抵达x个记忆点，需要前往第x+1
        个记忆点"；全部抵达后提示完成。无 units 的老数据不提供记忆帮助（None）。
        注：该词表与训练 prompt（take off/landing/left/right/cruise）不同分布，
        属记忆基准专用引导，与无助基线对比使用。"""
        assist_notices = [None for _ in range(len(episodes))]
        for i in range(len(episodes)):
            units = units_raw[i] if units_raw is not None else None
            if not units:
                continue
            mp_rows = [u['traj_idx'] for u in units if u.get('traj_idx') is not None]
            traj = trajs[i]
            mp_positions = [
                np.array(traj[r]['position']) for r in mp_rows if r < len(traj)
            ]
            if not mp_positions:
                continue
            visited = [
                np.array(obs['sensors']['state']['position']) for obs in episodes[i]
            ]
            if not visited:
                continue
            # 前缀语义：按记忆点顺序计数，直到第一个未进入半径的——
            # 记忆任务轨迹常绕圈重访，无序计数会提前计入后方的记忆点
            reached = 0
            for mp in mp_positions:
                if min(float(np.linalg.norm(v - mp)) for v in visited) < self.memory_help_radius:
                    reached += 1
                else:
                    break
            if reached < len(mp_positions):
                assist_notices[i] = f"已抵达{reached}个记忆点，需要前往第{reached + 1}个记忆点"
            else:
                assist_notices[i] = f"已抵达全部{len(mp_positions)}个记忆点"
        return assist_notices

    def dino_target_detection(self, episodes, object_infos) -> list[list]:
        target_detections = []
        if self.dino_monitor is None:
            from src.vlnce_src.dino_monitor_online import DinoMonitor
            self.dino_monitor = DinoMonitor.get_instance()
        for idx, (epi, obj_info) in enumerate(zip(episodes, object_infos)):
            cameras_detect = [False] * len(RGB_FOLDER)
            for cid, camera_name in enumerate(RGB_FOLDER):       
                img = Image.fromarray(epi[-1]['rgb'][cid])
                boxes, _ = self.dino_monitor.detect(img, obj_info)
                if len(boxes) > 0:
                    cameras_detect[cid] = True
                # dest = cv2.cvtColor(img_src, cv2.COLOR_RGB2BGR)
                # if len(boxes) > 0:
                #     for point in boxes:
                #         point = list(map(int, point))
                #         dest = cv2.rectangle(dest, point[0:2], point[2:], (0,0,255), thickness=None, lineType=None, shift=None)
                #     cv2.imwrite(os.path.join(f'test/dino_{idx}_{prompt}_{camera_name}.png'), dest)
            target_detections.append(cameras_detect)
        self.dino_results = target_detections
        return target_detections


if __name__ == '__main__':
    ass = Assist()
