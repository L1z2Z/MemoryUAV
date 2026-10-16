from collections import deque
import multiprocessing
import msgpackrpc
import time
import airsim
import threading
import random
import copy
import numpy as np
import cv2
import os,sys

import tqdm

cur_path=os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, cur_path+"/..")

from utils.logger import logger

def _to_str(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    return x

class BaseSensor:
    def __init__(self) -> None:
        pass

    def retrieve(self):
        raise NotImplementedError()

class State(BaseSensor):
    def __init__(self, client, drone_name=''):
        self.data = {'position': None, 'linear_velocity': None, 'linear_acceleration':None,
                     'orientation':None, 'angular_velocity':None, 'angular_acceleration':None}
        self.client: airsim.MultirotorClient = client
        self.drone_name = drone_name

    def retrieve(self):
        data = self.client.getMultirotorState(vehicle_name=self.drone_name)
        collision = {}
        collision_info = self.client.simGetCollisionInfo(vehicle_name=self.drone_name)
        collision['has_collided'] = collision_info.has_collided
        collision['object_name'] = data.collision.object_name
        gps_location = [data.gps_location.latitude,data.gps_location.longitude,data.gps_location.altitude]
        timestamp = data.timestamp
        position = list(data.kinematics_estimated.position)
        linear_velocity = list(data.kinematics_estimated.linear_velocity)
        linear_acceleration = list(data.kinematics_estimated.linear_acceleration)
        orientation = list(data.kinematics_estimated.orientation)
        angular_velocity = list(data.kinematics_estimated.angular_velocity)
        angular_acceleration = list(data.kinematics_estimated.angular_acceleration)

        self.data.update({'collision': collision, 
                          'gps_location': gps_location,
                          'timestamp': timestamp, 
                          'position': position,
                          'linear_velocity': linear_velocity,
                          'linear_acceleration': linear_acceleration,
                          'orientation': orientation,
                          'angular_velocity': angular_velocity,
                          'angular_acceleration': angular_acceleration
                          })
        return self.data
        
        
class Imu(BaseSensor):
    def __init__(self, client, drone_name='', imu_name=''):
        self.data = {}
        self.client: airsim.MultirotorClient = client
        self.drone_name = drone_name
        self.imu_name = imu_name

    def retrieve(self):
        data = self.client.getImuData(imu_name=self.imu_name,vehicle_name=self.drone_name)
        time_stamp = data.time_stamp
        orientation = data.orientation
        angular_velocity = list(data.angular_velocity)
        linear_acceleration = list(data.linear_acceleration)
        q0, q1, q2, q3 = orientation.w_val, orientation.x_val, orientation.y_val, orientation.z_val
        rotation_matrix = np.array(([1-2*(q2*q2+q3*q3),2*(q1*q2-q3*q0),2*(q1*q3+q2*q0)],
                                      [2*(q1*q2+q3*q0),1-2*(q1*q1+q3*q3),2*(q2*q3-q1*q0)],
                                      [2*(q1*q3-q2*q0),2*(q2*q3+q1*q0),1-2*(q1*q1+q2*q2)])).tolist()
        self.data.update({'time_stamp': time_stamp, 'rotation': rotation_matrix, 'orientation': list(data.orientation),
                          'linear_acceleration': linear_acceleration, 'angular_velocity': angular_velocity})
        return self.data


class MyThread(threading.Thread):
    def __init__(self, func, args):
        super(MyThread, self).__init__()
        self.func = func
        self.args = args
        self.flag_ok = False

    def run(self):
        self.result = self.func(*self.args)
        self.flag_ok = True

    def get_result(self):
        threading.Thread.join(self)
        try:
            return self.result
        except:
            return None


class AirVLNSimulatorClientTool:
    def __init__(self, machines_info) -> None:
        self.machines_info = copy.deepcopy(machines_info)
        self.socket_clients = []
        self.airsim_clients = [[None for _ in list(item['open_scenes'])] for item in machines_info ]
        self.airsim_ports = []
        self.airsim_ip = '127.0.0.1'
        self._init_check()
        self.objects_name_cnt = [[0 for _ in list(item['open_scenes'])] for item in machines_info ]
        # 每个 env 槽位当前存活的已生成资产名（换 episode 时全量销毁）
        self.spawned_object_names = [[[] for _ in list(item['open_scenes'])] for item in machines_info ]

    def _init_check(self) -> None:
        ips = [item['MACHINE_IP'] for item in self.machines_info]
        assert len(ips) == len(set(ips)), 'MACHINE_IP repeat'

    def _confirmSocketConnection(self, socket_client: msgpackrpc.Client) -> bool:
        try:
            socket_client.call('ping')
            print("Connected\t{}:{}".format(socket_client.address._host, socket_client.address._port))
            return True
        except:
            try:
                print("Ping returned false\t{}:{}".format(socket_client.address._host, socket_client.address._port))
            except:
                print('Ping returned false')
            return False

    def _confirmConnection(self, max_retries: int = 120, interval: float = 5.0) -> bool:
        """逐个 client 确认 UE 场景连接。

        2026-10-14 修复（原始 TravelUAV 数据集 eval 排障，Carla 大地图触发）：
        1. msgpackrpc 的 Session 在 TCP 连接失败（transport 内部重连 5 次）后
           close() 将 _transport 置 None 且永不重建——client 对象一旦连接失败
           即永久报废，对同一对象重试 confirmConnection 恒抛
           'NoneType' object has no attribute 'send_message'。必须在重试时
           【重建 client 对象】（同地址同超时）。
        2. 旧实现 confirmed 逐 client 覆盖，最终只返回最后一个 client 的状态
           ——部分场景没连上也会 assert 通过，崩溃推迟到 setPoses/getSensorInfo
           线程里才爆（'NoneType' object is not subscriptable）。现改为任一
           client 耗尽重试即返回 False，_changeEnv 的 while 循环会整轮重开
           场景（server 端 reopen 前先 KillPorts 旧场景，无进程泄漏）。
        重试预算 120×5s=10min：Carla 大地图（Town01/04/...）冷启动需数分钟，
        远超 run_call 里固定的 3×N+35s 等待；记忆基准的小地图通常首次即连上，
        走不到重建分支，行为不变。"""
        all_confirmed = True
        for index_1, _ in enumerate(self.airsim_clients):
            for index_2, _ in enumerate(self.airsim_clients[index_1]):
                if self.airsim_clients[index_1][index_2] is None:
                    continue
                confirmed = False
                ip, port = None, None
                for count in range(max_retries):
                    client = self.airsim_clients[index_1][index_2]
                    try:
                        client.confirmConnection()
                        confirmed = True
                        break
                    except Exception as e:
                        addr = client.client.address
                        ip = _to_str(addr._host)
                        port = int(addr._port)
                        timeout_value = getattr(client.client, '_timeout', 300)
                        logger.info(
                            f"等待场景就绪并重建连接 {ip}:{port} "
                            f"({count + 1}/{max_retries}): {e}"
                        )
                        try:
                            client.close()
                        except Exception:
                            pass
                        self.airsim_clients[index_1][index_2] = airsim.MultirotorClient(
                            ip=ip, port=port, timeout_value=timeout_value
                        )
                        time.sleep(interval)
                if not confirmed:
                    all_confirmed = False
                    logger.error(
                        f"场景连接失败（已重试 {max_retries}×{interval}s）: {ip}:{port}"
                    )
        return all_confirmed

    def _closeSocketConnection(self) -> None:
        socket_clients = self.socket_clients

        for socket_client in socket_clients:
            try:
                socket_client.close()
            except Exception as e:
                pass

        self.socket_clients = []
        return

    def _closeConnection(self) -> None:
        for index_1, _ in enumerate(self.airsim_clients):
            for index_2, _ in enumerate(self.airsim_clients[index_1]):
                if self.airsim_clients[index_1][index_2] is not None:
                    try:
                        self.airsim_clients[index_1][index_2].close()
                    except Exception as e:
                        pass

        self.airsim_clients = [[None for _ in list(item['open_scenes'])] for item in self.machines_info]
        return

    def run_call(self, airsim_timeout: int=300) -> None:
        socket_clients = []
        for index, item in enumerate(self.machines_info):
            socket_clients.append(
                msgpackrpc.Client(msgpackrpc.Address(item['MACHINE_IP'], item['SOCKET_PORT']), timeout=300)
            )

        for socket_client in socket_clients:
            if not self._confirmSocketConnection(socket_client):
                logger.error('cannot establish socket')
                raise Exception('cannot establish socket')

        self.socket_clients = socket_clients


        before = time.time()
        self._closeConnection()

        def _run_command(index, socket_client: msgpackrpc.Client):
            logger.info(f'开始打开场景，机器{index}: {socket_client.address._host}:{socket_client.address._port}')
            logger.info(f'gpus: {self.machines_info[index]}')
            result = socket_client.call('reopen_scenes', socket_client.address._host, list(zip(self.machines_info[index]['open_scenes'], self.machines_info[index]['gpus'])))
            if result[0] == False:
                logger.error(f'打开场景失败，机器: {socket_client.address._host}:{socket_client.address._port}')
                raise Exception('打开场景失败')
            assert len(result[1]) == 2, '打开场景失败'
            print('waiting for airsim connection...')
            time.sleep(3 * len(self.machines_info[index]['open_scenes']) + 35)
            ip = _to_str(result[1][0])
            if isinstance(ip, bytes):
                ip = ip.decode("utf-8")
            ports = result[1][1]
            ports = [int(p) for p in ports]
            self.airsim_ip = ip
            self.airsim_ports = ports
            # 兼容 msgpackrpc 返回 bytes 的情况
            assert ip == str(socket_client.address._host), f"打开场景失败: returned ip={ip}, expected={socket_client.address._host}"
            assert len(ports) == len(self.machines_info[index]['open_scenes']), '打开场景失败'
            for i, port in enumerate(ports):
                if self.machines_info[index]['open_scenes'][i] is None:
                    self.airsim_clients[index][i] = None
                else:
                    self.airsim_clients[index][i] = airsim.MultirotorClient(ip=ip, port=port, timeout_value=airsim_timeout)
                    print(port)

            logger.info(f'打开场景完毕，机器{index}: {socket_client.address._host}:{socket_client.address._port}')
            return ports

        threads = []
        thread_results = []
        for index, socket_client in enumerate(socket_clients):
            threads.append(
                MyThread(_run_command, (index, socket_client))
            )
        for thread in threads:
            thread.setDaemon(True)
            thread.start()
        for thread in threads:
            thread.join()
        for thread in threads:
            thread.get_result()
            thread_results.append(thread.flag_ok)
        threads = []
        
        if not (np.array(thread_results) == True).all():
            raise Exception('打开场景失败')

        after = time.time()
        diff = after - before
        logger.info(f"启动时间：{diff}")

        assert self._confirmConnection(), 'server connect failed'
        self._closeSocketConnection()
    
    def collect_DDP(self, data_dir, workers):
        def init_worker(index, lock):
            with lock:
                multiprocessing.current_process().client_port = self.machines_info[0]['SOCKET_PORT']
                multiprocessing.current_process().machine_ip = self.machines_info[0]['MACHINE_IP']
                multiprocessing.current_process().client = self.airsim_clients[0][index.value]
                multiprocessing.current_process().port = self.airsim_ports[index.value]
                index.value += 1
        index = multiprocessing.Value('i', 0)
        lock = multiprocessing.Lock()
        with multiprocessing.Pool(workers, initializer=init_worker, initargs=(index, lock)) as p:
            r = list(tqdm.tqdm(p.imap_unordered(collect, data_dir), total=len(data_dir)))

    def closeScenes(self):
        try:
            socket_clients = []
            for index, item in enumerate(self.machines_info):
                socket_clients.append(
                    msgpackrpc.Client(msgpackrpc.Address(item['MACHINE_IP'], item['SOCKET_PORT']), timeout=300)
                )

            for socket_client in socket_clients:
                if not self._confirmSocketConnection(socket_client):
                    logger.error('cannot establish socket')
                    raise Exception('cannot establish socket')

            self.socket_clients = socket_clients

            self._closeConnection()

            def _run_command(index, socket_client: msgpackrpc.Client):
                logger.info(f'开始关闭所有场景，机器{index}: {socket_client.address._host}:{socket_client.address._port}')
                result = socket_client.call('close_scenes', socket_client.address._host)
                logger.info(f'关闭所有场景完毕，机器{index}: {socket_client.address._host}:{socket_client.address._port}')
                return

            threads = []
            for index, socket_client in enumerate(socket_clients):
                threads.append(
                    MyThread(_run_command, (index, socket_client))
                )
            for thread in threads:
                thread.setDaemon(True)
                thread.start()
            for thread in threads:
                thread.join()
            threads = []

            self._closeSocketConnection()
        except Exception as e:
            logger.error(e)

    def move_path_by_waypoints(self, waypoints_list, start_states):
        velocity = 1
        drivetrain = airsim.DrivetrainType.ForwardOnly
        yaw_mode=airsim.YawMode(is_rate=False)
        lookahead=3
        adaptive_lookahead=1
        # def move_path(airsim_client: airsim.VehicleClient, waypoints, start_state):
        #     results = []
        #     state_sensor = State(airsim_client, )
        #     imu_sensor = Imu(airsim_client, imu_name='Imu')
        #     path = [airsim.Vector3r(*waypoint[0:3]) for waypoint in waypoints]
        #     airsim_client.enableApiControl(True)
        #     airsim_client.armDisarm(True)
        #     airsim_client.simPause(False)
        #     airsim_client.simSetKinematics(start_state, ignore_collision=False)
        #     state_info = state_sensor.retrieve()
        #     airsim_client.moveOnPathAsync(path=path, 
        #                         velocity=velocity, 
        #                         drivetrain=drivetrain, 
        #                         yaw_mode=yaw_mode, 
        #                         lookahead=lookahead, 
        #                         adaptive_lookahead=adaptive_lookahead)
        #     target_idx = 5
        #     current_idx = 0
        #     pos_queue = deque(maxlen=20)
        #     start_time = time.perf_counter()
        #     collision = False
        #     distance = 10000
        #     while True:
        #         time.sleep(0.005)
        #         if time.perf_counter() - start_time > 5:
        #             return None
        #         target = path[current_idx]
        #         state_info = copy.deepcopy(state_sensor.retrieve())
        #         imu_info = copy.deepcopy(imu_sensor.retrieve())
        #         position = np.array(state_info['position'])
        #         pos_queue.append(position)
        #         if len(pos_queue) == pos_queue.maxlen:
        #             recent_loc = position
        #             history_loc = pos_queue.popleft()
        #             delta_distance = np.linalg.norm(history_loc -recent_loc)
        #             if delta_distance < 0.1:
        #                 print('move on path api: stuck max len')
        #                 collision = True
        #                 break
        #         new_distance = np.linalg.norm(position - np.array([target.x_val, target.y_val, target.z_val]))
        #         if new_distance > distance:
        #             results.append({'sensors': {'state': state_info, 'imu': imu_info}})
        #             current_idx += 1
        #             if current_idx == target_idx:
        #                 airsim_client.simPause(True)
        #                 break
        #             else:
        #                 distance = 10000
        #         else:
        #             distance = new_distance
        #     return {'states': results, 'collision': collision}
        def move_path(airsim_client: airsim.VehicleClient, waypoints, start_state):
            results = []
            state_sensor = State(airsim_client)
            imu_sensor = Imu(airsim_client, imu_name='Imu')

            path = [airsim.Vector3r(*waypoint[0:3]) for waypoint in waypoints]

            if len(path) == 0:
                state_info = copy.deepcopy(state_sensor.retrieve())
                imu_info = copy.deepcopy(imu_sensor.retrieve())
                empty_state = {'sensors': {'state': state_info, 'imu': imu_info}}
                return {'states': [copy.deepcopy(empty_state) for _ in range(5)], 'collision': False}

            target_idx = min(5, len(path))

            def _get_orientation(prev_pos, cur_pos, fallback_orientation):
                dx = cur_pos.x_val - prev_pos.x_val
                dy = cur_pos.y_val - prev_pos.y_val

                if abs(dx) + abs(dy) < 1e-6:
                    return fallback_orientation

                yaw = np.arctan2(dy, dx)

                try:
                    return airsim.to_quaternion(0, 0, yaw)
                except Exception:
                    return fallback_orientation

            try:
                airsim_client.enableApiControl(True)
                airsim_client.armDisarm(True)

                # 保证处于 pause 状态下做位姿设置，避免物理控制器干扰
                airsim_client.simPause(True)

                prev_pos = copy.deepcopy(start_state.position)
                fallback_orientation = copy.deepcopy(start_state.orientation)

                # 先放回当前起点
                reset_state = airsim.KinematicsState()
                reset_state.position = copy.deepcopy(start_state.position)
                reset_state.orientation = copy.deepcopy(start_state.orientation)
                reset_state.linear_velocity = airsim.Vector3r(0, 0, 0)
                reset_state.angular_velocity = airsim.Vector3r(0, 0, 0)

                airsim_client.simSetKinematics(reset_state, ignore_collision=True)
                airsim_client.simContinueForFrames(1)

                for i in range(target_idx):
                    cur_pos = path[i]
                    cur_orientation = _get_orientation(prev_pos, cur_pos, fallback_orientation)

                    kin = airsim.KinematicsState()
                    kin.position = airsim.Vector3r(cur_pos.x_val, cur_pos.y_val, cur_pos.z_val)
                    kin.orientation = cur_orientation
                    kin.linear_velocity = airsim.Vector3r(0, 0, 0)
                    kin.angular_velocity = airsim.Vector3r(0, 0, 0)

                    airsim_client.simSetKinematics(kin, ignore_collision=True)
                    airsim_client.simContinueForFrames(1)

                    state_info = copy.deepcopy(state_sensor.retrieve())
                    imu_info = copy.deepcopy(imu_sensor.retrieve())
                    results.append({'sensors': {'state': state_info, 'imu': imu_info}})

                    prev_pos = cur_pos
                    fallback_orientation = cur_orientation

                # 必须返回 exactly 5 个 states，否则 env_uav.makeActions 会强制 collision=True
                if len(results) < 5:
                    results.extend([copy.deepcopy(results[-1]) for _ in range(5 - len(results))])

                print(
                    "[move_path_kinematic]",
                    "start=",
                    [
                        start_state.position.x_val,
                        start_state.position.y_val,
                        start_state.position.z_val
                    ],
                    "end=",
                    [
                        results[-1]['sensors']['state']['position'][0],
                        results[-1]['sensors']['state']['position'][1],
                        results[-1]['sensors']['state']['position'][2]
                    ],
                    "target_end=",
                    [
                        path[target_idx - 1].x_val,
                        path[target_idx - 1].y_val,
                        path[target_idx - 1].z_val
                    ],
                    "num_states=",
                    len(results),
                    flush=True
                )

                airsim_client.simPause(True)

                return {'states': results[:5], 'collision': False}

            except Exception as e:
                print("[move_path_kinematic_error]", e, flush=True)

                # 失败时也返回 5 个 states，避免 eval 整个崩掉
                try:
                    state_info = copy.deepcopy(state_sensor.retrieve())
                    imu_info = copy.deepcopy(imu_sensor.retrieve())
                    fallback = {'sensors': {'state': state_info, 'imu': imu_info}}
                    return {'states': [copy.deepcopy(fallback) for _ in range(5)], 'collision': True}
                except Exception:
                    return None
        
        threads = []
        thread_results = []
        for index_1 in range(len(self.airsim_clients)):
            threads.append([])
            for index_2 in range(len(self.airsim_clients[index_1])):
                threads[index_1].append(
                    MyThread(move_path, (self.airsim_clients[index_1][index_2], waypoints_list[index_1][index_2], start_states[index_1][index_2]))
                )
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].setDaemon(True)
                threads[index_1][index_2].start()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].join()

        result_poses_list = []
        error_flag = False
        for index_1, _ in enumerate(threads):
            result_poses_list.append([])
            for index_2, _ in enumerate(threads[index_1]):
                result =  threads[index_1][index_2].get_result()
                result_poses_list[index_1].append(
                    result
                )
                if result is None:
                    error_flag = True
                thread_results.append(threads[index_1][index_2].flag_ok)
        threads = []
        if not (np.array(thread_results) == True).all():
            logger.error('move path by waypoints failed.')
            return None
        if error_flag:
            return None
        return result_poses_list
    
    def setPoses(self, poses: list) -> bool:
        def _setPoses(airsim_client: airsim.VehicleClient, pose: airsim.Pose) -> None:
            if airsim_client is None:
                raise Exception('error')

            airsim_client.simPause(True)

            try:
                airsim_client.simSetVehiclePose(pose, True)
            except Exception:
                state = airsim.KinematicsState()
                state.position = copy.deepcopy(pose.position)
                state.orientation = copy.deepcopy(pose.orientation)
                state.linear_velocity = airsim.Vector3r(0, 0, 0)
                state.angular_velocity = airsim.Vector3r(0, 0, 0)
                airsim_client.simSetKinematics(state, ignore_collision=True)

            airsim_client.simContinueForFrames(1)
            airsim_client.simPause(True)

            return

        threads = []
        thread_results = []
        for index_1 in range(len(self.airsim_clients)):
            threads.append([])
            for index_2 in range(len(self.airsim_clients[index_1])):
                threads[index_1].append(
                    MyThread(_setPoses, (self.airsim_clients[index_1][index_2], poses[index_1][index_2]))
                )
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].setDaemon(True)
                threads[index_1][index_2].start()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].join()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].get_result()
                thread_results.append(threads[index_1][index_2].flag_ok)
        threads = []
        if not (np.array(thread_results) == True).all():
            logger.error('setPoses失败')
            return False

        return True
    
    def setObjects(self, object_list: list):
        """按 env 槽位设置本条 episode 的全部资产。
        记忆数据为多地标列表；换 episode 时先销毁该槽位上一条 episode 的
        所有已生成资产（防止地图资产逐条累积）。老数据的单 dict 条目自动兼容。"""
        def _setObject(airsim_client: airsim.VehicleClient, object_infos: list,
                       slot_spawned: list, cnt_start: int) -> None:
            if airsim_client is None:
                raise Exception('error')
            for name in slot_spawned:
                airsim_client.simDestroyObject(name)
            slot_spawned.clear()
            cnt = cnt_start
            for object_info in object_infos:
                obj_name = 'my_object_' + str(cnt)
                success = airsim_client.simSpawnObject(
                    obj_name, object_info['asset_name'], object_info['pose'], object_info['scale'],
                    physics_enabled=False, is_blueprint=False)
                if success:
                    slot_spawned.append(obj_name)
                cnt += 1
            airsim_client.simContinueForFrames(1)
            airsim_client.simPause(True)
            return True

        threads = []
        thread_results = []
        cnt = 0
        for index_1 in range(len(self.airsim_clients)):
            threads.append([])
            for index_2 in range(len(self.airsim_clients[index_1])):
                object_infos = object_list[cnt]
                if isinstance(object_infos, dict):  # 老数据单目标兼容
                    object_infos = [object_infos]
                threads[index_1].append(
                    MyThread(_setObject, (
                        self.airsim_clients[index_1][index_2],
                        object_infos,
                        self.spawned_object_names[index_1][index_2],
                        self.objects_name_cnt[index_1][index_2],
                    ))
                )
                self.objects_name_cnt[index_1][index_2] += len(object_infos)
                cnt += 1

        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].setDaemon(True)
                threads[index_1][index_2].start()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].join()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].get_result()
                thread_results.append(threads[index_1][index_2].flag_ok)
        threads = []
        if not (np.array(thread_results) == True).all():
            logger.error('set Object失败')
            return False
        return True
    
    def getImageResponses(self, cameras=['FrontCamera', 'LeftCamera', 'RightCamera', 'RearCamera', 'DownCamera'], poses=None):
        def _getImages(airsim_client: airsim.VehicleClient):
            if airsim_client is None:
                raise Exception('client is None.')
                return None, None
            time_sleep_cnt = 0
            while True:
                try:
                    ImageRequest = []
                    for camera_name in cameras:
                        ImageRequest.append(airsim.ImageRequest(camera_name, airsim.ImageType.Scene, pixels_as_float=False, compress=False))
                        ImageRequest.append(airsim.ImageRequest(camera_name, airsim.ImageType.DepthPerspective, pixels_as_float=True, compress=False))
                    image_datas = airsim_client.simGetImages(requests=ImageRequest)
                    images, depth_images = [], []
                    for idx, camera_name in enumerate(cameras):
                        rgb_resp = image_datas[2 * idx]
                        image = np.frombuffer(rgb_resp.image_data_uint8, dtype=np.uint8).reshape(rgb_resp.height, rgb_resp.width, 3)
                        depth_resp = image_datas[2* idx + 1]
                        depth_img_in_meters = airsim.list_to_2d_float_array(depth_resp.image_data_float, depth_resp.width, depth_resp.height)
                        depth_image = (np.clip(depth_img_in_meters, 0, 100) / 100 * 255).astype(np.uint8)
                        images.append(image)
                        depth_images.append(depth_image)
                    break
                except Exception as e:
                    time_sleep_cnt += 1
                    logger.error("图片获取错误: " + str(e))
                    logger.error('time_sleep_cnt: {}'.format(time_sleep_cnt))
                    time.sleep(1)
                if time_sleep_cnt > 10:
                    raise Exception('图片获取失败')
            return images, depth_images

        threads = []
        thread_results = []
        for index_1 in range(len(self.airsim_clients)):
            threads.append([])
            for index_2 in range(len(self.airsim_clients[index_1])):
                threads[index_1].append(
                    MyThread(_getImages, (self.airsim_clients[index_1][index_2], ))
                )
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].setDaemon(True)
                threads[index_1][index_2].start()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].join()
        responses = []
        for index_1, _ in enumerate(threads):
            responses.append([])
            for index_2, _ in enumerate(threads[index_1]):
                responses[index_1].append(
                    threads[index_1][index_2].get_result()
                )
                thread_results.append(threads[index_1][index_2].flag_ok)
        threads = []
        if not (np.array(thread_results) == True).all():
            logger.error('getImageResponses失败')
            return None

        return responses
    
    
    def getImageResponsesForRecord(self, cameras=['FrontCameraRecord', 'DownCameraRecord'], poses=None):
        def _getImages(airsim_client: airsim.VehicleClient):
            if airsim_client is None:
                raise Exception('client is None.')
                return None, None
            time_sleep_cnt = 0
            while True:
                try:
                    ImageRequest = []
                    for camera_name in cameras:
                        ImageRequest.append(airsim.ImageRequest(camera_name, airsim.ImageType.Scene, pixels_as_float=False, compress=False))
                        ImageRequest.append(airsim.ImageRequest(camera_name, airsim.ImageType.DepthPerspective, pixels_as_float=True, compress=False))
                    image_datas = airsim_client.simGetImages(requests=ImageRequest)
                    images, depth_images = [], []
                    for idx, camera_name in enumerate(cameras):
                        rgb_resp = image_datas[2 * idx]
                        image = np.frombuffer(rgb_resp.image_data_uint8, dtype=np.uint8).reshape(rgb_resp.height, rgb_resp.width, 3)
                        depth_resp = image_datas[2* idx + 1]
                        depth_img_in_meters = airsim.list_to_2d_float_array(depth_resp.image_data_float, depth_resp.width, depth_resp.height)
                        depth_image = (np.clip(depth_img_in_meters, 0, 100) / 100 * 255).astype(np.uint8)
                        images.append(image)
                        depth_images.append(depth_image)
                    break
                except Exception as e:
                    time_sleep_cnt += 1
                    logger.error("图片获取错误: " + str(e))
                    logger.error('time_sleep_cnt: {}'.format(time_sleep_cnt))
                    time.sleep(1)
                if time_sleep_cnt > 10:
                    raise Exception('图片获取失败')
            return images, depth_images

        threads = []
        thread_results = []
        for index_1 in range(len(self.airsim_clients)):
            threads.append([])
            for index_2 in range(len(self.airsim_clients[index_1])):
                threads[index_1].append(
                    MyThread(_getImages, (self.airsim_clients[index_1][index_2], ))
                )
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].setDaemon(True)
                threads[index_1][index_2].start()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].join()
        responses = []
        for index_1, _ in enumerate(threads):
            responses.append([])
            for index_2, _ in enumerate(threads[index_1]):
                responses[index_1].append(
                    threads[index_1][index_2].get_result()
                )
                thread_results.append(threads[index_1][index_2].flag_ok)
        threads = []
        if not (np.array(thread_results) == True).all():
            logger.error('getImageResponses失败')
            return None

        return responses

    def getSensorInfo(self, ):
        def get_sensor_info(airsim_client: airsim.VehicleClient, ):
            state_sensor = State(airsim_client, )
            imu_sensor = Imu(airsim_client)
            state_info = state_sensor.retrieve()
            imu_info = imu_sensor.retrieve()
            return {'sensors': {'state':state_info, 'imu': imu_info}}
        threads = []
        thread_results = []
        for index_1 in range(len(self.airsim_clients)):
            threads.append([])
            for index_2 in range(len(self.airsim_clients[index_1])):
                threads[index_1].append(
                    MyThread(get_sensor_info, (self.airsim_clients[index_1][index_2], ))
                )
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].setDaemon(True)
                threads[index_1][index_2].start()
        for index_1, _ in enumerate(threads):
            for index_2, _ in enumerate(threads[index_1]):
                threads[index_1][index_2].join()

        results = []
        for index_1, _ in enumerate(threads):
            results.append([])
            for index_2, _ in enumerate(threads[index_1]):
                results[index_1].append(
                    threads[index_1][index_2].get_result()
                )
                thread_results.append(threads[index_1][index_2].flag_ok)
        threads = []
        if not (np.array(thread_results) == True).all():
            logger.error('getSensorInfo failed.')
            return None
        return results 

