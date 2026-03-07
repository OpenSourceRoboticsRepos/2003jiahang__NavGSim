import numpy as np
import heapq
import random
import math
import os
from scipy.ndimage import distance_transform_edt
from collections import defaultdict

# 定义APF中的吸引力函数
def attractive_force(goal, current_position, alpha=1.0):
    direction = np.array(goal) - np.array(current_position)
    distance = np.linalg.norm(direction)
    force = alpha * direction / distance
    return force

# 定义APF中的排斥力函数
def repulsive_force(obstacle, current_position, rho_0=10.0, eta=100.0):
    direction = np.array(current_position) - np.array(obstacle)
    distance = np.linalg.norm(direction)
    if distance < rho_0:
        force = eta * (1 / distance - 1 / rho_0) * (1 / distance**2) * direction
        return force
    return np.array([0.0, 0.0])

# 计算总的力（吸引力 + 排斥力）
def total_force(current_position, goal, obstacles):
    attractive = attractive_force(goal, current_position)
    repulsive = np.array([0.0, 0.0])
    for obs in obstacles:
        repulsive += repulsive_force(obs, current_position)
    total = attractive + repulsive
    return total

# RRT算法节点定义
class Node:
    def __init__(self, position, parent=None):
        self.position = np.array(position)
        self.parent = parent

# RRT路径规划算法
def rrt_planning(start, goal, map_data, max_iterations=1000, step_size=1.0, max_distance=20.0):
    start_node = Node(start)
    goal_node = Node(goal)
    tree = [start_node]
    
    for idx in range(max_iterations):
        # 随机采样目标点
        print(idx)
        random_point = np.array(random.choice(np.argwhere(map_data == 1)))
        
        # 找到树中距离随机点最近的节点
        nearest_node = min(tree, key=lambda node: np.linalg.norm(node.position - random_point))
        
        # 计算步长方向
        direction = random_point - nearest_node.position
        distance = np.linalg.norm(direction)
        if distance > step_size:
            direction = direction / distance * step_size
        
        # 新节点的位置
        new_position = nearest_node.position + direction
        
        # 检查是否与障碍物碰撞
        if check_collision(new_position, map_data):
            continue
        
        new_node = Node(new_position, parent=nearest_node)
        tree.append(new_node)
        
        # 如果到达目标，返回路径
        if np.linalg.norm(new_position - goal_node.position) < max_distance:
            path = []
            current_node = new_node
            while current_node is not None:
                path.append(current_node.position)
                current_node = current_node.parent
            return path[::-1]
    
    return None  # 如果没有找到路径

# 检查是否与障碍物碰撞
def check_collision(position, map_data):
    x, y = int(position[0]), int(position[1])
    # 确保位置在地图范围内，且地图中的值为0或4（障碍物）
    if 0 <= x < map_data.shape[0] and 0 <= y < map_data.shape[1]:
        if map_data[x, y] == 0 or map_data[x, y] == 4:
            return True
    return False

# 结合APF与RRT的路径规划
def combined_planning(map_data, start, goal, max_iterations=2000, step_size=10.0, scale=100):
    path = rrt_planning(start, goal, map_data, max_iterations, step_size)
    
    # 如果RRT没有找到路径，则返回None
    if path is None:
        return None
    
    smoothed_path = []
    
    # 平滑路径（应用APF引导机器人远离障碍物）
    for i in range(len(path)):
        print(i)
        current_position = np.array(path[i]).astype(int)
        current_map = map_data[current_position[0]-scale:current_position[0]+scale, current_position[1]-scale:current_position[1]+scale]
        obstacles = np.argwhere((current_map == 0) | (current_map == 4))
        total_force_vector = total_force(current_position, goal, obstacles)
        smoothed_position = (current_position + total_force_vector * 0.1).astype(int)  # 适当调整平滑步长
        smoothed_path.append(smoothed_position)
    
    return smoothed_path



# A* 算法的启发式函数 (使用欧几里得距离)
def heuristic(a, b):
    return np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)

# A* 算法实现
def a_star_algorithm(map_data, obstacle_map, start, goal, theta):
    per_step = 9
    per_theta = math.pi/6
    neighbors_all = [0, per_theta, -per_theta, per_theta*2, -per_theta*2, per_theta*3, -per_theta*3, per_theta*4, -per_theta*4, per_theta*5, -per_theta*5]  # 与正常坐标系y轴反方向夹角,x轴正半轴区域角为+,左转为+,右转为-
    voronoi_field = distance_transform_edt(~obstacle_map)
    close_set = set()
    came_from = {}
    gscore = {start: 0}
    fscore = {start: Hybrid_heuristic(start, goal, voronoi_field)}
    oheap = []
    start_theta = theta
    
    heapq.heappush(oheap, (fscore[start], start, start_theta, 0))

    forward_cnt = 0
    
    while oheap:
        current_info = heapq.heappop(oheap)
        current = current_info[1]
        current_theta = current_info[2]
        forward_cnt = current_info[3]

        current_cam = (current, current_theta)

        neighbors = neighbors_all
        
        if math.sqrt((current[0]-goal[0])**2 + (current[1]-goal[1])**2) < per_step*3.5:
            path = []
            while current_cam in came_from:
                path.append((current_cam))
                current_cam = came_from[current_cam]
            path.append((start, start_theta))
            path.reverse()

            # file_path = os.path.join(os.path.dirname(file_path), "path.txt")

            # if file_path:
            #     with open(file_path, "w") as f:
            #         for point in path:
            #             f.write(f"{point}\n")
            #     print(f"路径已保存到文件: {file_path}")
            return path
        
        if current_cam in came_from:
            last_cam = came_from[current_cam]
            if current_cam[1] != last_cam[1]:
                forward_cnt = 3
        
        if forward_cnt > 0:
            neighbors = [0]
            

        
        close_set.add(current)
        for i in neighbors:
            alpha = current_theta + i
            alpha = alpha % (2 * math.pi)
            if alpha > math.pi:
                alpha -= 2 * math.pi
            # if i==0 :
            dx = per_step * math.cos(alpha)
            dy = per_step * math.sin(alpha)
            # else:
            #     dx = per_step * math.cos(alpha) * 5
            #     dy = per_step * math.sin(alpha) * 5
            neighbor = (int(current[0] + dx), int(current[1] + dy))
            tentative_g_score = gscore[current] + Hybrid_heuristic(current, neighbor, voronoi_field)
            
            if 0 <= neighbor[0] < map_data.shape[0] and 0 <= neighbor[1] < map_data.shape[1]:
                if map_data[neighbor[0]][neighbor[1]] == 0 or map_data[neighbor[0]][neighbor[1]] == 4:  # 避免障碍物
                    continue
            else:
                continue  # 忽略超出边界的点
            
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, float('inf')):
                continue
            
            if tentative_g_score < gscore.get(neighbor, float('inf')) or neighbor not in [i[1] for i in oheap]:
                came_from[(neighbor, alpha)] = (current, current_theta)
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + Hybrid_heuristic(neighbor, goal, voronoi_field)
                heapq.heappush(oheap, (fscore[neighbor], neighbor, alpha, forward_cnt-1))
    
    return False


def a_star_algorithm_smooth_old(map_data, obstacle_map, start, goal, start_theta, rotate):
    per_step = 10
    per_theta = math.pi / 12
    neighbors_all = [0, per_theta, -per_theta, per_theta * 2, -per_theta * 2]
    neighbors_start = [0]
    for i in range(1,12):
        neighbors_start.append(per_theta*i)
        neighbors_start.append(-per_theta*i)
    voronoi_field = distance_transform_edt(~obstacle_map)
    close_set = set()
    came_from = {}
    gscore = {start: 0}
    fscore = {start: Hybrid_heuristic(start, goal, voronoi_field)}
    oheap = []
    open_counter = defaultdict(int)  # 追踪堆中的节点坐标

    heapq.heappush(oheap, (fscore[start], start, start_theta, 0))
    open_counter[start] += 1

    forward_cnt = 0
    idx = 0

    while oheap:
        current_info = heapq.heappop(oheap)
        current = current_info[1]
        current_theta = current_info[2]
        forward_cnt = current_info[3]

        # 更新open_counter
        open_counter[current] -= 1
        if open_counter[current] == 0:
            del open_counter[current]

        current_cam = (current, current_theta)

        if idx == 0 and rotate:
            neighbors = neighbors_start
        else:
            neighbors = neighbors_all
        idx += 1

        # 使用平方距离比较代替开平方
        dx_goal = current[0] - goal[0]
        dy_goal = current[1] - goal[1]
        if dx_goal * dx_goal + dy_goal * dy_goal < 225:
            path = []
            while current_cam in came_from:
                path.append(current_cam)
                current_cam = came_from[current_cam]
            path.append((start, start_theta))
            path.reverse()

            # 调整最后一段路径的角度
            last_point = path[-1][0]
            dx_last = goal[0] - last_point[0]
            dy_last = goal[1] - last_point[1]
            last_theta = math.atan2(dy_last, dx_last)
            path[-1] = (path[-1][0], last_theta)

            return path

        close_set.add(current)
        for i in neighbors:
            alpha = current_theta + i
            alpha = (alpha + math.pi) % (2 * math.pi) - math.pi  # 归一化到[-π, π)
            dx = per_step * math.cos(alpha)
            dy = per_step * math.sin(alpha)
            neighbor = (int(current[0] + dx), int(current[1] + dy))

            if not (0 <= neighbor[0] < map_data.shape[0] and 0 <= neighbor[1] < map_data.shape[1]):
                continue
            if map_data[neighbor[0]][neighbor[1]] in (0, 4):
                continue

            tentative_g_score = gscore[current] + Hybrid_heuristic(current, neighbor, voronoi_field)
            
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, float('inf')):
                continue

            # 使用open_counter快速判断
            if tentative_g_score < gscore.get(neighbor, float('inf')) or neighbor not in open_counter:
                came_from[(neighbor, alpha)] = (current, current_theta)
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + Hybrid_heuristic(neighbor, goal, voronoi_field)
                heapq.heappush(oheap, (fscore[neighbor], neighbor, alpha, forward_cnt - 1))
                open_counter[neighbor] += 1  # 更新open_counter

    return False

def a_star_algorithm_smooth(map_data, obstacle_map, start, goal, start_theta, rotate):
    per_step = 5
    per_theta = math.pi / 12
    neighbors_all = [0, per_theta, -per_theta, per_theta * 2, -per_theta * 2]
    neighbors_start = [0]
    for i in range(1,12):
        neighbors_start.append(per_theta*i)
        neighbors_start.append(-per_theta*i)
    voronoi_field = distance_transform_edt(~obstacle_map)
    close_set = set()
    came_from = {}
    gscore = {start: 0}
    fscore = {start: Hybrid_heuristic(start, goal, voronoi_field)}
    oheap = []
    open_counter = defaultdict(int)  # 追踪堆中的节点坐标

    heapq.heappush(oheap, (fscore[start], start, start_theta, 0))
    open_counter[start] += 1

    forward_cnt = 0
    idx = 0

    while oheap:
        current_info = heapq.heappop(oheap)
        current = current_info[1]
        current_theta = current_info[2]
        forward_cnt = current_info[3]

        # 更新open_counter
        open_counter[current] -= 1
        if open_counter[current] == 0:
            del open_counter[current]

        current_cam = (current, current_theta)

        if idx == 0 and rotate:
            neighbors = neighbors_start
        else:
            neighbors = neighbors_all
        idx += 1

        # 使用平方距离比较代替开平方
        dx_goal = current[0] - goal[0]
        dy_goal = current[1] - goal[1]
        if dx_goal * dx_goal + dy_goal * dy_goal < 225:
            path = []
            while current_cam in came_from:
                path.append(current_cam)
                current_cam = came_from[current_cam]
            path.append((start, start_theta))
            path.reverse()

            # 调整最后一段路径的角度
            last_point = path[-1][0]
            dx_last = goal[0] - last_point[0]
            dy_last = goal[1] - last_point[1]
            last_theta = math.atan2(dy_last, dx_last)
            path[-1] = (path[-1][0], last_theta)

            # os.makedirs(os.path.dirname(file_path), exist_ok=True)

            # file_path = os.path.join(os.path.dirname(file_path), "path.txt")

            # if file_path:
            #     with open(file_path, "w") as f:
            #         for point in path:
            #             f.write(f"{point}\n")
            #     print(f"路径已保存到文件: {file_path}")

            return path

        close_set.add(current)
        for i in neighbors:
            alpha = current_theta + i
            alpha = (alpha + math.pi) % (2 * math.pi) - math.pi  # 归一化到[-π, π)
            dx = per_step * math.cos(alpha)
            dy = per_step * math.sin(alpha)
            neighbor = (int(current[0] + dx), int(current[1] + dy))

            if not (0 <= neighbor[0] < map_data.shape[0] and 0 <= neighbor[1] < map_data.shape[1]):
                continue
            if map_data[neighbor[0]][neighbor[1]] in (0, 4):
                continue

            tentative_g_score = gscore[current] + Hybrid_heuristic(current, neighbor, voronoi_field)
            
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, float('inf')):
                continue

            # 使用open_counter快速判断
            if tentative_g_score < gscore.get(neighbor, float('inf')) or neighbor not in open_counter:
                came_from[(neighbor, alpha)] = (current, current_theta)
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + Hybrid_heuristic(neighbor, goal, voronoi_field)
                heapq.heappush(oheap, (fscore[neighbor], neighbor, alpha, forward_cnt - 1))
                open_counter[neighbor] += 1  # 更新open_counter

    return False

# 启发式函数
def Hybrid_heuristic(current, goal, voronoi_field):
    euclidean = math.hypot(goal[0] - current[0], goal[1] - current[1])
    voronoi_cost = voronoi_field[current[0], current[1]]
    return euclidean + 2.0/ (voronoi_cost + 1e-10)
    # return euclidean

import math
import heapq
import numpy as np
from scipy.ndimage import distance_transform_edt
from collections import defaultdict

def hybrid_a_star_smooth(map_data, obstacle_map, start, goal, start_theta, rotate, final_angle):
    # 运动模型参数
    STEP_SIZE = 10          # 前进步长
    STEERING_ANGLES = [-math.pi/6, 0, math.pi/6]  # 转向角度集合
    NUM_HEADINGS = 16       # 方向离散化数量
    GOAL_TOLERANCE = 15     # 目标容忍距离平方
    VORONOI_WEIGHT = 0.1    # 路径平滑权重

    # 方向离散化
    def discretize_theta(theta):
        return round(theta / (2*math.pi) * NUM_HEADINGS) % NUM_HEADINGS

    def hybrid_heuristic(pos, theta, goal_pos, final_angle):
        dx = goal_pos[0] - pos[0]
        dy = goal_pos[1] - pos[1]
        distance = math.hypot(dx, dy)
        angle_diff = min(abs(theta - final_angle), 2*math.pi - abs(theta - final_angle))
        return distance + angle_diff * 0.5 * STEP_SIZE

    # 修正2：调整运动基元生成参数
    def get_motion_primitives(current_theta, is_start):
        primitives = []
        if is_start and rotate:
            for dtheta in np.linspace(-math.pi, math.pi, NUM_HEADINGS):
                primitives.append((0, 0, dtheta))
        else:
            for steer in STEERING_ANGLES:
                dtheta = STEP_SIZE * math.tan(steer) / 2.0
                dx = STEP_SIZE * math.cos(current_theta + dtheta)
                dy = STEP_SIZE * math.sin(current_theta + dtheta)
                primitives.append((dx, dy, dtheta))
        return primitives
    # 碰撞检测
    def collision_check(start_pos, end_pos):
        x0, y0 = start_pos
        x1, y1 = end_pos
        points = np.linspace((x0, y0), (x1, y1), num=10)
        for (x, y) in points:
            ix, iy = int(x), int(y)
            if not (0 <= ix < map_data.shape[0] and 0 <= iy < map_data.shape[1]):
                return True
            if obstacle_map[ix, iy] == 0:
                return True
        return False

    # 初始化数据结构
    voronoi = distance_transform_edt(~obstacle_map)
    open_set = []
    came_from = {}
    g_score = defaultdict(lambda: float('inf'))
    
    start_state = (start[0], start[1], start_theta)
    g_score[start_state] = 0
    # 修正4：正确传递参数到启发式函数
    f_score = hybrid_heuristic((start[0], start[1]), start_theta, goal, final_angle)
    heapq.heappush(open_set, (f_score, start_state))
    
    best_goal = None
    visited = set()

    while open_set:
        current_f, current = heapq.heappop(open_set)
        current_pos = (current[0], current[1])
        current_theta = current[2]

        # 目标检查
        dx = current_pos[0] - goal[0]
        dy = current_pos[1] - goal[1]
        if dx*dx + dy*dy < GOAL_TOLERANCE:
            if abs(current_theta - final_angle) < math.pi/12:
                best_goal = current
                break
            elif not best_goal:
                best_goal = current

        if current in visited:
            continue
        visited.add(current)

        # 生成运动基元
        is_start = (current == start_state)
        motions = get_motion_primitives(current_theta, is_start)

        for dx, dy, dtheta in motions:
            new_theta = (current_theta + dtheta) % (2*math.pi)
            new_x = current[0] + dx
            new_y = current[1] + dy
            new_pos = (new_x, new_y)

            if collision_check(current_pos, new_pos):
                continue

            # 计算代价
            voronoi_cost = VORONOI_WEIGHT * (1 - voronoi[int(new_x), int(new_y)])
            tentative_g = g_score[current] + math.hypot(dx, dy) + voronoi_cost

            if tentative_g < g_score[(new_x, new_y, new_theta)]:
                came_from[(new_x, new_y, new_theta)] = current
                g_score[(new_x, new_y, new_theta)] = tentative_g
                f = tentative_g + hybrid_heuristic(new_x, new_y, new_theta, final_angle)
                heapq.heappush(open_set, (f, (new_x, new_y, new_theta)))

    path = []
    current = best_goal
    while current in came_from:
        path.append(((current[0], current[1]), current[2]))
        current = came_from[current]
    path.append(((start[0], start[1]), start_theta))
    path.reverse()

    # 最终方向调整
    if path:
        last_pos, last_theta = path[-1]
        if abs(last_theta - final_angle) > math.pi/12:
            path.append((last_pos, final_angle))

    return path if best_goal else False

# def Hybrid_heuristic(current, goal, voronoi_field):
#     dx = goal[0] - current[0]
#     dy = goal[1] - current[1]
#     euclidean = math.hypot(dx, dy)
#     voronoi_cost = voronoi_field[current[0], current[1]]
#     return euclidean + 2.0 / (voronoi_cost + 1e-5)


def smooth(path, weight_data = 0.5, weight_smooth = 0.2, tolerance = 0.2):
    # Make a deep copy of path into newpath
    newpath = [[0 for col in range(len(path[0]))] for row in range(len(path))]
    for i in range(len(path)):
        for j in range(len(path[0])):
            newpath[i][j] = path[i][j]
            
    change = tolerance
    while change >= tolerance:
        change = 0
        for i in range(1,len(path) - 1):
            for j in range(len(path[0])):
                d1 = weight_data * (path[i][j] - newpath[i][j])
                d2 = weight_smooth * (newpath[i-1][j] + newpath[i+1][j] - 2 * newpath[i][j])
                change += abs(d1 + d2)
                newpath[i][j] += d1 + d2
    return newpath 
