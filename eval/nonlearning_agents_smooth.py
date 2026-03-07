import json
from collections import defaultdict
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm, trange

import os

import torch.nn as nn
import torch
import cv2
import datetime
from PIL import Image

import imageio

from scipy.spatial.transform import Rotation as R


import random

from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

# for liu change 4dgaussians simulator
import struct
import math
from scipy.ndimage import label, binary_opening, generate_binary_structure, binary_dilation
from scipy.interpolate import CubicSpline
import subprocess
from eval.trace_utils import a_star_algorithm_smooth
import sys
from utils.render_utils import create_video
from gaussians_render import Render
from transformers import AutoProcessor
import matplotlib.pyplot as plt
import io
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures

import time


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RUNTIME_CONFIG = {
    "output_dir": str(REPO_ROOT / "outputs" / "eval_smooth"),
    "map_path": str(REPO_ROOT / "config" / "slice_map.png"),
    "slice_path": str(REPO_ROOT / "config" / "slice_map_meta.json"),
    "location_path": str(REPO_ROOT / "config" / "location.json"),
    "unseen_location_path": str(REPO_ROOT / "config" / "unseen_location.json"),
    "model_path": None,
    "model_base": None,
    "conv_mode": "vicuna_v1",
    "render_source_path": None,
    "debug_test_image_dir": str(REPO_ROOT / "test_image"),
    "num_episodes": 20,
    "stop_step": 650,
}

RUNTIME_ENV_VAR_MAP = {
    "output_dir": "NAVGSIM_OUTPUT_DIR",
    "map_path": "NAVGSIM_MAP_PATH",
    "slice_path": "NAVGSIM_SLICE_PATH",
    "location_path": "NAVGSIM_LOCATION_PATH",
    "unseen_location_path": "NAVGSIM_UNSEEN_LOCATION_PATH",
    "model_path": "NAVGSIM_MODEL_PATH",
    "model_base": "NAVGSIM_MODEL_BASE",
    "conv_mode": "NAVGSIM_CONV_MODE",
    "render_source_path": "NAVGSIM_RENDER_SOURCE_PATH",
    "debug_test_image_dir": "NAVGSIM_TEST_IMAGE_DIR",
    "num_episodes": "NAVGSIM_NUM_EPISODES",
    "stop_step": "NAVGSIM_STOP_STEP",
}


def resolve_runtime_config(overrides=None, require_model=True, require_unseen=True):
    config = DEFAULT_RUNTIME_CONFIG.copy()

    for key, env_name in RUNTIME_ENV_VAR_MAP.items():
        env_value = os.environ.get(env_name)
        if env_value in (None, ""):
            continue
        if key in {"num_episodes", "stop_step"}:
            config[key] = int(env_value)
        else:
            config[key] = env_value

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                config[key] = value

    required_values = [("render_source_path", "NAVGSIM_RENDER_SOURCE_PATH")]
    if require_model:
        required_values.append(("model_path", "NAVGSIM_MODEL_PATH"))
    for key, env_name in required_values:
        if not config.get(key):
            raise ValueError(f"Missing `{key}`. Set `{env_name}` or pass `--{key.replace('_', '-')}`.")

    required_paths = ["map_path", "slice_path", "location_path", "render_source_path"]
    if require_unseen:
        required_paths.append("unseen_location_path")
    if require_model:
        required_paths.append("model_path")
    for key in required_paths:
        if not Path(config[key]).exists():
            raise FileNotFoundError(f"`{key}` does not exist: {config[key]}")

    return config

def format_float_str(s: str) -> str:
    try:
        float_num = float(s)
        return "{:.3f}".format(float_num)
    except ValueError:
        return "Invalid float string"

def read_map(map_path, slice_path):

    img = Image.open(map_path).convert('L')
    map_data = np.array(img, dtype=np.int32)
    map_height, map_width = map_data.shape
    print(f"Map dimensions: {map_width} x {map_height}")

    with open(slice_path, 'r') as f:
        slice_data = json.load(f)
    pixel_x = slice_data["image"]["pixel_size"]
    pixel_y = slice_data["image"]["pixel_size"]
    min_x = slice_data["bounds_world"]["min_x"]
    max_x = slice_data["bounds_world"]["max_x"]
    min_y = slice_data["bounds_world"]["min_y"]
    max_y = slice_data["bounds_world"]["max_y"]
    return map_data, min_x, min_y, max_x, max_y, pixel_x, pixel_y


def create_map(map_data, min_x, max_y, pixel_x, pixel_y, dagger):
    map_data = np.where(map_data == 0, 1, 0)
    structured_element = generate_binary_structure(2, 2)
    opened_map = binary_opening(map_data, structure=structured_element)

    labeled_array, num_features = label(opened_map, structure=structured_element)

    map_x = int(max_y/pixel_y)
    map_y = int(-min_x/pixel_x)
    navable_area = labeled_array == labeled_array[map_x, map_y]

    occupancy = labeled_array == 0


    result_map = np.full(map_data.shape, 3)

    if dagger:
        dilation_structure = np.ones((20, 20))  # 膨胀核
    else:
        dilation_structure = np.ones((5, 5))
    start_dilation_structure = np.ones((15, 15))
    dilated_obstacles = binary_dilation(occupancy, structure=dilation_structure)
    start_dilated_obstacles = binary_dilation(occupancy, structure=start_dilation_structure)

    result_map[navable_area] = 1
    obstacle_map = (result_map != 1)
    start_map = result_map.copy()
    result_map[dilated_obstacles] = 4
    result_map[occupancy] = 0

    start_map[start_dilated_obstacles] = 4
    start_map[occupancy] = 0

    return result_map, obstacle_map, start_map

def distance(a,b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] -b[1])**2)

def get_transforms_from_discrete_path(min_x, max_y, pixel_x, pixel_y, location_z, goal, path):

    frames = []
    actions = []
    per_theta = math.pi/6
    cnt = 0

    if path == False:
        print("Planning trajectory false")
        actions.append("error")
        actions.append("error")
        actions.append("error")
        actions.append("error")
        return None, actions

    last_theta = math.acos((goal[0]-path[-1][0][0])/math.sqrt((goal[0]-path[-1][0][0])**2 + (goal[1]-path[-1][0][1])**2))
    if goal[1]-path[-1][0][1] < 0 :
        last_theta = -last_theta

    path.append((goal, last_theta))

    for idx in range(len(path)-1):
        current_info = path[idx]
        next_info = path[idx+1]
        current_theta = current_info[1]
        next_theta = next_info[1]
        current_point = current_info[0]
        next_point = next_info[0]
        location_x = min_x + (pixel_x * current_point[1])
        location_y = max_y - (pixel_y * current_point[0])
        next_location_x = min_x + (pixel_x * next_point[1])
        next_location_y = max_y - (pixel_y * next_point[0])

        if abs(current_theta - next_theta) < 1e-5:
            actions.append("forward")
            frame = {}
            frame["file_path"] = f"{cnt}.png"
            angle_rad = current_theta + math.pi/2
            angle_rad = angle_rad % (2 * math.pi)
            if angle_rad > math.pi:
                angle_rad -= 2 * math.pi
            transform = []
            transform.append([-math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x])
            transform.append([math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y])
            transform.append([0.0, 1.0, 0.0, location_z])
            transform.append([0.0, 0.0, 0.0, 1.0])
            frame["transform_matrix"] = transform
            frames.append(frame)
            cnt += 1
        else:
            diff_theta = (next_theta - current_theta) % (2 * math.pi)
            if diff_theta > math.pi:
                diff_theta -= 2 * math.pi
            for i in range(round(abs(diff_theta/per_theta))):
                if diff_theta<0:
                    actions.append("turn right")
                    frame = {}
                    frame["file_path"] = f"{cnt}.png"

                    temp_theta = current_theta - i * per_theta
                    temp_theta = temp_theta % (2 * math.pi)
                    if temp_theta > math.pi:
                        temp_theta -= 2 * math.pi
                    
                    angle_rad = temp_theta + math.pi/2
                    angle_rad = angle_rad % (2 * math.pi)
                    if angle_rad > math.pi:
                        angle_rad -= 2 * math.pi
                    
                    transform = []
                    transform.append([-math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x])
                    transform.append([math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y])
                    transform.append([0.0, 1.0, 0.0, location_z])
                    transform.append([0.0, 0.0, 0.0, 1.0])
                    frame["transform_matrix"] = transform
                    frames.append(frame)
                    cnt += 1
                else:
                    actions.append("turn left")
                    frame = {}
                    frame["file_path"] = f"{cnt}.png"

                    temp_theta = current_theta + i * per_theta
                    temp_theta = temp_theta % (2 * math.pi)
                    if temp_theta > math.pi:
                        temp_theta -= 2 * math.pi
                    
                    angle_rad = temp_theta + math.pi/2
                    angle_rad = angle_rad % (2 * math.pi)
                    if angle_rad > math.pi:
                        angle_rad -= 2 * math.pi
                    
                    transform = []
                    transform.append([-math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x])
                    transform.append([math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y])
                    transform.append([0.0, 1.0, 0.0, location_z])
                    transform.append([0.0, 0.0, 0.0, 1.0])
                    frame["transform_matrix"] = transform
                    frames.append(frame)
                    cnt += 1
            
            if idx == len(path)-2:
                actions.append("stop")
            else:
                actions.append("forward")
            frame = {}
            frame["file_path"] = f"{cnt}.png"
            angle_rad = next_theta + math.pi/2
            angle_rad = angle_rad % (2 * math.pi)
            if angle_rad > math.pi:
                angle_rad -= 2 * math.pi
            transform = []
            transform.append([-math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x])
            transform.append([math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y])
            transform.append([0.0, 1.0, 0.0, location_z])
            transform.append([0.0, 0.0, 0.0, 1.0])
            frame["transform_matrix"] = transform
            frames.append(frame)
            cnt += 1

    return frames, actions

def calc_robot_speed(dist):
    if dist < 0.1:
        return 0
    elif dist < 2.0:
        move_dist = np.arctan((dist) / 1.2) * 1.5 * 0.2 / np.pi * 2
        return np.clip(move_dist, 0, 1.5 * 0.2)
    else:
        return 1.5 * 0.2

def path_change_coordinate(all_path, start):
    path = all_path[start:]
    new_path = []
    start_angle = path[0][2]
    start_x = path[0][0]
    start_y = path[0][1]
    transforms_angle = start_angle + math.pi
    transforms_angle = transforms_angle%(2*math.pi)
    transforms_angle = transforms_angle if transforms_angle < math.pi else transforms_angle - (math.pi*2)
    transforms_angle = -transforms_angle
    def change_coordinate(location):
        location_x = location[0] - start_x
        location_y = location[1] - start_y
        x = location_x*math.cos(transforms_angle) - location_y*math.sin(transforms_angle)
        y = location_x*math.sin(transforms_angle) + location_y*math.cos(transforms_angle)
        angle = -(location[2] - start_angle)
        angle = angle%(2*math.pi)
        angle = angle if angle < math.pi else angle - (math.pi*2)
        return x,y,angle

    for location in path:
        change_x, change_y, change_angle = change_coordinate(location)
        new_path.append([change_x, change_y, change_angle])
    
    # print("new_apth", len(new_path))

    return np.array(new_path)


def move_to_goal_spline_old(save_path, rotate, future_action_num=6):
    # Adjustable parameters
    max_next_action_length = {}
    max_next_action_length['yaw'] = np.pi / 6

    save_path = np.array(save_path)

    t = np.linspace(0, 1, len(save_path))
    cs_x = CubicSpline(t, save_path[:, 0])
    cs_y = CubicSpline(t, save_path[:, 1])
    # cs_theta = CubicSpline(t, save_path[:, 2])

    t_spline = np.linspace(0, 1, len(save_path)*20 + 1)  # 参数空间的新点
    x_spline = cs_x(t_spline)
    y_spline = cs_y(t_spline)
    if rotate:
        theta_spline = []
        for i in range(len(x_spline)-1):
            dx = x_spline[i+1] - x_spline[i]
            dy = y_spline[i+1] - y_spline[i]
            theta  = math.atan2(dy, dx) + math.pi/2
            theta = theta if theta < math.pi else theta - (math.pi * 2)
            theta_spline.append(theta)
    else:
        theta_spline = []
        theta_spline.append(save_path[0][2])
        for i in range(1, len(x_spline)-1):
            dx = x_spline[i+1] - x_spline[i]
            dy = y_spline[i+1] - y_spline[i]
            theta  = math.atan2(dy, dx) + math.pi/2
            theta = theta if theta < math.pi else theta - (math.pi * 2)
            theta_spline.append(theta)
    result = [[a, b, c] for a, b, c in zip(x_spline[:-1], y_spline[:-1], theta_spline)]
    if rotate:
        deta_angle = (theta_spline[0] - save_path[0][2]) % (math.pi*2)
        deta_angle = deta_angle if deta_angle < math.pi else deta_angle - (math.pi*2)
        print("deta_angle", 180*deta_angle/math.pi)
        per_angle = math.pi/12
        num_deta = int(abs(deta_angle)/per_angle)+1
        print("average_angle", 180*(deta_angle/num_deta)/math.pi)
        print("num_data", num_deta)
        start_result = []
        for i in range(num_deta):
            if deta_angle < 0:
                change_angle = (save_path[0][2] - (deta_angle/num_deta)*i)%(math.pi*2)
                change_angle = change_angle if change_angle < math.pi else change_angle - (math.pi * 2)
                start_result.append([save_path[0][0], save_path[0][1], change_angle])
            elif deta_angle > 0:
                change_angle = (save_path[0][2] + (deta_angle/num_deta)*i)%(math.pi*2)
                change_angle = change_angle if change_angle < math.pi else change_angle - (math.pi * 2)
                start_result.append([save_path[0][0], save_path[0][1], change_angle])
        print(start_result)
        print(result[0])
        result = start_result + result

    
    curr_points_in_robot_frame_inter = path_change_coordinate(result, 0)
    temp_path = result
    temp_paths = []

    x_spline = curr_points_in_robot_frame_inter[:, 0]
    y_spline = curr_points_in_robot_frame_inter[:, 1]
    theta_spline = curr_points_in_robot_frame_inter[:, 2]
    
    # Obtain waypoints
    robot_pos = [] # [x, y, theta]
    idx_target = 0
    last_angle = theta_spline[0]
    for i in range(future_action_num):
        # Calculate the distance to human using cubic spline
        dist_to_goal = 0
        for j in range(idx_target + 1, len(x_spline)):
            dist_to_goal += np.linalg.norm([x_spline[j] - x_spline[j-1], y_spline[j] - y_spline[j-1]])
        

        move_dist = calc_robot_speed(dist_to_goal)
        angle_dist = max_next_action_length['yaw']

        dist = 0
        while idx_target < len(x_spline) - 1:
            dist += np.linalg.norm([x_spline[idx_target] - x_spline[idx_target + 1], y_spline[idx_target] - y_spline[idx_target + 1]])
            if dist < move_dist and abs(theta_spline[idx_target] - last_angle) < angle_dist:
                idx_target += 1
            else:
                break
        
        robot_pos.append([y_spline[idx_target], x_spline[idx_target], theta_spline[idx_target]])
        last_angle = theta_spline[idx_target]
    
    # print(robot_pos)
    return robot_pos

def move_to_goal_spline_theta(save_path, finnal_theta, rotate, future_action_num=6):
    Over = False

    step_count = 0

    # Adjustable parameters
    max_next_action_length = {}
    max_next_action_length['yaw'] = np.pi / 6

    save_path = np.array(save_path)

    t = np.linspace(0, 1, len(save_path))
    cs_x = CubicSpline(t, save_path[:, 0])
    cs_y = CubicSpline(t, save_path[:, 1])

    t_spline = np.linspace(0, 1, len(save_path)*25+1)  # 参数空间的新点
    x_spline = cs_x(t_spline)
    y_spline = cs_y(t_spline)
    if rotate:
        theta_spline = []
        for i in range(len(x_spline)-1):
            dx = x_spline[i+1] - x_spline[i]
            dy = y_spline[i+1] - y_spline[i]
            theta  = math.atan2(dy, dx) + math.pi/2
            theta = theta if theta < math.pi else theta - (math.pi * 2)
            theta_spline.append(theta)
    else:
        theta_spline = []
        theta_spline.append(save_path[0][2])
        for i in range(1, len(x_spline)-1):
            dx = x_spline[i+1] - x_spline[i]
            dy = y_spline[i+1] - y_spline[i]
            theta  = math.atan2(dy, dx) + math.pi/2
            theta = theta if theta < math.pi else theta - (math.pi * 2)
            theta_spline.append(theta)
    result = [[a, b, c] for a, b, c in zip(x_spline[:-1], y_spline[:-1], theta_spline)]
    if rotate:
        deta_angle = (theta_spline[0] - save_path[0][2]) % (math.pi*2)
        deta_angle = deta_angle if deta_angle < math.pi else deta_angle - (math.pi*2)
        per_angle = math.pi/12
        num_deta = int(abs(deta_angle)/per_angle)+1
        start_result = []
        for i in range(num_deta):
            change_angle = (save_path[0][2] + (deta_angle/num_deta)*i)%(math.pi*2)
            change_angle = change_angle if change_angle < math.pi else change_angle - (math.pi * 2)
            start_result.append([save_path[0][0], save_path[0][1], change_angle])
        result = start_result + result

    trace_infos = []
    transforms_info = []
    over_count = -1
    
    while not Over or over_count != 0:
        curr_points_in_robot_frame_inter = path_change_coordinate(result, step_count)
        transforms_info.append(result[step_count])
        temp_path = result[step_count:]
        temp_paths = []
        trace_info = {}
        trace_info["start"]  = result[step_count]  

        x_spline = curr_points_in_robot_frame_inter[:, 0]
        y_spline = curr_points_in_robot_frame_inter[:, 1]
        theta_spline = curr_points_in_robot_frame_inter[:, 2]
        
        # Obtain waypoints
        robot_pos = [] # [x, y, theta]
        idx_target = 0
        last_angle = theta_spline[0]
        for i in range(future_action_num):
            # Calculate the distance to human using cubic spline
            dist_to_goal = 0
            for j in range(idx_target + 1, len(x_spline)):
                dist_to_goal += np.linalg.norm([x_spline[j] - x_spline[j-1], y_spline[j] - y_spline[j-1]])
            if dist_to_goal < 0.1:
                if Over == False:
                    over_count = i+1
                Over = True

            move_dist = calc_robot_speed(dist_to_goal)
            angle_dist = max_next_action_length['yaw']

            # print("speed", move_dist)
            
            # find the target point match move_dist
            dist = 0
            while idx_target < len(x_spline) - 1:
                dist += np.linalg.norm([x_spline[idx_target] - x_spline[idx_target + 1], y_spline[idx_target] - y_spline[idx_target + 1]])
                if dist < move_dist and abs(theta_spline[idx_target] - last_angle) < angle_dist:
                    idx_target += 1
                else:
                    break
            # print("idx_traget", idx_target)
            
            robot_pos.append([y_spline[idx_target], x_spline[idx_target], theta_spline[idx_target]])
            temp_paths.append(temp_path[idx_target])
            last_angle = theta_spline[idx_target]
            if i == 0:
                step_count += idx_target
        
        trace_info["trace"]  = robot_pos
        trace_info["gt"] = temp_paths
        trace_infos.append(trace_info)

        if Over:
            over_count -= 1

    stop_theta = transforms_info[-1][2]
    deta_angle = (finnal_theta - stop_theta) % (math.pi*2)
    deta_angle = deta_angle if deta_angle < math.pi else deta_angle - (math.pi*2)
    per_angle = math.pi/6
    num_deta = int(abs(deta_angle)/per_angle)+1
    finnal_x , finnal_y = transforms_info[-1][0], transforms_info[-1][1]
    for i in range(1,num_deta+1):
        change_angle = (stop_theta + (deta_angle/num_deta)*i)%(math.pi*2)
        change_angle = change_angle if change_angle < math.pi else change_angle - (math.pi * 2)
        transforms_info.append([finnal_x, finnal_y, change_angle])
    
    trace_infos = []
    transforms_info_temp = transforms_info.copy()
    for i in range(6):
        transforms_info_temp.append(transforms_info[-1])
    for i in range(len(transforms_info)):
        trace_info = {}
        trace_info["start"] = transforms_info_temp[i]
        curr_points_in_robot_frame_inter = path_change_coordinate(transforms_info_temp, i)
        temp_path = transforms_info_temp[i:]
        x_spline = curr_points_in_robot_frame_inter[:, 0]
        y_spline = curr_points_in_robot_frame_inter[:, 1]
        theta_spline = curr_points_in_robot_frame_inter[:, 2]
        robot_pos = []
        temp_paths = []
        for k in range(1,7):
            robot_pos.append([y_spline[k], x_spline[k], theta_spline[k]])
            temp_paths.append(temp_path[k])
        trace_info["trace"]  = robot_pos
        trace_info["gt"] = temp_paths
        trace_infos.append(trace_info)

    return trace_infos, transforms_info



def evaluate_agent_smooth(split_id, dagger=False, runtime_config=None) -> None:
    runtime_config = resolve_runtime_config(runtime_config)
    save_root = runtime_config["output_dir"]
    if dagger:
        save_path = os.path.join(save_root, "dagger")
        os.makedirs(save_path, exist_ok=True)
    else:
        save_path = os.path.join(save_root, f"{split_id}")
    map_path = runtime_config["map_path"]
    slice_path = runtime_config["slice_path"]
    map_data, min_x, min_y, max_x, max_y, pixel_x, pixel_y = read_map(map_path, slice_path)
    result_map, obstacle_map, start_map = create_map(map_data, min_x, max_y, pixel_x, pixel_y, dagger)

    with open(runtime_config["location_path"], 'r') as file:
        goal_locations = json.load(file)

    with open(runtime_config["unseen_location_path"], 'r') as file:
        unseen_goal_locations = json.load(file)
    
    if dagger:
        target_goals = unseen_goal_locations if len(unseen_goal_locations) > 0 else goal_locations
    else:
        target_goals = goal_locations

    goal_idx = split_id % len(target_goals)
    name = target_goals[goal_idx]["name"]
    task = f"Find the {name}"




    agent = LMVidAgnet_special_token_seperator_multi_step(save_path, runtime_config)

    stats = defaultdict(float)
    num_episodes = runtime_config["num_episodes"]
    
    stop_step = runtime_config["stop_step"]
    

    count = 0
    info = {}

    rand_gen = random.Random(time.time())  

    agent.render_setup()
    info_all = {}
    info_all["success"] = 0
    info_all["stop_fail"] = 0
    info_all["Too_long"] = 0
    info_all["near"] = 0
    info_all["collision"] = 0
    info_all["Too_long_but_success"] = 0
    info_all["Too_long_and_fail"] = 0
    
    for episode in trange(num_episodes):
        info["success"] = 0
        info["stop_fail"] = 0
        info["success_but_not_stop"] = 0
        info["Too_long"] = 0
        info["distance"] = 0
        info["collision"] = 0
        info["unknow"] = 0
        info["a_star"] = 0
        info["task"] = task
        info["answer"] = " "
        iter_step = 0
        action_dict = dict()
        agent.reset()
        agent.set_map(min_x, max_y, pixel_x, pixel_y, result_map, obstacle_map)
        image_list = []
        #Todo
        #初始化位置和角度,通过地图初始化,返回transforms
        possible_starts = np.argwhere(start_map == 1)
        print("goal_idx", goal_idx, "goal_name", target_goals[goal_idx], "split_id", split_id)
        goal_index = agent.location_2_map((target_goals[goal_idx]["pos"][0],target_goals[goal_idx]["pos"][1]))
        finnal_theta = target_goals[goal_idx]["pos"][2]
        
        # possible_starts = possible_starts[(possible_starts[:, 0] >= 750) & (possible_starts[:, 0] < 1020)]

        start_index = tuple(rand_gen.choice(possible_starts))
        start_theta = rand_gen.uniform(-math.pi, math.pi)
        print(start_index, start_theta)
        image_transforms = agent.set_transforms(start_index, start_theta, split_id)
        image_list.append(image_transforms)

        record = False
        dagger_near_count = 0
        while not agent.over:
            action = agent.act_gs(image_transforms, task)
            
            action_dict[iter_step] = action["action"]
            iter_step+=1
            image_transforms = agent.get_transforms_smooth(action["action"], split_id, dagger)
            image_list.append(image_transforms)
            dis = distance(agent.location[-1], agent.map_2_location(goal_index))
            if dis < 5 and dagger:
                dagger_near_count += 1
                if dagger_near_count > 5:
                    agent.over = True
            if dis < 5 and record==False:
                info["success_but_not_stop"] += 1
                info_all["near"] += 1
                record = True
            if iter_step>stop_step:
                break
        info["answer"] = "None"
        if dagger:
            agent.finnal_dagger(goal_index, finnal_theta)

        if agent.over:
            if distance(agent.location[-1], agent.map_2_location(goal_index)) < 8:
                info["success"] += 1
                info_all["success"] += 1
            elif agent.collision:
                info["collision"] += agent.collision_count
                info_all["collision"] += 1
            elif agent.stop:
                info["stop_fail"] += 1
                info_all["stop_fail"] += 1
            else:
                info["unknow"] += 1
        else:
            info["Too_long"] += 1
            info_all["Too_long"] += 1
            if distance(agent.location[-1], agent.map_2_location(goal_index)) < 8:
                info_all["Too_long_but_success"] += 1
            else:
                info_all["Too_long_and_fail"] += 1
        info["distance"] = distance(agent.location[-1], agent.map_2_location(goal_index))
            
        count+=1

        if dagger:
            os.makedirs(os.path.join(save_path, f"{split_id*num_episodes+episode}"), exist_ok=True)
            os.makedirs(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"), "image"), exist_ok=True)
            with open(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"),"gt_action.json"), "w") as f:
                json.dump(agent.gt_actions, f, indent=4)
            
            with open(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"),"frames.json"), "w") as f:
                json.dump(agent.frames[:-1], f, indent=4)

            with open(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"),"action.json"), "w") as f:
                json.dump(action_dict, f, indent=4)
            for i, img_array in enumerate(image_list):
                img = Image.fromarray(img_array)
                img.save(os.path.join(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"), "image"), "{}.png".format(i)))

            with open(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"),"simutor_info.json"), "w") as f:
                json.dump(info, f, indent=4)

            with open(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"),"location_info.json"), "w") as f:
                json.dump(agent.location, f, indent=4)

            with open(os.path.join(os.path.join(save_path, f"{split_id*num_episodes+episode}"),"angle_info.json"), "w") as f:
                json.dump(agent.angle, f, indent=4)

        else:
            os.makedirs(os.path.join(save_path, "image"), exist_ok=True)
            os.makedirs(os.path.join(save_path, "log"), exist_ok=True)
            for i, img_array in enumerate(image_list):
                img = Image.fromarray(img_array)
                img.save(os.path.join(os.path.join(save_path, "image"),"{}_{}.png".format(episode, i)))  # 保存为 PNG 格式

            with open(os.path.join(os.path.join(save_path, "log"),"simutor_info_{}.json".format(episode)), "w") as f:
                json.dump(info, f, indent=4)

            with open(os.path.join(os.path.join(save_path, "log"),"location_info_{}.json".format(episode)), "w") as f:
                json.dump(agent.location, f, indent=4)
            
            with open(os.path.join(os.path.join(save_path, "log"),"simutor_info_all.json"), "w") as f:
                json.dump(info_all, f, indent=4)
            
            create_video(os.path.join(save_path, "image"), os.path.join(save_path, "video"), episode, len(image_list))


def evaluate_agent_collect(split_id, runtime_config=None) -> None:
    runtime_config = resolve_runtime_config(runtime_config, require_model=False, require_unseen=False)
    save_root = runtime_config["output_dir"]
    save_path = os.path.join(save_root, "collect_data")
    os.makedirs(save_path, exist_ok=True)

    map_path = runtime_config["map_path"]
    slice_path = runtime_config["slice_path"]
    map_data, min_x, min_y, max_x, max_y, pixel_x, pixel_y = read_map(map_path, slice_path)
    result_map, obstacle_map, start_map = create_map(map_data, min_x, max_y, pixel_x, pixel_y, dagger=True)

    with open(runtime_config["location_path"], 'r') as file:
        goal_locations = json.load(file)

    goal_idx = split_id % len(goal_locations)
    task = f"Find the {goal_locations[goal_idx]['name']}"

    agent = LMVidAgnet_special_token_seperator_multi_step(save_path, runtime_config, planner_only=True)
    num_episodes = runtime_config["num_episodes"]
    stop_step = runtime_config["stop_step"]
    rand_gen = random.Random(time.time())
    agent.render_setup()

    for episode in trange(num_episodes):
        info = {
            "task": task,
            "success": 0,
            "stop_fail": 0,
            "success_but_not_stop": 0,
            "Too_long": 0,
            "distance": 0,
            "collision": 0,
            "unknow": 0,
            "a_star": 0,
            "answer": "None",
        }
        action_dict = {}
        iter_step = 0
        record = False
        near_count = 0

        agent.reset()
        agent.set_map(min_x, max_y, pixel_x, pixel_y, result_map, obstacle_map)
        image_list = []
        possible_starts = np.argwhere(start_map == 1)
        goal_index = agent.location_2_map((goal_locations[goal_idx]["pos"][0], goal_locations[goal_idx]["pos"][1]))
        finnal_theta = goal_locations[goal_idx]["pos"][2]
        start_index = tuple(rand_gen.choice(possible_starts))
        start_theta = rand_gen.uniform(-math.pi, math.pi)

        image_transforms = agent.set_transforms(start_index, start_theta, split_id)
        image_list.append(image_transforms)

        while not agent.over:
            action = agent.act_gt(goal_index, episode)
            action_dict[iter_step] = action["action"]
            iter_step += 1
            image_transforms = agent.get_transforms_smooth(action["action"], split_id, dagger=True)
            image_list.append(image_transforms)

            dis = distance(agent.location[-1], agent.map_2_location(goal_index))
            if dis < 5:
                near_count += 1
                if near_count > 5:
                    agent.over = True
            if dis < 5 and record is False:
                info["success_but_not_stop"] += 1
                record = True
            if iter_step > stop_step:
                break

        agent.finnal_dagger(goal_index, finnal_theta)

        if agent.over:
            if distance(agent.location[-1], agent.map_2_location(goal_index)) < 8:
                info["success"] += 1
            elif agent.collision:
                info["collision"] += agent.collision_count
            elif agent.stop:
                info["stop_fail"] += 1
            else:
                info["unknow"] += 1
        else:
            info["Too_long"] += 1
        info["distance"] = distance(agent.location[-1], agent.map_2_location(goal_index))

        episode_dir = os.path.join(save_path, f"{split_id * num_episodes + episode}")
        os.makedirs(episode_dir, exist_ok=True)
        os.makedirs(os.path.join(episode_dir, "image"), exist_ok=True)
        with open(os.path.join(episode_dir, "gt_action.json"), "w") as f:
            json.dump(agent.gt_actions, f, indent=4)
        with open(os.path.join(episode_dir, "frames.json"), "w") as f:
            json.dump(agent.frames[:-1], f, indent=4)
        with open(os.path.join(episode_dir, "action.json"), "w") as f:
            json.dump(action_dict, f, indent=4)
        for i, img_array in enumerate(image_list):
            img = Image.fromarray(img_array)
            img.save(os.path.join(episode_dir, "image", f"{i}.png"))
        with open(os.path.join(episode_dir, "simutor_info.json"), "w") as f:
            json.dump(info, f, indent=4)
        with open(os.path.join(episode_dir, "location_info.json"), "w") as f:
            json.dump(agent.location, f, indent=4)
        with open(os.path.join(episode_dir, "angle_info.json"), "w") as f:
            json.dump(agent.angle, f, indent=4)


def build_agent_args(runtime_config):
    return SimpleNamespace(
        model_path=runtime_config["model_path"],
        model_base=runtime_config.get("model_base"),
        conv_mode=runtime_config.get("conv_mode", "vicuna_v1"),
    )


class LMVidAgnet_special_token_seperator_multi_step():
    def __init__(self, result_path, runtime_config, planner_only=False):
        
        print("!!!!! Initlize agent")
        
        self.result_path = result_path
        os.makedirs(self.result_path, exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "log"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "video"), exist_ok=True)
        os.makedirs(os.path.join(self.result_path, "image"), exist_ok=True)


        self.runtime_config = runtime_config
        self.planner_only = planner_only
        self.args = build_agent_args(runtime_config)
        self.model = None
        if not self.planner_only:
            self.load_model(self.args.model_path)
        

        self.promt_template = "Imagine you are a robot programmed for navigation tasks. You have been given a video of historical observations and an image of the current observation <image>. Your assigned task is: '{}'. Analyze this series of images to decide your next move, which could involve turning left or right by a specific degree or moving forward a certain distance."
        self.quesetion_template = "<image>\n Given the egocentric video, please answer the question: {}"

        self.rgb_list = []
        self.topdown_map_list = []
        self.action_prob = []
        self.trace_images = []

        self.count_id = 0
        self.dagger_count = 0
        self.reset()

    def load_model(self, model_path):
        #TODO: load your model here
        '''
        Example: 
        self.model = load_pretrained_model_smooth(model_path)
        return pred_actions
        '''

        raise ValueError("Need load model")



    def predict_inference(self, prompt, rgb_list):
        #TODO: add your model infra
        '''
        Example: 
        pred_actions = self.model(prompt, rgb_list)
        return pred_actions
        '''

        raise ValueError("Need add model")
        

    def reset(self):
        # print(len(self.topdown_map_list))
        if len(self.topdown_map_list)!=0:
            output_video_path = os.path.join(self.result_path, "video","{}.gif".format(self.episode_id))

            imageio.mimsave(output_video_path, self.topdown_map_list)


        self.transformation_list = []
        self.rgb_list = []
        self.topdown_map_list = []
        # self.action_list = []
        self.last_action = None
        self.count_id += 1
        self.count_stop = 0
        self.pending_action_list = []
        self.action_prob = []

        #实现根据动作更新位置和角度
        self.location = []
        self.angle = []
        self.frames = []
        self.gt_actions = []
        self.trace_images = []
        self.over = False
        self.first_forward = False
        self.dagger_count = 0
        self.collision = False
        self.collision_count = 0
        self.stop = False

        if self.model is not None:
            self.model.short_nav_history = []
            self.model.final_token_length_lst = []
            self.model.long_term_histroy = []
            self.model.count_weight = 1 
            self.model.start_img_index = 0

    def set_map(self, min_x, max_y, pixel_x, pixel_y, result_map, obstacle_map):
        self.min_x = min_x
        self.max_y = max_y
        self.pixel_x = pixel_x
        self.pixel_y = pixel_y
        self.result_map = result_map
        self.obstacle_map = obstacle_map


    def act_gs(self, image, task):
        rgb = image

        self.rgb_list.append(rgb)

        if len(self.pending_action_list) != 0 :
            temp_action = self.pending_action_list.pop(0)
            
            return {"action": temp_action}

        t = time.time()
 
        navigation_qs = self.promt_template.format(task)
        navigation = self.predict_inference(navigation_qs, self.rgb_list)

        self.coordinate_change_location = self.location[-1]
        self.coordinate_change_angle = self.angle[-1]
        self.all_navigation = navigation[0]
        self.get_trace_image()
        for i in range(4):
            self.pending_action_list.append(navigation[0][i])

        return {"action": self.pending_action_list.pop(0)}
    
    def act_gs_debug(self, task):
        navigations = []
        for l in range(1,111):
            print(l)
            self.rgb_list = []
            for i in range(l):
                img_path = Path(self.runtime_config["debug_test_image_dir"]) / f"{i}.png"
                img = Image.open(img_path)
                img_array = np.array(img)
                self.rgb_list.append(img_array)

    
            navigation_qs = self.promt_template.format(task)
            navigation = self.predict_inference(navigation_qs, self.rgb_list)
            navigation_mem = navigation[0].tolist()
            navigations.append(navigation_mem)
        with open("navigations.json", 'w') as file:
            json.dump(navigations, file, indent=4)
    
    def act_gt(self, goal_index, episode):

        if len(self.pending_action_list) != 0 :
            temp_action = self.pending_action_list.pop(0)
            
            return {"action": temp_action}

        t = time.time()
        self.dagger(goal_index, episode)
        navigation = self.gt_actions[-1]
        self.coordinate_change_location = self.location[-1]
        self.coordinate_change_angle = self.angle[-1]
        self.all_navigation = navigation
        self.get_trace_image()
        for i in range(4):
            self.pending_action_list.append(navigation[i])

        return {"action": self.pending_action_list.pop(0)}


    def render_setup(self):
        self.renderer = Render(
            tau=3.0,
            location_z=0.5,
            resolution=(224,224),
            source_path=self.runtime_config["render_source_path"],
        )

    def get_image(self, split_id=0):
        angle_rad = self.angle[-1]+ math.pi/2
        angle_rad = angle_rad % (2 * math.pi)
        if angle_rad > math.pi:
            angle_rad -= 2 * math.pi
        location_x = float(self.location[-1][0])
        location_y = float(self.location[-1][1])
        T = np.array([[ 1.14003474, -0.04489175], [-0.00254621, 1.13873737]])
        p = np.array([location_x,location_y])
        q = p @ T
        location_x = float(q[0])
        location_y = float(q[1])
        location_z = 0.5
        data = {
            "camera_angle_x": 1.5698655908782146,
            "camera_angle_y": 1.5695387204868152,
            "fl_x": 112.0,
            "fl_y": 112.0,
            "k1": 0,
            "k2": 0,
            "k3": 0,
            "k4": 0,
            "p1": 0,
            "p2": 0,
            "is_fisheye": False,
            "cx": 112.0,
            "cy": 112.0,
            "w": 224.0,
            "h": 224.0,
            "aabb_scale": 32,
            "split": "test",
            "frames": [
                {
                    "file_path": "temp.png",
                    "transform_matrix": [
                        [math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x],
                        [-math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y],
                        [0.0, -1.0, 0.0, location_z],
                        [0.0, 0.0, 0.0, 1.0]
                    ]
                }
            ]
        }

        self.frames.append([
                        [-math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x],
                        [math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y],
                        [0.0, 1.0, 0.0, location_z],
                        [0.0, 0.0, 0.0, 1.0]
                    ])

        image_data = self.renderer.render(data)
        width, height = 224, 224
        image_data = np.array(image_data[0], dtype=np.uint8).reshape((height, width, 3))

        return image_data
    
    def get_image_big(self, split_id=0):
        angle_rad = self.angle[-1]+ math.pi/2
        angle_rad = angle_rad % (2 * math.pi)
        if angle_rad > math.pi:
            angle_rad -= 2 * math.pi
        location_x = float(self.location[-1][0])
        location_y = float(self.location[-1][1])
        location_z = 0.5
        
        self.frames.append([
                        [math.sin(angle_rad), 0.0, math.cos(angle_rad), location_x],
                        [-math.cos(angle_rad), 0.0, math.sin(angle_rad), location_y],
                        [0.0, 1.0, 0.0, location_z],
                        [0.0, 0.0, 0.0, 1.0]
                    ])
        image_data = self.renderer.render((location_x, location_y),angle_rad)

        return image_data
    
    def location_2_map(self, location):
        # TODO:Implement based on the relationship between your Gaussian coordinate system and map coordinate system.
        '''
        Implement based on the relationship between your Gaussian coordinate system and map coordinate system.
        Example:
        map_x = int((self.max_y - location[1])/self.pixel_y)
        map_y = int((location[0] - self.min_x)/self.pixel_x)
        return (map_x, map_y)
        '''

    def map_2_location(self, map):
        # TODO:Implement based on the relationship between your Gaussian coordinate system and map coordinate system.
        '''
        Example:
        location_y = self.max_y - (map[0] * self.pixel_y)
        location_x = self.min_x + (map[1] * self.pixel_x)
        return (location_x, location_y)
        '''
    
    def collision_check(self, start_location, end_location):
        map_location = self.location_2_map(end_location)
        map_mid_location = self.location_2_map(((start_location[0]+end_location[0])/2, (start_location[1]+end_location[1])/2))
        if self.result_map[map_location[0], map_location[1]] != 1 or self.result_map[map_mid_location[0], map_mid_location[1]] != 1:
            low = 0.0
            high = 1.0
            while (high - low) > 0.05:
                mid_t = (low + high) / 2
                mid_x = start_location[0] + mid_t * (end_location[0] - start_location[0])
                mid_y = start_location[1] + mid_t * (end_location[1] - start_location[1])
                mid_point = (mid_x, mid_y)
                map_loc = self.location_2_map(mid_point)
                if self.result_map[map_loc[0], map_loc[1]] != 1:
                    high = mid_t
                else:
                    low = mid_t
            # 计算最终的未碰撞点
            final_x = start_location[0] + low * (end_location[0] - start_location[0])
            final_y = start_location[1] + low * (end_location[1] - start_location[1])
            new_location = (final_x, final_y)
            new_map_loc = self.location_2_map(new_location)
            if self.result_map[new_map_loc[0], new_map_loc[1]] != 1:
                return True, start_location
            else:
                return True, new_location
        else:
            return False, end_location

    def set_transforms(self, location, start_theta, split_id):
        location_x = self.min_x + (self.pixel_x * location[1])
        location_y = self.max_y - (self.pixel_y * location[0])
        self.location.append((location_x, location_y)) #真实物理坐标
        self.angle.append(start_theta) 

        return self.get_image_big(split_id)
        # return self.get_image(split_id)
    
    
    def get_transforms_smooth(self, action, split_id, dagger, step_len=0.25):
        last_location = self.location[-1]
        last_angle = self.angle[-1]

        transforms_angle = self.coordinate_change_angle + math.pi
        transforms_angle = transforms_angle%(2*math.pi)
        transforms_angle = transforms_angle if transforms_angle < math.pi else transforms_angle - (math.pi*2)

        def change_coordinate(location):
            location_x = location[1]
            location_y = location[0]

            x = location_x*math.cos(transforms_angle) - location_y*math.sin(transforms_angle)
            y = location_x*math.sin(transforms_angle) + location_y*math.cos(transforms_angle)
            angle = self.coordinate_change_angle - location[2]
            angle = angle%(2*math.pi)
            angle = angle if angle < math.pi else angle - (math.pi*2)

            x += self.coordinate_change_location[0]
            y += self.coordinate_change_location[1]
            return x,y,angle

        next_location_x, next_location_y , next_angle = change_coordinate(action)

        if dagger:
            collision, new_location = self.collision_check(last_location, (next_location_x, next_location_y))
            if collision:
                next_location_x = new_location[0]
                next_location_y = new_location[1]
                self.collision_count += 1
                if self.collision_count > 8:
                    self.collision = True
                    self.over = True
            else:
                self.collision_count = 0
        else:
            self.collision_count =0

        self.location.append((next_location_x, next_location_y))
        self.angle.append(next_angle)
        move_step = distance(last_location, (next_location_x, next_location_y))
        angle_step = abs(next_angle - last_angle)

        if move_step < 0.289 and angle_step < 0.018 and self.collision_count==0:
            self.stop = True
            self.over = True
        
        image_data = self.get_image_big(split_id)
        # image_data = self.get_image(split_id)
        image = Image.fromarray(image_data)
        width1, height1 = image.size
        width2, height2 = self.trace_image.size
        new_width = width1 + width2
        new_height = max(height1, height2)
        combin_image = Image.new('RGB', (new_width, new_height))
        combin_image.paste(image, (0, 0))  # 将第一张图片放在左边
        combin_image.paste(self.trace_image, (width1, 0))  # 将第二张图片放在右边

        save_path = f'render_result/combin_image{split_id}.png'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        combin_image.save(save_path)

        return image_data
    
    def dagger(self, goal_index, episode):
        # get map
        # print("A star")
        t = time.time()
        if self.dagger_count == 0:
            rotate = True
        else:
            rotate = False
        path = a_star_algorithm_smooth(self.result_map, self.obstacle_map, self.location_2_map(self.location[-1]), goal_index, self.angle[-1], rotate)
        print("A start time: ", time.time() - t)
        if path == False:
            return False
        
        if len(path) == 1:
            start_index = path[0][0]
            start_theta = path[0][1]
            path.append(((int((start_index[0]+goal_index[0])/2), int((start_index[1]+goal_index[1])/2)), start_theta))
        
        temp_path = []
        for p in path:
            x = self.min_x + (self.pixel_x * p[0][1])
            y = self.max_y - (self.pixel_y * p[0][0])
            temp_path.append([x, y, p[1]])
        
        trace_info = move_to_goal_spline_old(temp_path, rotate)
        self.gt_actions.append(trace_info)
        self.dagger_count += 1
        return True
    
    def process_location(self, i, goal_index, finnal_theta, results):      
        rotate = (i == 0)
        # 转换起始坐标
        start_map = self.location_2_map(self.location[i])
        angle = self.angle[i]
        
        # 路径规划
        path = a_star_algorithm_smooth(
            self.result_map,
            self.obstacle_map,
            start_map,
            goal_index,
            angle,
            rotate
        )
        
        # 错误处理
        if not path:
            results[i] = False
            return False

        # 路径长度处理
        if len(path) == 1:
            start_index = path[0][0]
            start_theta = path[0][1]
            mid_point = (
                (start_index[0] + goal_index[0]) // 2,
                (start_index[1] + goal_index[1]) // 2
            )
            path.append((mid_point, start_theta))

        # 坐标转换
        temp_path = []
        for p in path:
            x = self.min_x + self.pixel_x * p[0][1]
            y = self.max_y - self.pixel_y * p[0][0]
            temp_path.append([x, y, p[1]])

        # 生成运动轨迹
        trace_info = move_to_goal_spline_theta(temp_path, finnal_theta, rotate)
        results[i] = trace_info

        return True

    def finnal_dagger(self, goal_index, finnal_theta):
        t = time.time()
        n = len(self.location)
        results = [None] * n  # 预分配结果列表

        with ThreadPoolExecutor(max_workers=48) as executor:
            futures = [
                executor.submit(
                    self.process_location,
                    i, goal_index, finnal_theta, results
                )
                for i in range(n)
            ]
            # 仅等待所有任务完成，不检查结果
            for future in concurrent.futures.as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"Task raised an exception: {e}")

        # 按顺序合并结果
        self.dagger_finnal_count = 0
        for i in range(n):
            if results[i] != False:
                self.gt_actions.append(results[i])
                self.dagger_finnal_count += 1
            else:
                break
        print("A start time: ", time.time() - t, "path_len = ", len(self.location), "a_star_end = ", self.dagger_finnal_count)
        
    
    def get_trace_image(self):
        actions = self.all_navigation
        x = [action[1] for action in actions]  # x 坐标
        y = [action[0] for action in actions]  # y 坐标
        theta = [action[2] for action in actions]  # 与 x 轴正半轴的夹角（弧度制）

        # 箭头的长度（固定值）
        arrow_length = 0.4

        # 创建图形
        plt.figure(figsize=(8, 8))

        # 绘制点
        plt.scatter(x, y, color='blue', label='Points')

        # 绘制箭头
        for i in range(len(x)):
            dx = arrow_length * np.sin(theta[i])  # x 方向分量
            dy = arrow_length * np.cos(theta[i])  # y 方向分量
            plt.arrow(x[i], y[i], dx, dy, head_width=0.05, head_length=0.05, fc='red', ec='red')

        # 设置图形属性
        plt.title("Visualization of Actions (Theta in Radians)")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.grid(True)
        plt.legend()
        plt.axis('equal')  # 保证 x 和 y 轴比例相同

        img_buf = io.BytesIO()
        plt.savefig(img_buf, format='png', dpi=224) 
        plt.close()  # 关闭当前图像

        # 将图像从内存中加载并调整大小为 224x224
        img_buf.seek(0)  # 移动到字节流的开始
        img = Image.open(img_buf)
        img = img.resize((224, 224))  # 调整大小为 224x224
        self.trace_image = img
        self.trace_images.append(self.trace_image)
