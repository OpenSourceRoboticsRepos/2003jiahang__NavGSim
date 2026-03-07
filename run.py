#!/usr/bin/env python3

import argparse
import os

import random

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-type",
        choices=["dagger", "eval_smooth", "collect_data"],
        required=True,
        help="run type of the experiment (train, eval, inference)",
    )
    
    parser.add_argument(
        "--split-id",
        type=int,
        required=True,
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--map-path", type=str, default=None)
    parser.add_argument("--slice-path", type=str, default=None)
    parser.add_argument("--location-path", type=str, default=None)
    parser.add_argument("--unseen-location-path", type=str, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--conv-mode", type=str, default=None)
    parser.add_argument("--render-source-path", type=str, default=None)
    parser.add_argument("--test-image-dir", type=str, default=None)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--stop-step", type=int, default=None)

    args = parser.parse_args()
    run_exp(**vars(args))


def run_exp(run_type: str, split_id: str, **kwargs) -> None:

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.set_num_threads(1)
    
    if run_type == "eval_smooth":
        from eval.nonlearning_agents_smooth import evaluate_agent_smooth

        runtime_config = {
            "output_dir": kwargs.get("output_dir"),
            "map_path": kwargs.get("map_path"),
            "slice_path": kwargs.get("slice_path"),
            "location_path": kwargs.get("location_path"),
            "unseen_location_path": kwargs.get("unseen_location_path"),
            "model_path": kwargs.get("model_path"),
            "model_base": kwargs.get("model_base"),
            "conv_mode": kwargs.get("conv_mode"),
            "render_source_path": kwargs.get("render_source_path"),
            "debug_test_image_dir": kwargs.get("test_image_dir"),
            "num_episodes": kwargs.get("num_episodes"),
            "stop_step": kwargs.get("stop_step"),
        }
        torch.backends.cudnn.deterministic = True
        evaluate_agent_smooth(split_id, runtime_config=runtime_config)
        return
  
  
    if run_type == "dagger":
        from eval.nonlearning_agents_smooth import evaluate_agent_smooth

        runtime_config = {
            "output_dir": kwargs.get("output_dir"),
            "map_path": kwargs.get("map_path"),
            "slice_path": kwargs.get("slice_path"),
            "location_path": kwargs.get("location_path"),
            "unseen_location_path": kwargs.get("unseen_location_path"),
            "model_path": kwargs.get("model_path"),
            "model_base": kwargs.get("model_base"),
            "conv_mode": kwargs.get("conv_mode"),
            "render_source_path": kwargs.get("render_source_path"),
            "debug_test_image_dir": kwargs.get("test_image_dir"),
            "num_episodes": kwargs.get("num_episodes"),
            "stop_step": kwargs.get("stop_step"),
        }
        torch.backends.cudnn.deterministic = True
        evaluate_agent_smooth(split_id, dagger=True, runtime_config=runtime_config)
        return

    if run_type == "collect_data":
        from eval.nonlearning_agents_smooth import evaluate_agent_collect

        runtime_config = {
            "output_dir": kwargs.get("output_dir"),
            "map_path": kwargs.get("map_path"),
            "slice_path": kwargs.get("slice_path"),
            "location_path": kwargs.get("location_path"),
            "unseen_location_path": kwargs.get("unseen_location_path"),
            "model_path": kwargs.get("model_path"),
            "model_base": kwargs.get("model_base"),
            "conv_mode": kwargs.get("conv_mode"),
            "render_source_path": kwargs.get("render_source_path"),
            "debug_test_image_dir": kwargs.get("test_image_dir"),
            "num_episodes": kwargs.get("num_episodes"),
            "stop_step": kwargs.get("stop_step"),
        }
        torch.backends.cudnn.deterministic = True
        evaluate_agent_collect(split_id, runtime_config=runtime_config)
        return
  



if __name__ == "__main__":
    main()
