#!/usr/bin/env python3

import argparse
import random
import os
import numpy as np
import torch

from vlnce_baselines.config.paths import build_trainer_config

import vlnce_baselines  # noqa: F401

from vlnce_baselines.ss_trainer_ETP import RLTrainer


def main():
    parser = argparse.ArgumentParser(description="CoMaR deployment server")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (default: Deployment/server/config.yaml)",
    )
    args = parser.parse_args()

    config = build_trainer_config(args.config)
    run_exp(config)


def run_exp(config) -> None:

    random.seed(config['SEED'])
    np.random.seed(config['SEED'])
    torch.manual_seed(config['SEED'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.set_num_threads(1)

    instruction = (
        'go forward down the hallway towards the plant and find the green chair '
        'after finding two green plants along the side of the hallway.'
    )

    trainer = RLTrainer(config)
    trainer._initialize_policy(config=config, load_from_ckpt=True)
    trainer.rollout('eval', instruction)


if __name__ == "__main__":
    main()
