import os
import random
import psutil

from rl_env import RLEnvironment
from ppo.meta_ppo import MetaPPO  # baseline

def main():
    function_name = 'example_app'
    env = RLEnvironment(function_name)
    env.load_data()

    # init baseline RL agent
    agent = MetaPPO(env, function_name)
    print("Starting Baseline Meta-PPO...")
    agent.train()

if __name__ == "__main__":
    main()
