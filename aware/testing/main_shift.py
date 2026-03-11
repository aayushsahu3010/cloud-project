import os
import random
import psutil

from rl_env import RLEnvironment
from ppo.meta_ppo_shift import MetaPPO  # shift aware

def main():
    function_name = 'example_app'
    env = RLEnvironment(function_name)
    env.load_data()

    # init shift-aware RL agent
    agent = MetaPPO(env, function_name)
    print("Starting Shift-Aware Meta-PPO...")
    agent.train()

if __name__ == "__main__":
    main()
