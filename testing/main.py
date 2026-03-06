import argparse
import os
from ppo.meta_ppo import MetaPPO
from rl_env import Env

def main():
    parser = argparse.ArgumentParser(description='Run Meta-PPO experiments')
    parser.add_argument('--mode', type=str, default='baseline', choices=['baseline', 'shift_aware'],
                        help='Experiment mode (baseline or shift_aware)')
    args = parser.parse_args()

    env = Env()
    function_name = 'sample_function'
    
    result_dir = f'./results/{args.mode}'
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    agent = MetaPPO(env, function_name, mode=args.mode, result_dir=result_dir)
    print(f"Starting {args.mode} experiment...")
    agent.train()
    print(f"{args.mode} experiment completed.")

if __name__ == "__main__":
    main()
