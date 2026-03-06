import matplotlib.pyplot as plt
import numpy as np
import os

def load_data(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return []
    with open(file_path, 'r') as f:
        return [float(line.strip()) for line in f]

def plot_comparison():
    b_rewards = load_data('results/baseline/ppo_smoothed_rewards.txt')
    s_rewards = load_data('results/shift_aware/ppo_smoothed_rewards.txt')
    
    b_cpu = load_data('results/baseline/ppo_cpu_utils_smoothed.txt')
    s_cpu = load_data('results/shift_aware/ppo_cpu_utils_smoothed.txt')
    
    b_slo = load_data('results/baseline/ppo_slo_preservation_smoothed.txt')
    s_slo = load_data('results/shift_aware/ppo_slo_preservation_smoothed.txt')

    plt.figure(figsize=(15, 5))
    
    # Rewards
    plt.subplot(1, 3, 1)
    plt.plot(b_rewards, label='Baseline', color='red')
    plt.plot(s_rewards, label='Shift-Aware', color='green')
    plt.axvline(x=250, color='gray', linestyle='--', label='Shift')
    plt.title('Reward Comparison')
    plt.legend()
    
    # CPU
    plt.subplot(1, 3, 2)
    plt.plot(b_cpu, label='Baseline', color='red')
    plt.plot(s_cpu, label='Shift-Aware', color='green')
    plt.axvline(x=250, color='gray', linestyle='--', label='Shift')
    plt.title('CPU Utilization')
    
    # SLO
    plt.subplot(1, 3, 3)
    plt.plot(b_slo, label='Baseline', color='red')
    plt.plot(s_slo, label='Shift-Aware', color='green')
    plt.axvline(x=250, color='gray', linestyle='--', label='Shift')
    plt.title('SLO Preservation')
    
    plt.savefig('results/comparison_plot.png')
    plt.show()

if __name__ == "__main__":
    if not os.path.exists('results'): os.makedirs('results')
    plot_comparison()
