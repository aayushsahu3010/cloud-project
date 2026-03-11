import matplotlib.pyplot as plt
import os

def load_data(filename):
    if not os.path.exists(filename):
        print(f"File {filename} not found.")
        return []
    with open(filename, 'r') as f:
        return [float(line.strip()) for line in f if line.strip()]

def plot_comparison():
    # Load rewards
    baseline_rewards = load_data('logs_baseline/ppo_smoothed_rewards.txt')
    shift_rewards = load_data('logs_shift/ppo_shift_smoothed_rewards.txt')
    
    # Load CPU utilization
    baseline_cpu = load_data('logs_baseline/ppo_cpu_utils_smoothed.txt')
    shift_cpu = load_data('logs_shift/ppo_shift_cpu_utils_smoothed.txt')
    
    # Load SLO preservation
    baseline_slo = load_data('logs_baseline/ppo_slo_preservation_smoothed.txt')
    shift_slo = load_data('logs_shift/ppo_shift_slo_preservation_smoothed.txt')
    
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Rewards
    plt.subplot(1, 3, 1)
    if baseline_rewards: plt.plot(baseline_rewards, label='Baseline', color='steelblue')
    if shift_rewards: plt.plot(shift_rewards, label='Shift-Aware', color='darkorange')
    plt.title('Smoothed Rewards')
    plt.xlabel('Episodes')
    plt.ylabel('Rewards')
    plt.legend()
    
    # Plot 2: CPU Utilization
    plt.subplot(1, 3, 2)
    if baseline_cpu: plt.plot(baseline_cpu, label='Baseline', color='steelblue')
    if shift_cpu: plt.plot(shift_cpu, label='Shift-Aware', color='darkorange')
    plt.title('CPU Utilization')
    plt.xlabel('Episodes')
    plt.ylabel('Util')
    plt.legend()
    
    # Plot 3: SLO Preservation
    plt.subplot(1, 3, 3)
    if baseline_slo: plt.plot(baseline_slo, label='Baseline', color='steelblue')
    if shift_slo: plt.plot(shift_slo, label='Shift-Aware', color='darkorange')
    plt.title('SLO Preservation')
    plt.xlabel('Episodes')
    plt.ylabel('Preservation')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('comparison_plot.png')
    print("Graph saved as comparison_plot.png")

if __name__ == "__main__":
    plot_comparison()
