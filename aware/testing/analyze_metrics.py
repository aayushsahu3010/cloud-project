import os
import numpy as np

def load_data(filename):
    if not os.path.exists(filename):
        print(f"File {filename} not found.")
        return []
    with open(filename, 'r') as f:
        return [float(line.strip()) for line in f if line.strip()]

def analyze_metrics():
    # Load rewards
    baseline_rewards = load_data('logs_baseline/ppo_smoothed_rewards.txt')
    shift_rewards = load_data('logs_shift/ppo_shift_smoothed_rewards.txt')
    
    # Load CPU utilization
    baseline_cpu = load_data('logs_baseline/ppo_cpu_utils_smoothed.txt')
    shift_cpu = load_data('logs_shift/ppo_shift_cpu_utils_smoothed.txt')
    
    # Load SLO preservation
    baseline_slo = load_data('logs_baseline/ppo_slo_preservation_smoothed.txt')
    shift_slo = load_data('logs_shift/ppo_shift_slo_preservation_smoothed.txt')

    print("\n" + "="*50)
    print("📈 PERFORMANCE METRICS COMPARISON")
    print("="*50)

    # Helper function to compute and print stats
    def print_stat_comparison(metric_name, baseline_data, shift_data, higher_is_better=True):
        if not baseline_data or not shift_data:
            print(f"{metric_name}: Data missing.")
            return
            
        b_mean = np.mean(baseline_data)
        s_mean = np.mean(shift_data)
        
        diff = s_mean - b_mean
        pct_change = (diff / abs(b_mean)) * 100 if b_mean != 0 else 0
        
        print(f"\n--- {metric_name} ---")
        print(f"Baseline Mean:    {b_mean:.4f}")
        print(f"Shift-Aware Mean: {s_mean:.4f}")
        
        # Determine if the change is an improvement
        if higher_is_better:
            improved = diff > 0
            color_code = "🟢" if improved else "🔴"
            word = "INCREMENT" if improved else "DECREMENT"
        else:
            improved = diff < 0
            color_code = "🟢" if improved else "🔴"
            word = "DECREMENT" if improved else "INCREMENT"
            
        print(f"Absolute Change:  {diff:+.4f}")
        print(f"Percent Change:   {color_code} {pct_change:+.2f}% ({word})")

    # 1. Rewards (Higher is Better)
    print_stat_comparison("Average Smoothed Reward", baseline_rewards, shift_rewards, higher_is_better=True)
    
    # 2. SLO Preservation (Higher is Better)
    print_stat_comparison("Average SLO Preservation (%)", baseline_slo, shift_slo, higher_is_better=True)
    
    # 3. CPU Utilization (Generally Lower/More Efficient is Better, depending on context)
    # Assuming efficiently dropping CPU usage while maintaining SLOs is the goal
    print_stat_comparison("Average CPU Utilization (%)", baseline_cpu, shift_cpu, higher_is_better=False)

    print("\n" + "="*50)
    
    # Calculate performance during the "Crisis" (e.g., last 100 epochs where shift might be most impactful)
    crisis_window = min(100, len(baseline_rewards), len(shift_rewards))
    if crisis_window > 0:
        print(f"🚨 CRISIS WINDOW ANALYSIS (Last {crisis_window} episodes)")
        print("-" * 50)
        
        b_cris_rew = np.mean(baseline_rewards[-crisis_window:])
        s_cris_rew = np.mean(shift_rewards[-crisis_window:])
        rew_diff = s_cris_rew - b_cris_rew
        rew_pct = (rew_diff / abs(b_cris_rew)) * 100 if b_cris_rew != 0 else 0
        print(f"Reward Difference: {s_cris_rew:.2f} vs {b_cris_rew:.2f} -> {rew_pct:+.2f}%")
        
        b_cris_slo = np.mean(baseline_slo[-crisis_window:])
        s_cris_slo = np.mean(shift_slo[-crisis_window:])
        slo_diff = s_cris_slo - b_cris_slo
        slo_pct = (slo_diff / abs(b_cris_slo)) * 100 if b_cris_slo != 0 else 0
        print(f"SLO Difference:    {s_cris_slo:.2f}% vs {b_cris_slo:.2f}% -> {slo_pct:+.2f}%")
        print("="*50 + "\n")

if __name__ == "__main__":
    analyze_metrics()
