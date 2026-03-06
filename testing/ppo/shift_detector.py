import numpy as np
from scipy.stats import multivariate_normal

class ShiftDetector:
    def __init__(self, threshold=5.0, window_size=100):
        self.threshold = threshold
        self.window_size = window_size
        self.baseline_mean = None
        self.baseline_cov = None
        self.state_buffer = []
        self.recent_states = []

    def add_state(self, state):
        self.recent_states.append(state)
        if len(self.recent_states) > self.window_size:
            self.recent_states.pop(0)
        
        # Also maintain a long-term buffer for baseline calculation if needed
        if self.baseline_mean is None:
            self.state_buffer.append(state)

    def compute_baseline_stats(self):
        if len(self.state_buffer) < self.window_size:
            return
        data = np.array(self.state_buffer)
        self.baseline_mean = np.mean(data, axis=0)
        self.baseline_cov = np.cov(data, rowvar=False) + 1e-6 * np.eye(data.shape[1])
        print(f"--- Baseline stats computed using {len(data)} samples ---")

    def detect_shift(self):
        if self.baseline_mean is None or len(self.recent_states) < self.window_size:
            return False, 0.0

        current_data = np.array(self.recent_states)
        current_mean = np.mean(current_data, axis=0)
        current_cov = np.cov(current_data, rowvar=False) + 1e-6 * np.eye(current_data.shape[1])

        # Symmetric KL Divergence for multivariate Gaussians
        inv_cov_1 = np.linalg.inv(current_cov)
        inv_cov_0 = np.linalg.inv(self.baseline_cov)
        
        term_0 = np.trace(inv_cov_1 @ self.baseline_cov)
        term_1 = (current_mean - self.baseline_mean).T @ inv_cov_1 @ (current_mean - self.baseline_mean)
        term_2 = len(self.baseline_mean)
        term_3 = np.log(np.linalg.det(current_cov) / np.linalg.det(self.baseline_cov))
        
        kl_0_1 = 0.5 * (term_0 + term_1 - term_2 + term_3)

        # Reverse KL
        term_0_r = np.trace(inv_cov_0 @ current_cov)
        term_1_r = (self.baseline_mean - current_mean).T @ inv_cov_0 @ (self.baseline_mean - current_mean)
        term_3_r = np.log(np.linalg.det(self.baseline_cov) / np.linalg.det(current_cov))
        
        kl_1_0 = 0.5 * (term_0_r + term_1_r - term_2 + term_3_r)
        
        avg_kl = (kl_0_1 + kl_1_0) / 2.0
        return avg_kl > self.threshold, avg_kl
