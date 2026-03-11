import numpy as np

class ShiftDetector:
    def __init__(self, feature_indices=[0, 6, 7], window_size=20, kl_threshold=2.0, epsilon=1e-6):
        """
        Distribution Shift Detector using KL divergence on selected state features.
        
        :param feature_indices: Indices of state features to track (e.g. CPU util=0, Ingestion Rate=6, Latency=7)
        :param window_size: Number of episodes to track for the current distribution
        :param kl_threshold: KL divergence threshold to trigger shift mode
        :param epsilon: Small value to avoid division by zero
        """
        self.feature_indices = feature_indices
        self.window_size = window_size
        self.kl_threshold = kl_threshold
        self.epsilon = epsilon
        
        self.baseline_mean = None
        self.baseline_std = None

    def _extract_features(self, episode_states):
        """
        Flatten the batch of episodes and extract specific features.
        episode_states: list of length (num_episodes), where each element is a list of length (num_steps) containing state vectors
        """
        all_states = []
        for ep in episode_states:
            all_states.extend(ep)
        all_states = np.array(all_states) # shape (N, state_dim)
        features = all_states[:, self.feature_indices] # shape (N, len(feature_indices))
        return features

    def fit_baseline(self, episode_states):
        """
        Compute mean and variance of features from recent stable episodes (training distribution).
        """
        if len(episode_states) == 0:
            return
        features = self._extract_features(episode_states)
        self.baseline_mean = np.mean(features, axis=0)
        self.baseline_std = np.std(features, axis=0) + self.epsilon
        print(f"[ShiftDetector] Baseline fitted on {len(features)} steps: Mean={self.baseline_mean}, Std={self.baseline_std}")

    def reset_baseline(self):
        """
        Clear the baseline distribution.
        """
        self.baseline_mean = None
        self.baseline_std = None

    def detect_shift(self, current_episode_states):
        """
        Compute KL divergence and detect shift.
        Returns: (is_shift, kl_div_sum)
        """
        if self.baseline_mean is None or len(current_episode_states) == 0:
            return False, 0.0

        features = self._extract_features(current_episode_states)
        curr_mean = np.mean(features, axis=0)
        curr_std = np.std(features, axis=0) + self.epsilon
        
        # Assume Gaussians. KL(P_train || P_curr)
        # P_train=(self.baseline_mean, self.baseline_std), P_curr=(curr_mean, curr_std)
        # KL(P || Q) = log(std_Q / std_P) + (std_P^2 + (mean_P - mean_Q)^2) / (2 * std_Q^2) - 0.5
        
        log_std_diff = np.log(curr_std / self.baseline_std)
        variance_term = (self.baseline_std**2 + (self.baseline_mean - curr_mean)**2) / (2 * curr_std**2)
        
        kl_divs = log_std_diff + variance_term - 0.5
        kl_div_sum = np.sum(kl_divs)
        
        is_shift = kl_div_sum > self.kl_threshold
        # if is_shift:
        #     print(f"[ShiftDetector] Computed KL: {kl_div_sum:.3f} > {self.kl_threshold}. Curr Mean={curr_mean}, Curr Std={curr_std}")
        
        return is_shift, kl_div_sum
