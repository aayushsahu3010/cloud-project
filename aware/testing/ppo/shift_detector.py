import numpy as np

class ShiftDetector:
    def __init__(self, feature_indices=[0, 6, 7], window_size=20, kl_threshold=2.0, epsilon=1e-6):
        """
        Distribution Shift Detector using SYMMETRIC KL divergence on full multivariate Gaussian.
        Drop-in replacement for Code 2 — same API, upgraded logic from Code 1.

        :param feature_indices: Indices of state features to track (e.g. CPU=0, Ingestion=6, Latency=7)
        :param window_size: Number of episodes to track for the current distribution
        :param kl_threshold: Symmetric KL divergence threshold to trigger shift
        :param epsilon: Small value added to covariance diagonal for numerical stability
        """
        self.feature_indices = feature_indices
        self.window_size     = window_size
        self.kl_threshold    = kl_threshold  # was kl_threshold in Code 2, was threshold in Code 1
        self.epsilon         = epsilon        # was hardcoded 1e-6 in Code 1

        self.baseline_mean = None
        self.baseline_cov  = None             # upgraded from baseline_std → full covariance

    # ------------------------------------------------------------------ #
    #  SAME helper as Code 2 — nested episode list → flat feature matrix  #
    # ------------------------------------------------------------------ #
    def _extract_features(self, episode_states):
        """
        Flatten nested episode list and extract selected feature columns.
        episode_states: list[episodes] of list[steps] of state vectors
        Returns: np.array of shape (N, len(feature_indices))
        """
        all_states = []
        for ep in episode_states:
            all_states.extend(ep)
        all_states = np.array(all_states)               # (N, state_dim)
        return all_states[:, self.feature_indices]       # (N, num_features)

    def _safe_cov(self, features):
        """
        Compute covariance matrix with epsilon regularization on diagonal.
        Matches Code 1's: np.cov(...) + 1e-6 * np.eye(d)
        """
        cov = np.cov(features, rowvar=False)
        if cov.ndim == 0:                               # single feature edge case
            cov = np.array([[float(cov)]])
        return cov + self.epsilon * np.eye(cov.shape[0])

    # ------------------------------------------------------------------ #
    #  SAME name as Code 2, but stores cov instead of std                 #
    # ------------------------------------------------------------------ #
    def fit_baseline(self, episode_states):
        """
        Compute baseline mean and FULL covariance from stable training episodes.
        Replaces Code 2's fit_baseline (which stored std only).
        """
        if len(episode_states) == 0:
            return

        features = self._extract_features(episode_states)
        self.baseline_mean = np.mean(features, axis=0)
        self.baseline_cov  = self._safe_cov(features)   # full matrix, not just std

        print(f"[ShiftDetector] Baseline fitted on {len(features)} steps: "
              f"Mean={self.baseline_mean}, Cov=\n{self.baseline_cov}")

    # ------------------------------------------------------------------ #
    #  SAME as Code 2                                                      #
    # ------------------------------------------------------------------ #
    def reset_baseline(self):
        """Clear the baseline distribution."""
        self.baseline_mean = None
        self.baseline_cov  = None                        # was baseline_std in Code 2

    # ------------------------------------------------------------------ #
    #  SAME signature as Code 2, but uses Code 1's symmetric KL logic     #
    # ------------------------------------------------------------------ #
    def detect_shift(self, current_episode_states):
        """
        Compute SYMMETRIC KL divergence between baseline and current distribution.
        Uses full multivariate Gaussian (Code 1 logic).
        Returns: (is_shift: bool, avg_kl: float)  ← same return shape as Code 2
        """
        if self.baseline_mean is None or len(current_episode_states) == 0:
            return False, 0.0

        features     = self._extract_features(current_episode_states)
        current_mean = np.mean(features, axis=0)
        current_cov  = self._safe_cov(features)

        d = len(self.baseline_mean)

        # Pre-compute inverses
        inv_current_cov  = np.linalg.inv(current_cov)
        inv_baseline_cov = np.linalg.inv(self.baseline_cov)

        mean_diff = current_mean - self.baseline_mean

        # --- KL( baseline || current ) ---  (same as Code 1's kl_0_1)
        kl_base_to_curr = 0.5 * (
            np.trace(inv_current_cov @ self.baseline_cov)
            + mean_diff.T @ inv_current_cov @ mean_diff
            - d
            + np.log(np.linalg.det(current_cov) / np.linalg.det(self.baseline_cov))
        )

        # --- KL( current || baseline ) ---  (same as Code 1's kl_1_0)
        kl_curr_to_base = 0.5 * (
            np.trace(inv_baseline_cov @ current_cov)
            + (-mean_diff).T @ inv_baseline_cov @ (-mean_diff)
            - d
            + np.log(np.linalg.det(self.baseline_cov) / np.linalg.det(current_cov))
        )

        # --- Symmetric average (Code 1's avg_kl) ---
        avg_kl   = (kl_base_to_curr + kl_curr_to_base) / 2.0
        is_shift = avg_kl > self.kl_threshold

        print(f"[ShiftDetector] Symmetric KL: {avg_kl:.4f} | "
              f"Threshold: {self.kl_threshold} | Shift: {is_shift}")

        return is_shift, avg_kl                          # same tuple shape as Code 2








# import numpy as np

# class ShiftDetector:
#     def __init__(self, feature_indices=[0, 6, 7], window_size=20, kl_threshold=2.0, epsilon=1e-6):
#         """
#         Distribution Shift Detector using KL divergence on selected state features.
        
#         :param feature_indices: Indices of state features to track (e.g. CPU util=0, Ingestion Rate=6, Latency=7)
#         :param window_size: Number of episodes to track for the current distribution
#         :param kl_threshold: KL divergence threshold to trigger shift mode
#         :param epsilon: Small value to avoid division by zero
#         """
#         self.feature_indices = feature_indices
#         self.window_size = window_size
#         self.kl_threshold = kl_threshold
#         self.epsilon = epsilon
        
#         self.baseline_mean = None
#         self.baseline_std = None

#     def _extract_features(self, episode_states):
#         """
#         Flatten the batch of episodes and extract specific features.
#         episode_states: list of length (num_episodes), where each element is a list of length (num_steps) containing state vectors
#         """
#         all_states = []
#         for ep in episode_states:
#             all_states.extend(ep)
#         all_states = np.array(all_states) # shape (N, state_dim)
#         features = all_states[:, self.feature_indices] # shape (N, len(feature_indices))
#         return features

#     def fit_baseline(self, episode_states):
#         """
#         Compute mean and variance of features from recent stable episodes (training distribution).
#         """
#         if len(episode_states) == 0:
#             return
#         features = self._extract_features(episode_states)
#         self.baseline_mean = np.mean(features, axis=0)
#         self.baseline_std = np.std(features, axis=0) + self.epsilon
#         print(f"[ShiftDetector] Baseline fitted on {len(features)} steps: Mean={self.baseline_mean}, Std={self.baseline_std}")

#     def reset_baseline(self):
#         """
#         Clear the baseline distribution.
#         """
#         self.baseline_mean = None
#         self.baseline_std = None

#     def detect_shift(self, current_episode_states):
#         """
#         Compute KL divergence and detect shift.
#         Returns: (is_shift, kl_div_sum)
#         """
#         if self.baseline_mean is None or len(current_episode_states) == 0:
#             return False, 0.0

#         features = self._extract_features(current_episode_states)
#         curr_mean = np.mean(features, axis=0)
#         curr_std = np.std(features, axis=0) + self.epsilon
        
#         # Assume Gaussians. KL(P_train || P_curr)
#         # P_train=(self.baseline_mean, self.baseline_std), P_curr=(curr_mean, curr_std)
#         # KL(P || Q) = log(std_Q / std_P) + (std_P^2 + (mean_P - mean_Q)^2) / (2 * std_Q^2) - 0.5
        
#         log_std_diff = np.log(curr_std / self.baseline_std)
#         variance_term = (self.baseline_std**2 + (self.baseline_mean - curr_mean)**2) / (2 * curr_std**2)
        
#         kl_divs = log_std_diff + variance_term - 0.5
#         kl_div_sum = np.sum(kl_divs)
        
#         is_shift = kl_div_sum > self.kl_threshold
#         # if is_shift:
#         #     print(f"[ShiftDetector] Computed KL: {kl_div_sum:.3f} > {self.kl_threshold}. Curr Mean={curr_mean}, Curr Std={curr_std}")
        
#         return is_shift, kl_div_sum
