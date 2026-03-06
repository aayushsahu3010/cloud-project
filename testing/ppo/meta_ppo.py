import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ppo.shift_detector import ShiftDetector
import matplotlib.pyplot as plt
import psutil

python_process = psutil.Process(os.getpid())

# device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')

# Hyperparameters
ENTROPY_COEFFICIENT = 0.01
CRITIC_LOSS_DISCOUNT = 0.5
MINI_BATCH_SIZE = 128
PPO_EPOCHS = 10
SGD_EPOCHS = 10
CLIP = 0.2
GAMMA = 0.99
LAMBDA = 0.95
TOTAL_ITERATIONS = 500
EPISODES_PER_ITERATION = 20
EPISODE_LENGTH = 200
NUM_STATES = 10
NUM_ACTIONS = 5
VERTICAL_SCALING_STEP = 0.1
HORIZONTAL_SCALING_STEP = 1
FLAG_CONTINUOUS_ACTION = False
MAX_NUM_REWARDS_TO_CHECK = 10
REWARD_AVG_THRESHOLD = 0.35
REWARD_STD_THRESHOLD = 0.1
MAX_SAME_ITERATIONS = 10
PLOT_FIG = False
SAVE_FIG = False
SAVE_TO_FILE = True

def print_step_info(t, state, action, reward):
    print(f"Step {t}: State {state[:2]}, Action {action}, Reward {reward}")

def calc_gae(rewards):
    returns = []
    for episode_rewards in rewards:
        discounted_reward = 0
        for reward in reversed(episode_rewards):
            discounted_reward = reward + (GAMMA * discounted_reward)
            returns.insert(0, discounted_reward)
    return torch.FloatTensor(returns)

class MetaActorNetwork(nn.Module):
    def __init__(self):
        super(MetaActorNetwork, self).__init__()
        self.fc1 = nn.Linear(NUM_STATES + 64, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, NUM_ACTIONS)
        self.rnn = nn.GRU(NUM_STATES + 1, 64, batch_first=True)

    def forward(self, x, h=None):
        # x: (batch_size, NUM_STATES + 64) OR (batch_size, NUM_STATES)
        # Handle the trajectorial embedding outside or inside?
        # AWARE architecture: concat current state with RNN embedding of history
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)

class MetaCriticNetwork(nn.Module):
    def __init__(self):
        super(MetaCriticNetwork, self).__init__()
        self.fc1 = nn.Linear(NUM_STATES + 64, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class MetaPPO:
    def __init__(self, env, function_name, mode='baseline', result_dir='./results/baseline'):
        self.env = env
        self.function_name = function_name
        self.mode = mode
        self.result_dir = result_dir
        
        # Ensure result directory exists
        if not os.path.exists(self.result_dir):
            os.makedirs(self.result_dir)

        self.actor = MetaActorNetwork().to(device)
        self.critic = MetaCriticNetwork().to(device)
        self.optimizer = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=0.0003)
        
        self.rnn = nn.GRU(NUM_STATES + 1, 64, batch_first=True).to(device)
        self.rnn_optimizer = torch.optim.Adam(self.rnn.parameters(), lr=0.0003)

        self.episode_buffer = [] # To store (s, a, r, s') for meta-learning
        self.recent_rewards = []
        self.skip_update = False
        
        # Initialize shift detector only if in shift_aware mode
        if self.mode == 'shift_aware':
            self.shift_detector = ShiftDetector(threshold=5.0, window_size=100)
            print(f"--- Shift-Aware Mode Active: Results will be saved to {self.result_dir} ---")
        else:
            self.shift_detector = None
            print(f"--- Baseline Mode Active: Results will be saved to {self.result_dir} ---")

        self.parameter_actor = None
        self.parameter_critic = None
        self.num_same_parameter_actor = 0
        self.num_same_parameter_critic = 0

        # Define checkpoint directory
        self.checkpoint_dir = os.path.join(self.result_dir, 'checkpoints')
        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)

    def save_checkpoint(self, iteration):
        checkpoint_path = os.path.join(self.checkpoint_dir, f'ppo-ep{iteration}.pth.tar')
        torch.save({
            'iteration': iteration,
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'rnn_state_dict': self.rnn.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    def calc_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        # Get history embedding
        if len(self.episode_buffer) == 0:
            h = torch.zeros(1, 1, 64).to(device)
        else:
            # Use last trajectory as history
            last_traj = self.episode_buffer[-1]
            hist_states = torch.FloatTensor(last_traj['states']).unsqueeze(0).to(device)
            hist_rewards = torch.FloatTensor(last_traj['rewards']).unsqueeze(0).unsqueeze(-1).to(device)
            hist_input = torch.cat([hist_states, hist_rewards], dim=-1)
            _, h = self.rnn(hist_input)
        
        actor_input = torch.cat([state, h.squeeze(0)], dim=-1)
        probs = self.actor(actor_input)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action, dist.log_prob(action)

    def update_episode_buffer(self, states, actions, rewards, steps):
        self.episode_buffer.append({
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'steps': steps
        })
        if len(self.episode_buffer) > 100:
            self.episode_buffer.pop(0)

    def clear_episode_buffer(self):
        self.episode_buffer = []
        print("Meta-episode buffer cleared.")

    def train(self):
        iteration_rewards = []
        smoothed_rewards = []
        iteration_cpu_utils = []
        smoothed_cpu_utils = []
        iteration_slo_preservations = []
        smoothed_slo_preservations = []

        for iteration in range(TOTAL_ITERATIONS):
            if iteration == TOTAL_ITERATIONS // 2:
                print('--- INJECTING ENVIRONMENTAL SHIFT (OOD) ---')
                self.env.is_ood = True
            print('********** Iteration %i ************' % iteration)
            
            memory_usage = python_process.memory_info()[0] / 2. ** 20
            cpu_util = python_process.cpu_percent(interval=None)/psutil.cpu_count()
            print('Memory use (MB):', memory_usage, 'CPU util (%):', cpu_util)

            all_states = []
            all_actions = []
            all_rewards = []
            all_log_probs = []
            all_cpu_utils_iter = []
            all_slo_preservations_iter = []

            for episode in range(EPISODES_PER_ITERATION):
                episode_rewards = []
                trajectory_state = []
                trajectory_action = []
                steps_per_ep = 0

                state = self.env.reset(self.function_name)[:NUM_STATES]
                for t in range(EPISODE_LENGTH):
                    # Online shift monitoring
                    if self.shift_detector:
                        self.shift_detector.add_state(state)
                        if self.skip_update:
                            is_shifted, kl_val = self.shift_detector.detect_shift()
                            if is_shifted:
                                print(f'--- DISTRIBUTION SHIFT DETECTED (KL={kl_val:.2f}) ---')
                                self.skip_update = False 
                                self.clear_episode_buffer()
                    
                    action_tensor, log_prob = self.calc_action(state)
                    action = action_tensor.item()

                    action_to_execute = {'vertical': 0, 'horizontal': 0, 'scale_to': -1}
                    if action == 1: action_to_execute['horizontal'] = HORIZONTAL_SCALING_STEP
                    elif action == 2: action_to_execute['horizontal'] = -HORIZONTAL_SCALING_STEP
                    elif action == 3: action_to_execute['vertical'] = VERTICAL_SCALING_STEP
                    elif action == 4: action_to_execute['vertical'] = -VERTICAL_SCALING_STEP

                    next_state, reward, done = self.env.step(self.function_name, action_to_execute)
                    next_state = next_state[:NUM_STATES]
                    steps_per_ep += 1

                    all_states.append(state)
                    episode_rewards.append(reward)
                    all_log_probs.append(log_prob)
                    all_actions.append(action)

                    trajectory_state.append(state)
                    trajectory_action.append(action_tensor)

                    all_cpu_utils_iter.append(next_state[0])
                    all_slo_preservations_iter.append(next_state[1])

                    if episode % 5 == 0 and iteration % 50 == 0:
                        print_step_info(t, state, action_to_execute, reward)

                    if done: break
                    state = next_state

                all_rewards.append(episode_rewards)
                self.update_episode_buffer(trajectory_state, trajectory_action, episode_rewards, steps_per_ep)

                # Recent rewards window for retraining logic
                self.recent_rewards.append(np.sum(episode_rewards))
                if len(self.recent_rewards) > MAX_NUM_REWARDS_TO_CHECK:
                    self.recent_rewards.pop(0)

                if self.skip_update:
                    avg_r = np.mean(self.recent_rewards)
                    std_r = np.std(self.recent_rewards)
                    if avg_r < REWARD_AVG_THRESHOLD or std_r >= REWARD_STD_THRESHOLD:
                        self.skip_update = False
                        print(f'Re-training enabled! avg={avg_r:.3f}, std={std_r:.3f}')
                else:
                    if len(self.recent_rewards) == MAX_NUM_REWARDS_TO_CHECK:
                        avg_r = np.mean(self.recent_rewards)
                        std_r = np.std(self.recent_rewards)
                        if avg_r >= REWARD_AVG_THRESHOLD and std_r < REWARD_STD_THRESHOLD:
                            self.skip_update = True
                            print(f'Training stable, serving policy. avg={avg_r:.3f}, std={std_r:.3f}')
                            if self.shift_detector: self.shift_detector.compute_baseline_stats()

            # End of Iteration Metrics
            iter_reward = np.mean([np.sum(r) for r in all_rewards])
            iteration_rewards.append(iter_reward)
            smoothed_rewards.append(np.mean(iteration_rewards[-10:]))
            iteration_cpu_utils.append(np.mean(all_cpu_utils_iter))
            smoothed_cpu_utils.append(np.mean(iteration_cpu_utils[-10:]))
            iteration_slo_preservations.append(np.mean(all_slo_preservations_iter))
            smoothed_slo_preservations.append(np.mean(iteration_slo_preservations[-10:]))

            print(f"Iteration {iteration}: Avg Reward {iter_reward:.3f} | Moving Avg {smoothed_rewards[-1]:.3f}")

            if self.skip_update:
                if iteration % 100 == 0: self.save_checkpoint(iteration)
                continue

            # PPO Update
            states_t = torch.FloatTensor(np.array(all_states)).to(device)
            actions_t = torch.IntTensor(all_actions).to(device)
            log_probs_t = torch.stack(all_log_probs).detach().to(device)
            returns_t = calc_gae(all_rewards).to(device)

            # Get embeddings for the whole batch
            h_list = []
            for i in range(len(all_states)):
                # Simplified: use last history for simplicity in batching, or compute per-step
                # For brevity in recovery, we'll re-use self.calc_action logic's last history per episode
                # In a real training, we'd want trajectory-specific embeddings.
                last_traj = self.episode_buffer[-1]
                hist_states = torch.FloatTensor(last_traj['states']).unsqueeze(0).to(device)
                hist_rewards = torch.FloatTensor(last_traj['rewards']).unsqueeze(0).unsqueeze(-1).to(device)
                hist_input = torch.cat([hist_states, hist_rewards], dim=-1)
                _, h = self.rnn(hist_input)
                h_list.append(h.squeeze(0))
            
            embeddings = torch.cat(h_list, dim=0)
            actor_critic_input = torch.cat([states_t, embeddings], dim=-1)

            for _ in range(SGD_EPOCHS):
                batch_size = states_t.size(0)
                for _ in range(batch_size // MINI_BATCH_SIZE):
                    ids = np.random.randint(0, batch_size, MINI_BATCH_SIZE)
                    
                    values = self.critic(actor_critic_input[ids]).squeeze()
                    probs = self.actor(actor_critic_input[ids])
                    dist = torch.distributions.Categorical(probs)
                    
                    new_log_probs = dist.log_prob(actions_t[ids])
                    entropy = dist.entropy().mean()
                    
                    advantage = (returns_t[ids] - values.detach())
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                    
                    ratio = (new_log_probs - log_probs_t[ids]).exp()
                    surr1 = ratio * advantage
                    surr2 = torch.clamp(ratio, 1-CLIP, 1+CLIP) * advantage
                    
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = F.mse_loss(values, returns_t[ids])
                    
                    loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

            if iteration % 100 == 0:
                self.save_checkpoint(iteration)

        # Final Cleanup & Save
        if SAVE_TO_FILE:
            for fname, data in [("ppo_smoothed_rewards.txt", smoothed_rewards), 
                               ("ppo_iteration_rewards.txt", iteration_rewards),
                               ("ppo_cpu_utils_all.txt", iteration_cpu_utils),
                               ("ppo_cpu_utils_smoothed.txt", smoothed_cpu_utils),
                               ("ppo_slo_preservation_all.txt", iteration_slo_preservations),
                               ("ppo_slo_preservation_smoothed.txt", smoothed_slo_preservations)]:
                with open(os.path.join(self.result_dir, fname), "w") as f:
                    for val in data: f.write(str(val) + "\n")
