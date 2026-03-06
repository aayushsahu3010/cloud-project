import pandas as pd
import random
from util import *


UNSTABLE_WAITING_TIME_UPPER = 900000  # timeout value in serverless platforms, i.e., 15min
UNSTABLE_WAITING_TIME_LOWER = 60000
DEFAULT_MEMORY_LIMIT = 128
ILLEGAL_PENALTY = 100
DEFAULT_NUM_CORES_PER_SERVER = 8
SLO_LATENCY = 9000.0
DATA_PATH = 'tabular_data_single_rl.csv'


class Env: # Unified class name used in meta_ppo.py
    # initial states
    initial_arrival_rate = 6.0
    initial_memory_limit = 128
    initial_cpu_shares = 1024
    initial_cpu_shares_others = 0

    # registered functions
    functions = []

    # tabular data
    table = {}

    # static
    num_cores_per_server = DEFAULT_NUM_CORES_PER_SERVER

    last_action = {
        'vertical': 0,
        'horizontal': 0
    }
    last_reward = 0

    def __init__(self, function_name='sample_function'):
        # add one example function
        self.original_service_rate = 1.5
        self.original_cpu_util = 0.6
        self.slo_latency = SLO_LATENCY
        self.functions.append(function_name)
        self.arrival_rate = self.initial_arrival_rate
        self.cpu_shares_others = self.initial_cpu_shares_others
        self.cpu_shares_per_container = self.initial_cpu_shares
        self.num_containers = 0
        self.is_ood = False
        self.load_data()

    # load all data from traces
    def load_data(self):
        df = pd.read_csv(DATA_PATH)
        for index, row in df.iterrows():
            tabular_item = {
                'avg_cpu_util': row['avg_cpu_util'],
                'slo_preservation': row['slo_preservation'],
                'total_cpu_shares': row['total_cpu_shares'],
                'cpu_shares_others': row['cpu_shares_others'],
                'latency': row['latency']
            }
            key = (row['num_containers'], row['arrival_rate'])
            self.table[key] = tabular_item

    # list all registered functions
    def get_functions(self):
        return self.functions

    # return the states
    # [cpu util percentage, slo preservation percentage, cpu.shares, cpu.shares (others), # of containers, arrival rate]
    def get_rl_states(self, num_containers, arrival_rate):
        if num_containers > MAX_NUM_CONTAINERS:
            # clip to max
            num_containers = MAX_NUM_CONTAINERS
        
        # arrival_rate might be shifted
        if arrival_rate > 9.0:
            arrival_rate = 9.0 # Clip to max available in trace
            
        key = (int(num_containers), int(arrival_rate))
        if key not in self.table:
            # Fallback to nearest available or default
            return [0.5, 0.5, 0.5, 0.5, num_containers/20.0, arrival_rate/10.0, 1000.0]
            
        value = self.table[key]
        return [value['avg_cpu_util'], value['slo_preservation'], value['total_cpu_shares']/20480.0,
                value['cpu_shares_others']/92160.0, num_containers/20.0, arrival_rate/10.0, value['latency']]

    # reset the environment by re-initializing all states
    def reset(self, function_name):
        self.arrival_rate = self.initial_arrival_rate
        self.num_containers = 10 # Start with a reasonable amount
        self.is_ood = False
        return self.get_rl_states(self.num_containers, self.arrival_rate)

    # step function to update the environment
    def step(self, function_name, action):
        # Apply OOD shift if triggered
        if self.is_ood:
            self.arrival_rate = 9.0 # Maximum stress
        
        # perform the action
        if action['vertical'] != 0:
            self.cpu_shares_per_container += action['vertical']
        elif action['horizontal'] != 0:
            self.num_containers += action['horizontal']
        
        # Clip
        self.num_containers = max(1, min(MAX_NUM_CONTAINERS, self.num_containers))
        
        state = self.get_rl_states(self.num_containers, self.arrival_rate)
        reward = convert_state_action_to_reward(state, action, self.last_action, self.arrival_rate)
        
        self.last_reward = reward
        self.last_action = action
        done = False
        return state, reward, done
