import numpy as np
import random
import json

class QLearningAgent:
    def __init__(self, actions=range(5), learning_rate=0.1, discount_factor=0.9, epsilon=0.1):
        self.actions = list(actions)
        self.eta = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.q_table = {} # (state_str) -> [q_values for each action]

    def _get_q_values(self, state):
        state_str = str(state)
        if state_str not in self.q_table:
            self.q_table[state_str] = [0.0] * len(self.actions)
        return self.q_table[state_str]

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        
        q_values = self._get_q_values(state)
        return np.argmax(q_values)

    def update(self, state, action, reward, next_state):
        """
        Q(s, a) <- Q(s, a) + eta * [r + gamma * max(Q(s', a')) - Q(s, a)]
        """
        q_values = self._get_q_values(state)
        next_q_values = self._get_q_values(next_state)
        
        best_next_q = max(next_q_values)
        
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - q_values[action]
        
        q_values[action] += self.eta * td_error

    def save_q_table(self, filepath):
        with open(filepath, 'w') as f:
            json.dump(self.q_table, f)

    def load_q_table(self, filepath):
        with open(filepath, 'r') as f:
            self.q_table = json.load(f)
