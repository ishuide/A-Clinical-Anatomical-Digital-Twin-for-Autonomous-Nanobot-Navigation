from nanobot_env import NanobotEnv
from rl_agent import QLearningAgent
import numpy as np
import os
import sys

def train(episodes=500):
    try:
        env = NanobotEnv()
        agent = QLearningAgent(epsilon=0.2)
        
        print(f"Starting training for {episodes} episodes...")
        
        for ep in range(episodes):
            state = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                agent.update(state, action, reward, next_state)
                
                state = next_state
                total_reward += reward
                
            if (ep + 1) % 50 == 0:
                print(f"Episode {ep+1}: Total Reward = {total_reward}, Energy Left = {env.energy:.1f}")
                
        agent.save_q_table("nanobot_qtable.json")
        print("Training complete. Q-table saved.")
    except Exception:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train()
