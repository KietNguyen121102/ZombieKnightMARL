
from __future__ import annotations

import glob
import os
import time

import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.ppo import CnnPolicy, MlpPolicy
from gymnasium import spaces
import gymnasium as gym
from stable_baselines3.common.buffers import RolloutBuffer
import numpy as np
import torch as th

from pettingzoo.butterfly import knights_archers_zombies_v10

env_fn = knights_archers_zombies_v10

def train_multi_policy(env_fn, steps: int = 10000, seed: int | None = 0, **env_kwargs):
    env = env_fn.env(**env_kwargs)

    agent_types = {}
    for agent in env.possible_agents:
        if 'knight' in agent:
            agent_types[agent] = 'knight'
        elif 'archer' in agent:
            agent_types[agent] = 'archer'
    
    models = {}
    policy_class = MlpPolicy

    sample_knight = [a for a in env.possible_agents if 'knight' in a][0]
    sample_archer = [a for a in env.possible_agents if 'archer' in a][0]

    class DummyEnv(gym.Env):
        def __init__(self,observation_space,action_space):
            self.observation_space = observation_space
            self.action_space = action_space
        
        def reset(self, seed=None):
            return self.observation_space.sample(), {}
        
        def step(self, action):
            return self.observation_space.sample(), 0.0, False, False, {}
    

    knight_env = DummyEnv(env.observation_space(sample_knight), env.action_space(sample_knight))
    archer_env = DummyEnv(env.observation_space(sample_archer), env.action_space(sample_archer))

    # Create two separate PPO models
    models["knight"] = PPO(
        policy_class,
        knight_env,
        verbose=1,
        batch_size=256,
        n_steps=2048,
    )
    
    models["archer"] = PPO(
        policy_class,
        archer_env,
        verbose=1,
        batch_size=256,
        n_steps=2048,
    )

    train_multi_agent_loop(env, models, agent_types, total_timesteps=steps)

    # Save both models
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    for agent_type, model in models.items():
        model.save(f"{env.unwrapped.metadata.get('name')}_{agent_type}_{timestamp}")
    
    env.close()
    return models

def train_multi_agent_loop(env, models, agent_types, total_timesteps):
    """
    Custom training loop for multiple independent policies.
    Knight model controls all knights, Archer model controls all archers.
    """
    from stable_baselines3.common.logger import configure
    
    # Set up loggers and initialize training for each model
    for agent_type, model in models.items():
        logger = configure(f"./logs/{agent_type}", ["stdout", "csv"])
        model.set_logger(logger)
        # Initialize training - this creates model.rollout_buffer
        model._setup_learn(total_timesteps, reset_num_timesteps=True)
    
    timesteps = 0
    episodes = 0
    
    # Track last obs and episode starts for computing advantages
    last_obs = {agent_type: None for agent_type in models.keys()}
    last_episode_starts = {agent_type: np.ones((1,), dtype=bool) for agent_type in models.keys()}
    
    while timesteps < total_timesteps:
        # Reset environment
        env.reset()
        
        for agent in env.agent_iter():
            obs, reward, termination, truncation, info = env.last()
            done = termination or truncation
            
            # If agent is dead, action must be None
            if done:
                action = None
            else:
                agent_type = agent_types[agent]
                model = models[agent_type]
                buffer = model.rollout_buffer  # Use model's internal buffer
                
                # Get action, value, and log_prob from the policy
                with th.no_grad():
                    obs_tensor = th.as_tensor(obs).float().to(model.device).unsqueeze(0)
                    actions, values, log_probs = model.policy(obs_tensor)
                    action = actions.cpu().numpy()[0]
                
                # Store in buffer if not full
                if not buffer.full:
                    buffer.add(
                        obs=obs,
                        action=action,
                        reward=np.array([reward]),
                        episode_start=last_episode_starts[agent_type],
                        value=values.flatten(),
                        log_prob=log_probs.flatten()
                    )
                    last_obs[agent_type] = obs
                    last_episode_starts[agent_type][0] = done
            
            env.step(action)
            timesteps += 1
            
            # Train when buffer is full
            for agent_type, model in models.items():
                buffer = model.rollout_buffer
                if buffer.full:
                    print(f"\n[Timestep {timesteps}] Training {agent_type} model...")
                    
                    # Compute value for the last observation
                    with th.no_grad():
                        if last_obs[agent_type] is not None:
                            obs_tensor = th.as_tensor(last_obs[agent_type]).float().to(model.device).unsqueeze(0)
                            _, last_values, _ = model.policy(obs_tensor)
                            last_values = last_values.flatten()
                        else:
                            last_values = th.zeros(1, device=model.device)
                    
                    # Compute returns and advantages
                    buffer.compute_returns_and_advantage(
                        last_values=last_values,
                        dones=last_episode_starts[agent_type]
                    )
                    
                    # Perform training update using model's train method
                    model.train()
                    
                    # Reset buffer for next rollout
                    buffer.reset()
                    last_episode_starts[agent_type][0] = True
            
            if timesteps >= total_timesteps:
                break
        
        episodes += 1
        if episodes % 10 == 0:
            print(f"Episode {episodes} completed. Total timesteps: {timesteps}")


def eval(env_fn, num_games: int = 100, render_mode: str | None = None, **env_kwargs):
    # Evaluate trained multi-agent policies (separate knight and archer models)
    env = env_fn.env(render_mode=render_mode, **env_kwargs)

    # Pre-process using SuperSuit
    visual_observation = not env.unwrapped.vector_state
    if visual_observation:
        # If the observation space is visual, reduce the color channels, resize from 512px to 84px, and apply frame stacking
        env = ss.color_reduction_v0(env, mode="B")
        env = ss.resize_v1(env, x_size=84, y_size=84)
        env = ss.frame_stack_v1(env, 3)

    print(
        f"\nStarting evaluation on {str(env.metadata['name'])} (num_games={num_games}, render_mode={render_mode})"
    )

    # Load knight model
    try:
        knight_policy = max(
            glob.glob(f"{env.metadata['name']}_knight_*.zip"), key=os.path.getctime
        )
    except ValueError:
        print("Knight policy not found.")
        exit(0)

    # Load archer model
    try:
        archer_policy = max(
            glob.glob(f"{env.metadata['name']}_archer_*.zip"), key=os.path.getctime
        )
    except ValueError:
        print("Archer policy not found.")
        exit(0)

    knight_model = PPO.load(knight_policy)
    archer_model = PPO.load(archer_policy)

    # Map agents to their models
    agent_types = {}
    models = {}
    for agent in env.possible_agents:
        if 'knight' in agent:
            agent_types[agent] = 'knight'
        elif 'archer' in agent:
            agent_types[agent] = 'archer'
    
    models['knight'] = knight_model
    models['archer'] = archer_model

    rewards = {agent: 0 for agent in env.possible_agents}

    for i in range(num_games):
        env.reset(seed=i)
        env.action_space(env.possible_agents[0]).seed(i)
        for agent in env.agent_iter():
            
            obs, reward, termination, truncation, info = env.last()

            for a in env.agents:
                rewards[a] += env.rewards[a]

            if termination or truncation:
                break
            else:
                # Get action from appropriate model based on agent type
                agent_type = agent_types[agent]
                model = models[agent_type]
                act = model.predict(obs, deterministic=True)[0]
            env.step(act)
    env.close()

    avg_reward = sum(rewards.values()) / len(rewards.values())
    avg_reward_per_agent = {
        agent: rewards[agent] / num_games for agent in env.possible_agents
    }
    print(f"Avg reward: {avg_reward}")
    print("Avg reward per agent, per game: ", avg_reward_per_agent)
    print("Full rewards: ", rewards)
    return avg_reward

# Update the main block
if __name__ == "__main__":
    env_kwargs = dict(max_cycles=1000, max_zombies=4, vector_state=True)
    
    # Training
    train_multi_policy(env_fn, steps=100000, seed=0, **env_kwargs)
    
    # Evaluation
    eval(env_fn, num_games=20, render_mode=None, **env_kwargs)