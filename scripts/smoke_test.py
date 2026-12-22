import jax
import jax.numpy as jnp
import gymnasium as gym
import gym_pusht  # noqa: F401

print("JAX devices:", jax.devices())

@jax.jit
def step(x, w):
    return jnp.tanh(x @ w)

x = jnp.ones((4, 8))
w = jnp.ones((8, 2))
print("JIT output shape:", step(x, w).shape)

env = gym.make("gym_pusht/PushT-v0", obs_type="state")
obs, info = env.reset(seed=0)
print("PushT obs shape:", obs.shape, "| action space:", env.action_space)
env.close()
 