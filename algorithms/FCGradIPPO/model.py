"""One independent local actor and two local values per agent."""

import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import jax
import jax.numpy as jnp
import numpy as np


class ActorCritic(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, observations):
        x = observations.astype(jnp.float32)
        for index, kernel in enumerate(((5, 5), (3, 3), (3, 3))):
            x = nn.relu(nn.Conv(32, kernel, name=f'conv_{index}',
                               kernel_init=orthogonal(np.sqrt(2)),
                               bias_init=constant(0.))(x))
        x = x.reshape((x.shape[0], -1))
        embedding = nn.relu(nn.Dense(64, name='encoder',
                                     kernel_init=orthogonal(np.sqrt(2)),
                                     bias_init=constant(0.))(x))
        actor = nn.relu(nn.Dense(64, name='actor_hidden',
                                 kernel_init=orthogonal(np.sqrt(2)),
                                 bias_init=constant(0.))(embedding))
        logits = nn.Dense(self.action_dim, name='actor', kernel_init=orthogonal(.01),
                          bias_init=constant(0.))(actor)
        values = []
        for name in ('individual', 'collective'):
            hidden = nn.relu(nn.Dense(64, name=f'{name}_hidden',
                                      kernel_init=orthogonal(np.sqrt(2)),
                                      bias_init=constant(0.))(embedding))
            values.append(nn.Dense(1, name=f'{name}_value', kernel_init=orthogonal(1.),
                                   bias_init=constant(0.))(hidden)[..., 0])
        return logits, jnp.stack(values, axis=-1)


def local_predictions(network, params, observations):
    """[E,N,H,W,C] -> logits [E,N,A], values [E,N,2]."""
    return jax.vmap(network.apply, in_axes=(0, 1), out_axes=(1, 1))(params, observations)


def tree_dot(left, right):
    return sum(jnp.vdot(a, b).real for a, b in zip(
        jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)))


def adjust_pair(individual, collective, values, beta, epsilon=1e-12):
    """Algorithm 1, applied to one agent's entire policy-gradient tree.

    values[0:2] are that agent's own initial-distribution estimates of
    V_ind and V_col. No other agent's gradients or value estimates enter.
    """
    dot = tree_dot(individual, collective)
    ind_norm2 = tree_dot(individual, individual)
    col_norm2 = tree_dot(collective, collective)
    conflict = dot < 0
    low = values[0] <= values[1]

    def adjust(u, c):
        projected = jnp.where(low, u-dot/jnp.maximum(col_norm2, epsilon)*c,
                              c-dot/jnp.maximum(ind_norm2, epsilon)*u)
        return jnp.where(conflict, projected, (1-beta)*u+beta*c)

    direction = jax.tree_util.tree_map(adjust, individual, collective)
    return direction, {
        'gradient_conflict_fraction': conflict.astype(jnp.float32),
        'gradient_individual_priority_fraction': (conflict & low).astype(jnp.float32),
        'gradient_collective_priority_fraction': (conflict & ~low).astype(jnp.float32),
        'gradient_individual_norm': jnp.sqrt(ind_norm2),
        'gradient_collective_norm': jnp.sqrt(col_norm2),
    }
