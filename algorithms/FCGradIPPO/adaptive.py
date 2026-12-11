"""Revised signed protection, pooling cohorts within one independent agent."""

import distrax
import jax
import jax.numpy as jnp

from algorithms.GradientIntegration.gradient.adaptive_revision import (
    grouped_adaptive_revision, total_reward_protection,
)
from .model import tree_dot


def empty_metrics():
    return {name: jnp.array(0., jnp.float32) for name in (
        'gradient_rho_mean', 'gradient_beta_mean', 'gradient_negative_rho_fraction',
        'gradient_collective_only_fraction', 'gradient_active_groups',
        'gradient_local_violation_fraction', 'gradient_agent_violation_fraction',
        'gradient_min_local_margin', 'gradient_min_agent_margin',
    )}


def policy_direction(network, params, batch, advantages, config):
    """Normalize before partitioning; freeze sample gaps/rho across PPO epochs.

    The solver receives a singleton agent axis. Only this agent's two cohorts
    are pooled; no other agent's gradients or optimizer state enter the update.
    """
    mask = jax.lax.stop_gradient(jnp.stack((batch.gaps > 0, batch.gaps <= 0)))
    counts = mask.sum(axis=-1)
    active = counts > 0
    weights = counts / counts.sum()

    def objectives(p):
        logits, _ = network.apply(p, batch.observations)
        ratio = jnp.exp(distrax.Categorical(logits=logits).log_prob(batch.actions)-batch.log_probs)
        surrogate = jnp.minimum(ratio[:, None]*advantages,
                               jnp.clip(ratio, 1-config['CLIP_EPS'], 1+config['CLIP_EPS'])[:, None]
                               *advantages)
        return (mask.astype(surrogate.dtype) @ surrogate) / jnp.maximum(counts[:, None], 1)

    jacobian = jax.jacrev(objectives)(params)
    individual, collective = (jax.tree_util.tree_map(lambda x: x[None, :, index], jacobian)
                              for index in (0, 1))
    rho = (mask * batch.rho).sum(axis=-1) / jnp.maximum(counts, 1)
    direction, diagnostics = grouped_adaptive_revision(
        individual, collective, counts[None], rho[None])

    def pool(tree):
        return jax.tree_util.tree_map(
            lambda x: jnp.tensordot(weights, x[0], axes=1), tree)

    def average(x):
        return jnp.where(active, x, 0.).sum() / jnp.maximum(active.sum(), 1)

    # Use the same whole-tree dot product as the solver, over each cohort.
    dots = jax.vmap(lambda u, c: tree_dot(u, c))(
        jax.tree_util.tree_map(lambda x: x[0], individual),
        jax.tree_util.tree_map(lambda x: x[0], collective))
    norms = lambda tree: jax.vmap(lambda x: jnp.sqrt(tree_dot(x, x)))(
        jax.tree_util.tree_map(lambda x: x[0], tree))
    metrics = dict(
        gradient_conflict_fraction=(weights*(dots < 0)).sum(),
        gradient_individual_priority_fraction=weights[0]*(dots[0] < 0),
        gradient_collective_priority_fraction=weights[1]*(dots[1] < 0),
        gradient_individual_norm=(weights*norms(individual)).sum(),
        gradient_collective_norm=(weights*norms(collective)).sum(),
        gradient_rho_mean=average(rho),
        gradient_beta_mean=average(diagnostics['beta'][0]),
        gradient_negative_rho_fraction=average(rho < 0),
        gradient_collective_only_fraction=(weights*(diagnostics['beta'][0] == 1)).sum(),
        gradient_active_groups=active.sum().astype(jnp.float32),
        gradient_local_violation_fraction=average(diagnostics['local_violation'][0]),
        gradient_agent_violation_fraction=average(diagnostics['shared_violation'][0]),
        gradient_min_local_margin=diagnostics['min_local_margin'],
        gradient_min_agent_margin=diagnostics['min_shared_margin'],
    )
    return pool(individual), pool(collective), direction, metrics
