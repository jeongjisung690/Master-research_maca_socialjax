"""Independent local PPO updates, with FCGrad on policy surrogates only."""

from typing import NamedTuple

import distrax
from flax import struct
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

import socialjax
from algorithms.GradientIntegration.gradient.core import fairness, gae
from .model import ActorCritic, adjust_pair, local_predictions, tree_dot
from . import adaptive


@struct.dataclass
class Runner:
    agents: TrainState
    env_state: object
    observations: jax.Array
    rng: jax.Array
    episode_returns: jax.Array
    env_steps: jax.Array
    updates: jax.Array


class Batch(NamedTuple):
    observations: jax.Array
    actions: jax.Array
    log_probs: jax.Array
    values: jax.Array
    advantages: jax.Array
    targets: jax.Array
    gaps: jax.Array = None
    rho: jax.Array = None


def validate_config(config):
    if config.get('ENV_NAME') not in {'harvest_common_open', 'clean_up'}:
        raise ValueError('ENV_NAME must be harvest_common_open or clean_up')
    env = config['ENV_KWARGS']
    if not env.get('shared_rewards') or not env.get('cnn') or env.get('num_outer_steps', 1) != 1:
        raise ValueError('Use shared_rewards=true, cnn=true, num_outer_steps=1; rewards come from original_rewards')
    if config['ENV_NAME'] == 'clean_up' and env.get('observation_version') != 'corrected':
        raise ValueError('Clean Up requires observation_version=corrected')
    if config['ENV_NAME'] == 'harvest_common_open' and 'observation_version' in env:
        raise ValueError('Harvest does not accept observation_version')
    if config.get('PARAMETER_SHARING') is not False:
        raise ValueError('This trainer requires PARAMETER_SHARING=false')
    start = config.get('GRADIENT_START_ENV_STEPS', 0)
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError('GRADIENT_START_ENV_STEPS must be an integer >= 0')
    for key in ('NUM_ENVS', 'NUM_STEPS', 'TOTAL_TIMESTEPS', 'NUM_MINIBATCHES', 'UPDATE_EPOCHS',
                'INITIAL_STATE_COUNT', 'LOG_INTERVAL_UPDATES', 'CHECKPOINT_INTERVAL_STEPS', 'TEST_EPISODES'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('num_agents', 'num_inner_steps'):
        if isinstance(env.get(key), bool) or not isinstance(env.get(key), int) or env[key] < 1:
            raise ValueError(f'ENV_KWARGS.{key} must be a positive integer')
    size = config['NUM_ENVS']*config['NUM_STEPS']
    if size % config['NUM_MINIBATCHES'] or config['TOTAL_TIMESTEPS'] % size:
        raise ValueError('NUM_MINIBATCHES must divide each agent rollout; TOTAL_TIMESTEPS must divide into complete rollouts')
    if config.get('ACTOR_OBJECTIVE') not in {'fcgrad', 'weighted', 'collective', 'adaptive_revision'}:
        raise ValueError('ACTOR_OBJECTIVE must be fcgrad, weighted, collective or adaptive_revision')
    if config['ACTOR_OBJECTIVE'] == 'adaptive_revision':
        for key, sign in (('ADAPTIVE_REVISION_H_POSITIVE', 1), ('ADAPTIVE_REVISION_H_NEGATIVE', -1)):
            value = config.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not np.isfinite(value) or sign*value <= 0):
                raise ValueError(f'{key} must be finite and {"positive" if sign > 0 else "negative"}')
    if config.get('ADVANTAGE_NORMALIZATION') not in {'per_head', 'shared_scale', 'none'}:
        raise ValueError('ADVANTAGE_NORMALIZATION must be per_head, shared_scale or none')
    for key in ('LR', 'MAX_GRAD_NORM'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('ENT_COEF', 'VF_COEF'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    for key in ('BETA', 'GAMMA', 'GAE_LAMBDA', 'CLIP_EPS'):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{key} must be finite and in [0,1]')
    if config['CLIP_EPS'] == 0:
        raise ValueError('CLIP_EPS must be positive')


def normalize_advantages(advantages, mode):
    """One agent, [B,2]. Paper does not specify this implementation detail."""
    if mode == 'per_head':
        return (advantages-advantages.mean(axis=0))/(advantages.std(axis=0)+1e-8)
    if mode == 'shared_scale':
        return advantages/jnp.maximum(advantages.std(), 1e-8)
    return advantages


def update_agent(network, state, batch, priority, config, *, env_steps=0):
    """One optimizer, clipping norm and complete gradient tree per agent."""
    advantages = jax.lax.stop_gradient(normalize_advantages(
        batch.advantages, config['ADVANTAGE_NORMALIZATION']))

    def objectives(params):
        logits, _ = network.apply(params, batch.observations)
        policy = distrax.Categorical(logits=logits)
        ratio = jnp.exp(policy.log_prob(batch.actions)-batch.log_probs)
        return jnp.minimum(ratio[:, None]*advantages,
                           jnp.clip(ratio, 1-config['CLIP_EPS'], 1+config['CLIP_EPS'])[:, None]
                           *advantages).mean(axis=0)

    # Freeze this decision at rollout start for all agents/epochs/minibatches.
    started = jnp.asarray(env_steps >= config.get('GRADIENT_START_ENV_STEPS', 0))

    def standard_direction():
        jacobian = jax.jacrev(objectives)(state.params)
        individual, collective = (jax.tree_util.tree_map(lambda x: x[index], jacobian) for index in (0, 1))
        direction, metrics = adjust_pair(individual, collective, priority, config['BETA'])
        if config['ACTOR_OBJECTIVE'] in {'collective', 'adaptive_revision'}:
            direction = collective
        elif config['ACTOR_OBJECTIVE'] == 'weighted':
            direction = jax.tree_util.tree_map(
                lambda u, c: (1-config['BETA'])*u+config['BETA']*c, individual, collective)
        if config['ACTOR_OBJECTIVE'] == 'adaptive_revision':
            metrics.update(adaptive.empty_metrics())
        return individual, collective, direction, metrics

    if config['ACTOR_OBJECTIVE'] == 'adaptive_revision':
        if batch.gaps is None or batch.rho is None:
            raise ValueError('adaptive_revision requires rollout gaps and rho')
        individual, collective, direction, metrics = jax.lax.cond(
            started, lambda: adaptive.policy_direction(network, state.params, batch, advantages, config),
            standard_direction)
    else:
        individual, collective, direction, metrics = standard_direction()
    direction = jax.tree_util.tree_map(
        lambda adjusted, original: jnp.where(started, adjusted, original), direction, collective)

    def auxiliary_loss(params):
        logits, values = network.apply(params, batch.observations)
        policy = distrax.Categorical(logits=logits)
        clipped_values = batch.values+jnp.clip(values-batch.values, -config['CLIP_EPS'], config['CLIP_EPS'])
        errors = jnp.maximum((values-batch.targets)**2, (clipped_values-batch.targets)**2)
        value_losses = .5*errors.mean(axis=0)
        entropy = policy.entropy().mean()
        ratio = jnp.exp(policy.log_prob(batch.actions)-batch.log_probs)
        kl = (ratio-1-jnp.log(ratio)).mean()
        fraction = (jnp.abs(ratio-1) > config['CLIP_EPS']).mean()
        loss = config['VF_COEF']*value_losses.sum()-config['ENT_COEF']*entropy
        return loss, (value_losses, entropy, kl, fraction)

    (_, (value_losses, entropy, kl, clip_fraction)), auxiliary = jax.value_and_grad(
        auxiliary_loss, has_aux=True)(state.params)
    gradients = jax.tree_util.tree_map(lambda d, a: -d+a, direction, auxiliary)
    next_state = state.apply_gradients(grads=gradients)
    delta = jax.tree_util.tree_map(lambda new, old: new-old, next_state.params, state.params)
    metrics.update(
        gradient_adjustment_enabled=(started & (config['ACTOR_OBJECTIVE'] in
                                              {'fcgrad', 'adaptive_revision'})).astype(jnp.float32),
        gradient_individual_dot_direction=tree_dot(individual, direction),
        gradient_collective_dot_direction=tree_dot(collective, direction),
        min_individual_dot_direction=tree_dot(individual, direction),
        min_collective_dot_direction=tree_dot(collective, direction),
        actual_individual_dot_delta=tree_dot(individual, delta),
        actual_collective_dot_delta=tree_dot(collective, delta),
        actual_individual_negative_fraction=(tree_dot(individual, delta) < -1e-8).astype(jnp.float32),
        actual_collective_negative_fraction=(tree_dot(collective, delta) < -1e-8).astype(jnp.float32),
        individual_value_loss=value_losses[0], collective_value_loss=value_losses[1],
        entropy=entropy, approx_kl=kl, clip_frac=clip_fraction,
        priority_individual=priority[0], priority_collective=priority[1],
        individual_advantage_std=batch.advantages[:, 0].std(),
        collective_advantage_std=batch.advantages[:, 1].std(),
    )
    return next_state, metrics


def episode_metrics(returns, terminal):
    metrics = fairness(returns)
    count = terminal.sum()
    positive = terminal & ~metrics['all_zero']

    def average(values, mask):
        return jnp.where(mask.sum() > 0, jnp.where(mask, values, 0.).sum()/jnp.maximum(mask.sum(), 1), jnp.nan)

    return dict(
        personal_episode_count=count,
        personal_team_return=average(metrics['team_return'], terminal),
        personal_mean_return=average(returns.mean(axis=-1), terminal),
        personal_geometric_mean_return=average(jnp.where((returns > 0).all(axis=-1),
            jnp.exp(jnp.log(jnp.maximum(returns, 1e-12)).mean(axis=-1)), 0.), terminal),
        personal_min_return=average(metrics['min_return'], terminal),
        personal_jain_given_nonzero=average(metrics['jain'], positive),
        personal_gini_given_nonzero=average(metrics['gini'], positive),
        personal_all_zero_fraction=average(metrics['all_zero'].astype(jnp.float32), terminal),
        personal_any_zero_fraction=average((returns == 0).any(-1).astype(jnp.float32), terminal),
    )


def make_trainer(config):
    """Return independent initialization and one compiled rollout/PPO update."""
    validate_config(config)
    env = socialjax.make(config['ENV_NAME'], **config['ENV_KWARGS'])
    info_metrics = (('clean_action_info', 'cleaned_water') if config['ENV_NAME'] == 'clean_up'
                    else ('AppleCount_info',))
    network = ActorCritic(env.action_space().n)
    n, e, t = env.num_agents, config['NUM_ENVS'], config['NUM_STEPS']
    updates = config['TOTAL_TIMESTEPS']//(e*t)
    minibatches, epochs = config['NUM_MINIBATCHES'], config['UPDATE_EPOCHS']
    batch_size = e*t

    def learning_rate(count):
        fraction = jnp.maximum(0., 1-(count//(minibatches*epochs))/updates)
        return config['LR']*(fraction if config['ANNEAL_LR'] else 1.)

    tx = optax.chain(optax.clip_by_global_norm(config['MAX_GRAD_NORM']),
                     optax.adam(learning_rate, eps=1e-5))
    initial_obs, _ = jax.vmap(env.reset)(jax.random.split(
        jax.random.PRNGKey(config['INITIAL_STATE_SEED']), config['INITIAL_STATE_COUNT']))

    def initialize(key):
        key, policy_key, reset_key = jax.random.split(key, 3)
        observations, env_state = jax.vmap(env.reset)(jax.random.split(reset_key, e))

        def initialize_agent(agent_key):
            params = network.init(agent_key, observations[:1, 0])
            return TrainState.create(apply_fn=network.apply, params=params, tx=tx)

        agents = jax.vmap(initialize_agent)(jax.random.split(policy_key, n))
        return Runner(agents, env_state, observations, key, jnp.zeros((e, n)),
                      jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32))

    def update(runner):
        # Compare the two local value heads on the initial-state distribution,
        # once per rollout, frozen throughout all PPO epochs/minibatches.
        _, priority = local_predictions(network, runner.agents.params, initial_obs)
        priority = jax.lax.stop_gradient(priority.mean(axis=0))

        def step(carry, _):
            env_state, observations, key, prefix = carry
            key, action_key, step_key = jax.random.split(key, 3)
            logits, values = local_predictions(network, runner.agents.params, observations)
            if config['ACTOR_OBJECTIVE'] == 'adaptive_revision':
                gaps, rho = adaptive.total_reward_protection(
                    prefix, values[..., 0], config['ADAPTIVE_REVISION_H_POSITIVE'],
                    config['ADAPTIVE_REVISION_H_NEGATIVE'])
            else:
                gaps, rho = jnp.zeros_like(prefix), jnp.zeros_like(prefix)
            policy = distrax.Categorical(logits=logits)
            actions = policy.sample(seed=action_key)
            next_obs, next_env, _, done, info = jax.vmap(env.step)(
                jax.random.split(step_key, e), env_state, [actions[:, i] for i in range(n)])
            raw = info['original_rewards'].reshape((e, n)).astype(jnp.float32)
            collective = jnp.broadcast_to(raw.mean(axis=-1, keepdims=True), raw.shape)
            rewards = jnp.stack((raw, collective), axis=-1)
            terminal = done['__all__']
            returns = prefix+raw
            prefix = jnp.where(terminal[:, None], 0., returns)
            sample = (observations, actions, policy.log_prob(actions), values, rewards,
                      terminal, returns, {name: info[name].mean() for name in info_metrics}, gaps, rho)
            return (next_env, next_obs, key, prefix), sample

        (next_env, next_obs, key, prefix), samples = jax.lax.scan(
            step, (runner.env_state, runner.observations, runner.rng, runner.episode_returns), None, t)
        (observations, actions, log_probs, values, rewards, terminal, returns,
         environment_metrics, gaps, rho) = samples
        _, last_values = local_predictions(network, runner.agents.params, next_obs)
        done = jnp.broadcast_to(terminal[..., None], (t, e, n)).reshape((t, e*n))
        advantages, targets = gae(rewards.reshape((t,e*n,2)), values.reshape((t,e*n,2)),
                                  done, last_values.reshape((e*n,2)), config['GAMMA'], config['GAE_LAMBDA'])

        def agent_major(array):
            return jnp.moveaxis(array, 2, 0).reshape((n, batch_size, *array.shape[3:]))

        batch = Batch(*(agent_major(x) for x in (observations, actions, log_probs, values,
                         advantages.reshape((t,e,n,2)), targets.reshape((t,e,n,2)), gaps, rho)))
        batch = jax.lax.stop_gradient(batch)

        def epoch(carry, _):
            states, key = carry
            key, shuffle_key = jax.random.split(key)
            # Each agent independently shuffles only its own trajectories.
            indices = jax.vmap(lambda k: jax.random.permutation(k, batch_size))(
                jax.random.split(shuffle_key, n)).reshape((n, minibatches, -1)).swapaxes(0,1)

            def minibatch(states, indices):
                selected = jax.tree_util.tree_map(
                    lambda x: jax.vmap(lambda a, i: a[i])(x, indices), batch)
                return jax.vmap(lambda s, b, p: update_agent(
                    network, s, b, p, config, env_steps=runner.env_steps))(
                    states, selected, priority)

            states, metrics = jax.lax.scan(minibatch, states, indices)
            return (states, key), metrics

        (agents, key), diagnostics = jax.lax.scan(epoch, (runner.agents, key), None, epochs)
        metrics = {name: value.min() if name.startswith(('min_', 'gradient_min_')) else value.mean()
                   for name,value in diagnostics.items()}
        if config['ACTOR_OBJECTIVE'] == 'adaptive_revision':
            metrics.update(score_gap_mean=gaps.mean(), score_rho_mean=rho.mean(),
                           score_negative_rho_fraction=(rho < 0).mean())
        metrics.update(episode_metrics(returns, terminal))
        metrics.update(jax.tree_util.tree_map(jnp.mean, environment_metrics))
        metrics.update(
            env_step=runner.env_steps+e*t, rollout_start_env_step=runner.env_steps,
            update_steps=runner.updates+1, actor_learning_rate=learning_rate(runner.agents.step[0]),
            collective_reward_mean=rewards[..., 1].mean(),
            original_rewards=rewards[..., 0].mean(),
        )
        return Runner(agents, next_env, next_obs, key, prefix,
                       runner.env_steps+e*t, runner.updates+1), metrics

    return network, jax.jit(initialize), jax.jit(update)
