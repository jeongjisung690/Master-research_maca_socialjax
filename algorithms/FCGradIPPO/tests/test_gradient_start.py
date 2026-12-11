"""Delay policy adjustment while keeping local critics and optimizer state live."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import distrax
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .. import train
from ..trainer import Batch, Runner, make_trainer, update_agent, validate_config
from .test_ippo import config, equal_tree, ToyNetwork


class GradientStartTests(unittest.TestCase):
    def test_invalid_start_rejected_and_missing_start_defaults_to_zero(self):
        for value in (-1, True, 3.5, float('nan'), None):
            cfg = config()
            cfg['GRADIENT_START_ENV_STEPS'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'GRADIENT_START_ENV_STEPS'):
                validate_config(cfg)
        cfg = config()
        del cfg['GRADIENT_START_ENV_STEPS']
        validate_config(cfg)

    def test_before_boundary_matches_collective_and_at_boundary_matches_immediate(self):
        network = ToyNetwork()
        params = {'policy': jnp.array([[.1, -.2], [.3, .1]]),
                  'values': jnp.array([[.2, .1], [-.1, .4]])}
        state = TrainState.create(apply_fn=network.apply, params=params,
                                  tx=optax.chain(optax.clip_by_global_norm(.5), optax.adam(.01)))
        obs = jnp.array([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]])
        actions = jnp.array([0, 1, 0, 1])
        logits, values = network.apply(params, obs)
        advantages = jnp.array([[1., -1.], [-1., 1.], [2., 1.], [0., -2.]])
        batch = Batch(obs, actions, distrax.Categorical(logits=logits).log_prob(actions),
                      values, advantages, values+advantages,
                      jnp.array([-1., 1., 0., 2.]), jnp.array([-.5, .6, 0., .8]))
        priority = jnp.array([0., 1.])
        collective_cfg = config()
        collective_cfg['ACTOR_OBJECTIVE'] = 'collective'
        collective, collective_stats = update_agent(network, state, batch, priority, collective_cfg)
        for objective in ('fcgrad', 'weighted', 'collective', 'adaptive_revision'):
            cfg = config()
            cfg['ACTOR_OBJECTIVE'] = objective
            cfg.update(ADAPTIVE_REVISION_H_POSITIVE=35, ADAPTIVE_REVISION_H_NEGATIVE=-5)
            immediate, immediate_stats = update_agent(network, state, batch, priority, cfg)
            legacy = dict(cfg)
            del legacy['GRADIENT_START_ENV_STEPS']
            equal_tree(self, update_agent(network, state, batch, priority, legacy)[0], immediate)
            cfg['GRADIENT_START_ENV_STEPS'] = 8
            update = jax.jit(lambda step: update_agent(
                network, state, batch, priority, cfg, env_steps=step))
            for step in (0, 7, 8, 12):
                with self.subTest(objective=objective, step=step):
                    actual, stats = update(jnp.array(step))
                    expected, expected_stats = ((collective, collective_stats) if step < 8
                                                else (immediate, immediate_stats))
                    equal_tree(self, actual, expected)
                    for name in ('gradient_collective_dot_direction', 'gradient_individual_dot_direction',
                                 'individual_value_loss', 'collective_value_loss'):
                        np.testing.assert_allclose(stats[name], expected_stats[name], rtol=2e-6, atol=1e-7)
                    self.assertEqual(float(stats['gradient_adjustment_enabled']),
                                     float(step >= 8 and objective in {'fcgrad', 'adaptive_revision'}))
                    self.assertEqual(int(actual.step), 1)
                    self.assertGreater(float(stats['individual_value_loss']), 0.)

    def test_nonaligned_start_preserves_collective_state_and_resumes_across_boundary(self):
        cfg = config()
        cfg['GRADIENT_START_ENV_STEPS'] = 9
        _, initialize, update = make_trainer(cfg)
        initial = initialize(jax.random.PRNGKey(31))
        baseline_cfg = dict(cfg, ACTOR_OBJECTIVE='collective')
        _, baseline_initialize, baseline_update = make_trainer(baseline_cfg)
        baseline = baseline_initialize(jax.random.PRNGKey(31))
        runner = initial
        history = []
        with TemporaryDirectory() as directory:
            for index in range(3):
                runner, metrics = update(runner)
                baseline, _ = baseline_update(baseline)
                history.append(metrics)
                if index < 2:
                    # Includes all critic params, Adam moments, RNG and environment state.
                    equal_tree(self, runner, baseline)
                if index == 1:
                    path = Path(directory)/'before_start.pkl'
                    train.save_checkpoint(path, runner, cfg)
                    restored = train.restore_checkpoint(path, initial, cfg)
                    replay, replay_metrics = update(restored)
            equal_tree(self, runner, replay)
            equal_tree(self, metrics, replay_metrics)
        np.testing.assert_array_equal([m['rollout_start_env_step'] for m in history], [0, 8, 16])
        np.testing.assert_array_equal([m['gradient_adjustment_enabled'] for m in history], [0, 0, 1])
        np.testing.assert_array_equal(runner.agents.step, np.full(7, 12))
        difference = sum(float(jnp.sum((a-b)**2)) for a, b in zip(
            jax.tree_util.tree_leaves(runner.agents.params),
            jax.tree_util.tree_leaves(baseline.agents.params)))
        self.assertGreater(difference, 1e-12)

    def test_old_checkpoints_default_to_zero_and_changed_schedule_is_rejected(self):
        cfg = config()
        legacy = dict(cfg)
        del legacy['GRADIENT_START_ENV_STEPS']
        network = ToyNetwork()
        agents = TrainState.create(apply_fn=network.apply, params={'w': jnp.zeros(1)}, tx=optax.adam(.01))
        runner = Runner(agents, {}, jnp.zeros(1), jax.random.PRNGKey(0),
                        jnp.zeros(1), jnp.array(0), jnp.array(0))
        with TemporaryDirectory() as directory:
            path = Path(directory)/'state.pkl'
            train.save_checkpoint(path, runner, legacy)
            equal_tree(self, runner, train.restore_checkpoint(path, runner, cfg))
            train.save_checkpoint(path, runner, cfg)
            equal_tree(self, runner, train.restore_checkpoint(path, runner, legacy))
            for start in (1, 9):
                with self.subTest(start=start), self.assertRaisesRegex(ValueError, 'GRADIENT_START_ENV_STEPS'):
                    train.restore_checkpoint(path, runner, dict(cfg, GRADIENT_START_ENV_STEPS=start))

    def test_log_interval_does_not_hide_last_collective_and_first_adjusted_rollouts(self):
        cfg = config()
        cfg.update(TOTAL_TIMESTEPS=64, LOG_INTERVAL_UPDATES=100,
                   GRADIENT_START_ENV_STEPS=9, WANDB_MODE='online', RUN_FINAL_EVALUATION=False)

        def runner(step):
            return SimpleNamespace(env_steps=step*8, updates=step,
                                   agents=SimpleNamespace(params={'w': np.zeros(1)}))

        def update(state):
            return runner(state.updates+1), dict(
                env_step=state.env_steps+8, update_steps=state.updates+1,
                gradient_adjustment_enabled=float(state.env_steps >= 9))

        with TemporaryDirectory() as directory:
            cfg['OUTPUT_DIR'] = str(Path(directory)/'run')
            with patch.object(train, 'make_trainer', return_value=(None, lambda key: runner(0), update)), \
                 patch.object(train.jax, 'block_until_ready'), patch.object(train, 'save_checkpoint'), \
                 patch.object(train.wandb, 'init'), patch.object(train.wandb, 'finish'), \
                 patch.object(train.wandb, 'log') as log:
                output = train.run(cfg)
            rows = [json.loads(line) for line in (output/'training.jsonl').read_text().splitlines()]
        self.assertEqual([row['update_steps'] for row in rows], [1, 2, 3, 8])
        self.assertEqual([row['gradient_adjustment_enabled'] for row in rows], [0, 0, 1, 1])
        self.assertEqual([call.kwargs['step'] for call in log.call_args_list], [8, 16, 24, 64])


if __name__ == '__main__':
    unittest.main()
