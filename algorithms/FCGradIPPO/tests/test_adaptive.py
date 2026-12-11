import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import distrax
from flax.training.train_state import TrainState
from hydra import compose, initialize_config_dir
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import optax

from .. import adaptive
from ..evaluate import evaluate
from ..train import restore_checkpoint, save_checkpoint
from ..trainer import Batch, make_trainer, normalize_advantages, update_agent, validate_config
from .test_ippo import config, equal_tree, ToyNetwork


def preset(name):
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1]/'config'),
                               version_base=None):
        return OmegaConf.to_container(compose(config_name=name), resolve=True)


class AdaptiveTests(unittest.TestCase):
    def test_presets_and_parameter_validation(self):
        for scenario, widths in [('harvest', (35, -5)), ('cleanup', (200, -20))]:
            for suffix in ('', '_short_rollout'):
                cfg = preset(f'{scenario}_adaptive{suffix}')
                validate_config(cfg)
                self.assertEqual(cfg['ACTOR_OBJECTIVE'], 'adaptive_revision')
                self.assertEqual((cfg['ADAPTIVE_REVISION_H_POSITIVE'],
                                  cfg['ADAPTIVE_REVISION_H_NEGATIVE']), widths)
                self.assertIn('adaptive_revision', cfg['OUTPUT_DIR'])
                self.assertEqual(cfg['GRADIENT_START_ENV_STEPS'], 10_000_000)
        for key, bad in [('ADAPTIVE_REVISION_H_POSITIVE', (None, 0, -1, True, float('nan'))),
                         ('ADAPTIVE_REVISION_H_NEGATIVE', (None, 0, 1, False, float('inf')))]:
            for value in bad:
                cfg = preset('harvest_adaptive')
                cfg[key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    validate_config(cfg)

    def test_conditional_gradients_and_mixing_match_numpy_without_cross_agent_pooling(self):
        cfg = dict(config(), ACTOR_OBJECTIVE='adaptive_revision',
                   ADAPTIVE_REVISION_H_POSITIVE=35, ADAPTIVE_REVISION_H_NEGATIVE=-5)
        network = ToyNetwork()
        rng = np.random.default_rng(31)
        observations = rng.normal(size=(12, 2)).astype(np.float32)
        params = {'policy': jnp.array([[.1, -.2], [.3, .1]]),
                  'values': jnp.array([[.2, .1], [-.1, .4]])}
        actions = jnp.array([0, 1]*6)
        logits, values = network.apply(params, observations)
        batch = Batch(jnp.array(observations), actions,
                      distrax.Categorical(logits=logits).log_prob(actions), values,
                      jnp.array(rng.normal(size=(12, 2)), dtype=jnp.float32), values+1,
                      jnp.array([1., -1., 0.]*4), jnp.array([.8, -.5, 0.]*4))
        advantages = normalize_advantages(batch.advantages, cfg['ADVANTAGE_NORMALIZATION'])
        actual_u, actual_c, direction, stats = jax.jit(
            lambda p, b: adaptive.policy_direction(network, p, b,
                normalize_advantages(b.advantages, cfg['ADVANTAGE_NORMALIZATION']), cfg))(params, batch)
        probabilities = np.asarray(distrax.Categorical(logits=logits).probs)
        score = np.eye(2)[np.asarray(actions)]-probabilities
        groups = (np.asarray(batch.gaps) > 0, np.asarray(batch.gaps) <= 0)
        expected, raw_u, raw_c, betas = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), []
        for mask in groups:
            grads = [observations[mask].T @ (score[mask]*np.asarray(advantages)[mask, head, None])
                     / mask.sum() for head in (0, 1)]
            u, c = grads
            b = np.sum(u*c)
            endpoint = u-b/np.sum(c*c)*c if b < 0 else u
            a = np.sum(u*endpoint)
            rho = np.asarray(batch.rho)[mask].mean()
            required = rho*a if rho >= 0 else (rho*(-b) if b < 0 else 0.)
            beta = 1. if b >= required else np.clip((a-required)/(a-b), 0., 1.)
            weight = mask.mean()
            expected += weight*((1-beta)*endpoint+beta*c)
            raw_u += weight*u
            raw_c += weight*c
            betas.append(beta)
        np.testing.assert_allclose(direction['policy'], expected, rtol=2e-5, atol=1e-7)
        np.testing.assert_allclose(actual_u['policy'], raw_u, rtol=2e-5, atol=1e-7)
        np.testing.assert_allclose(actual_c['policy'], raw_c, rtol=2e-5, atol=1e-7)
        np.testing.assert_array_equal(direction['values'], 0.)
        self.assertAlmostEqual(float(stats['gradient_beta_mean']), np.mean(betas), places=6)
        self.assertEqual(float(stats['gradient_local_violation_fraction']), 0.)
        # All samples in one cohort must not make the empty cohort contribute.
        empty_batch = batch._replace(gaps=jnp.ones(12), rho=jnp.full(12, .5))
        _, _, empty_direction, empty_stats = adaptive.policy_direction(
            network, params, empty_batch, advantages, cfg)
        self.assertEqual(float(empty_stats['gradient_active_groups']), 1.)
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(empty_direction)))
        states = jax.vmap(lambda scale: TrainState.create(
            apply_fn=network.apply, params=jax.tree_util.tree_map(lambda x: x*scale, params),
            tx=optax.chain(optax.clip_by_global_norm(.5), optax.adam(.01))))(jnp.array([1., 2.]))
        batches = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), batch)
        priorities = jnp.zeros((2, 2))
        update = jax.jit(jax.vmap(lambda s, b, p: update_agent(network, s, b, p, cfg)))
        before, _ = update(states, batches, priorities)
        changed = batches._replace(advantages=batches.advantages.at[1].multiply(100),
                                   rho=batches.rho.at[1].multiply(0),
                                   targets=batches.targets.at[1].add(1000))
        after, _ = update(states, changed, priorities)
        equal_tree(self, jax.tree_util.tree_map(lambda x: x[0], before),
                   jax.tree_util.tree_map(lambda x: x[0], after))

    def test_pre_action_scores_use_local_values_and_preserve_ties(self):
        prefix = jnp.array([[100000., 100000., 100000.], [1., 4., 7.]])
        values = jnp.array([[.01, .02, .03], [2., 2., 2.]])
        gaps, rho = adaptive.total_reward_protection(prefix, values, 35, -5)
        np.testing.assert_allclose(gaps, [[.01, 0., -.01], [3., 0., -3.]], atol=2e-7)
        widths = np.where(np.asarray(gaps) >= 0, 35, 5)
        np.testing.assert_allclose(rho, np.tanh(.5*np.log(3)*np.asarray(gaps)/widths), atol=1e-7)
        ties, _ = adaptive.total_reward_protection(jnp.full((2, 7), 3.), jnp.full((2, 7), .1), 35, -5)
        np.testing.assert_array_equal(ties, 0.)
        derivative = jax.grad(lambda v: adaptive.total_reward_protection(prefix, v, 35, -5)[1].sum())(values)
        np.testing.assert_array_equal(derivative, 0.)

    def test_both_scenarios_warmup_resume_evaluation_and_episode_reset(self):
        for scenario in ('harvest', 'cleanup'):
            with self.subTest(scenario=scenario):
                cfg = preset(f'{scenario}_adaptive_short_rollout')
                small = config()
                for key in ('NUM_ENVS', 'NUM_STEPS', 'NUM_MINIBATCHES', 'UPDATE_EPOCHS',
                            'TOTAL_TIMESTEPS', 'INITIAL_STATE_COUNT', 'TEST_EPISODES', 'REQUIRE_GPU'):
                    cfg[key] = small[key]
                cfg['ENV_KWARGS']['num_inner_steps'] = 6
                cfg['GRADIENT_START_ENV_STEPS'] = 9
                network, initialize, update = make_trainer(cfg)
                initial = initialize(jax.random.PRNGKey(31))
                # Seed a nonzero episode prefix to exercise carry-over even
                # when a short random rollout harvests no apples.
                initial = initial.replace(episode_returns=jnp.broadcast_to(
                    jnp.arange(7, dtype=jnp.float32), (2, 7)))
                _, _, collective_update = make_trainer(dict(cfg, ACTOR_OBJECTIVE='collective'))
                runner, baseline = initial, initial
                for index in range(2):
                    runner, stats = update(runner)
                    baseline, _ = collective_update(baseline)
                    equal_tree(self, runner, baseline)
                    self.assertEqual(float(stats['gradient_adjustment_enabled']), 0.)
                    if index == 0:
                        self.assertTrue((np.asarray(runner.episode_returns) >= initial.episode_returns).all())
                        self.assertGreater(float(stats['score_negative_rho_fraction']), 0.)
                # Resume immediately before the first adaptive rollout.
                with TemporaryDirectory() as directory:
                    path = Path(directory)/'state.pkl'
                    save_checkpoint(path, runner, cfg)
                    restored = restore_checkpoint(path, initial, cfg)
                    direct, stats = update(runner)
                    replay, replay_stats = update(restored)
                    equal_tree(self, direct, replay)
                    equal_tree(self, stats, replay_stats)
                    changed = copy.deepcopy(cfg)
                    changed['ADAPTIVE_REVISION_H_POSITIVE'] *= 2
                    with self.assertRaisesRegex(ValueError, 'ADAPTIVE_REVISION_H_POSITIVE'):
                        restore_checkpoint(path, initial, changed)
                self.assertEqual(int(direct.env_steps), 24)
                self.assertEqual(float(stats['gradient_adjustment_enabled']), 1.)
                # Near-collinear singleton cohorts can have tiny FP32 margins
                # that the solver's relative-only diagnostic flags as violations.
                self.assertGreaterEqual(float(stats['gradient_min_local_margin']), -1e-5)
                self.assertGreaterEqual(float(stats['gradient_local_violation_fraction']), 0.)
                self.assertLessEqual(float(stats['gradient_local_violation_fraction']), 1.)
                self.assertEqual(int(stats['personal_episode_count']), 2)
                np.testing.assert_array_equal(direct.episode_returns, np.zeros((2, 7)))
                for name, value in stats.items():
                    if not name.startswith('personal_'):
                        self.assertTrue(np.isfinite(value).all(), name)
                result = evaluate(network, direct.agents.params, cfg)
                self.assertEqual(result['returns'].shape, (2, 7))
                self.assertTrue(np.isfinite(result['returns']).all())
                if scenario == 'cleanup':
                    self.assertEqual(result['cleaning'].shape, (2, 7))


if __name__ == '__main__':
    unittest.main()
