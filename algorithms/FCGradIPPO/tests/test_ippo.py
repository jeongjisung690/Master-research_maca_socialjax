import copy
from pathlib import Path
import tempfile
import unittest

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import optax

from ..evaluate import IndependentPolicy, evaluate
from ..model import adjust_pair, local_predictions
from ..train import restore_checkpoint, save_checkpoint
from ..trainer import Batch, episode_metrics, make_trainer, update_agent, validate_config


def config():
    cfg = OmegaConf.to_container(OmegaConf.load(Path(__file__).parents[1]/'config/harvest_fcgrad.yaml'), resolve=True)
    cfg.update(NUM_ENVS=2, NUM_STEPS=4, NUM_MINIBATCHES=2, UPDATE_EPOCHS=2,
               TOTAL_TIMESTEPS=24, INITIAL_STATE_COUNT=2, TEST_EPISODES=2,
               REQUIRE_GPU=False, LOG_INTERVAL_UPDATES=1, GRADIENT_START_ENV_STEPS=0)
    cfg['ENV_KWARGS']['num_inner_steps'] = 6
    return cfg


def equal_tree(test, left, right):
    a, b = jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)
    test.assertEqual(len(a), len(b))
    for x,y in zip(a,b):
        np.testing.assert_allclose(x,y,rtol=2e-6,atol=1e-7)


class ToyNetwork:
    def apply(self, params, observations):
        return observations@params['policy'], observations@params['values']


class IPPOTests(unittest.TestCase):
    def test_algorithm1_uses_own_collective_value_and_whole_tree(self):
        rng = np.random.default_rng(32)
        u, c = rng.normal(size=(64,9)).astype('float32'), rng.normal(size=(64,9)).astype('float32')
        # Force the two projection branches and the equal-value tie.
        u[:3,:2], c[:3,:2] = [1.,0.], [-1.,1.]
        u[:3,2:], c[:3,2:] = 0., 0.
        values = rng.normal(size=(64,2)).astype('float32')
        values[:3] = [[4.,3.], [4.,5.], [4.,4.]]
        actual, _ = jax.vmap(lambda a,b,v: adjust_pair(a,b,v,.8))(
            {'weights':jnp.array(u[:,:6]), 'bias':jnp.array(u[:,6:])},
            {'weights':jnp.array(c[:,:6]), 'bias':jnp.array(c[:,6:])}, jnp.array(values))
        expected=[]
        for a,b,v in zip(u.astype(float),c.astype(float),values):
            dot = a@b
            d = .2*a+.8*b if dot >= 0 else (
                a-dot/(b@b)*b if v[0] <= v[1] else b-dot/(a@a)*a)
            expected.append(d)
        combined = np.concatenate([actual['weights'],actual['bias']],axis=1)
        np.testing.assert_allclose(combined,expected,rtol=2e-5,atol=1e-6)
        zero={'x':jnp.zeros(2)}
        result,_=adjust_pair(zero,zero,jnp.array([0.,0.]),.8)
        np.testing.assert_array_equal(result['x'],0.)

    def test_optimizer_clipping_and_gradients_are_independent_per_agent(self):
        cfg=config()
        network=ToyNetwork()
        tx=optax.chain(optax.clip_by_global_norm(.05),optax.adam(.01,eps=1e-5))
        params={'policy':jnp.array([[.1,-.2],[.3,.1]]), 'values':jnp.array([[.2,.1],[-.1,.4]])}
        states=jax.vmap(lambda scale: TrainState.create(
            apply_fn=network.apply,params=jax.tree_util.tree_map(lambda p:p*scale,params),tx=tx))(
                jnp.array([1.,3.]))
        obs=jnp.array([[1.,0.],[0.,1.],[1.,1.],[-1.,1.]])
        observations=jnp.stack([obs,obs*2])
        actions=jnp.array([[0,1,0,1],[1,0,1,0]])
        import distrax
        logits,values=jax.vmap(network.apply)(states.params,observations)
        old=distrax.Categorical(logits=logits).log_prob(actions)
        advantages=jnp.array([[[1.,-1.],[-1.,1.],[2.,1.],[0.,-2.]],
                              [[3.,-1.],[2.,1.],[-1.,2.],[0.,-3.]]])
        batch=Batch(observations,actions,old,values,advantages,values+advantages)
        priority=jnp.array([[2.,1.],[0.,1.]])
        actual,_=jax.vmap(lambda s,b,p:update_agent(network,s,b,p,cfg))(states,batch,priority)
        for agent in range(2):
            one=lambda tree:jax.tree_util.tree_map(lambda x:x[agent],tree)
            reference,_=update_agent(network,one(states),one(batch),priority[agent],cfg)
            equal_tree(self,one(actual),reference)
        # Arbitrarily changing ID 1's objectives must leave ID 0 unchanged.
        changed=batch._replace(targets=batch.targets.at[1].multiply(1000.),
                               advantages=batch.advantages.at[1].multiply(1000.))
        other,_=jax.vmap(lambda s,b,p:update_agent(network,s,b,p,cfg))(states,changed,priority)
        equal_tree(self,jax.tree_util.tree_map(lambda x:x[0],actual),
                   jax.tree_util.tree_map(lambda x:x[0],other))

    def test_seven_agent_harvest_updates_evaluation_and_exact_resume(self):
        cfg=config()
        self.check_updates_evaluation_and_exact_resume(cfg)

    def check_updates_evaluation_and_exact_resume(self, cfg):
        network,initialize,update=make_trainer(cfg)
        runner=initialize(jax.random.PRNGKey(31))
        original=runner
        n=cfg['ENV_KWARGS']['num_agents']
        self.assertEqual(n,7)
        np.testing.assert_array_equal(runner.agents.step,np.zeros(n))
        actor_kernel=np.asarray(runner.agents.params['params']['actor']['kernel'])
        self.assertFalse(np.array_equal(actor_kernel[0],actor_kernel[1]))
        # Changing another agent's observation cannot affect agent 0 predictions.
        logits,values=local_predictions(network,runner.agents.params,runner.observations)
        modified=runner.observations.at[:,1].set(0)
        other_logits,other_values=local_predictions(network,runner.agents.params,modified)
        np.testing.assert_array_equal(logits[:,0],other_logits[:,0])
        np.testing.assert_array_equal(values[:,0],other_values[:,0])
        adapter=IndependentPolicy(network,n)
        distribution=adapter.apply(runner.agents.params,runner.observations.reshape(
            (-1,*runner.observations.shape[-3:])))
        import distrax
        np.testing.assert_allclose(distribution.probs.reshape(logits.shape),
                                   distrax.Categorical(logits=logits).probs,rtol=2e-6)
        runner,first=update(runner)
        jax.block_until_ready(runner)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'state.pkl'
            save_checkpoint(path,runner,cfg)
            restored=restore_checkpoint(path,original,cfg)
            equal_tree(self,runner,restored)
            direct,second=update(runner)
            replay,replayed=update(restored)
            equal_tree(self,direct,replay)
            equal_tree(self,second,replayed)
            changed=copy.deepcopy(cfg)
            changed['BETA']=.5
            with self.assertRaisesRegex(ValueError,'semantics'):
                restore_checkpoint(path,original,changed)
        final,third=update(direct)
        jax.block_until_ready(final)
        np.testing.assert_array_equal(final.agents.step,np.full(n,12))
        self.assertEqual(int(final.env_steps),24)
        self.assertEqual(sum(int(m['personal_episode_count']) for m in (first,second,third)),4)
        for metrics in (first,second,third):
            for name,value in metrics.items():
                if not name.startswith('personal_'):
                    self.assertTrue(np.isfinite(np.asarray(value)).all(),name)
            self.assertGreaterEqual(float(metrics['min_individual_dot_direction']),-1e-5)
            self.assertGreaterEqual(float(metrics['min_collective_dot_direction']),-1e-5)
            self.assertAlmostEqual(float(metrics['collective_reward_mean']),
                                   float(metrics['original_rewards']), places=6)
            if cfg['ENV_NAME'] == 'clean_up':
                self.assertNotIn('AppleCount_info', metrics)
                self.assertGreaterEqual(float(metrics['clean_action_info']), 0.)
                self.assertLessEqual(float(metrics['clean_action_info']), 1.)
                self.assertGreaterEqual(float(metrics['cleaned_water']), 0.)
                self.assertEqual(float(metrics['gradient_adjustment_enabled']), 1.)
            else:
                self.assertIn('AppleCount_info', metrics)
        result=evaluate(network,final.agents.params,cfg)
        self.assertEqual(result['returns'].shape,(2,n))
        self.assertTrue(np.isfinite(result['returns']).all())
        if cfg['ENV_NAME'] == 'clean_up':
            self.assertEqual(result['cleaning'].shape, (2,n))
            self.assertTrue((result['cleaning'] >= 0).all())
            self.assertTrue((result['cleaning'] <= cfg['ENV_KWARGS']['num_inner_steps']).all())
        self.assertAlmostEqual(result['mean_individual_return'],float(result['returns'].mean()))
        self.assertTrue(np.all(result['episode_geometric_mean_returns'][
            (result['returns'] == 0).any(axis=-1)] == 0))
        equal_tree(self,original.agents.params,initialize(jax.random.PRNGKey(31)).agents.params)

    def test_episode_metrics_ignore_unfinished_episodes_and_handle_zero_returns(self):
        returns=jnp.array([[[1.,4.],[100.,100.]], [[0.,4.],[0.,0.]]])
        done=jnp.array([[True,False],[True,True]])
        result=episode_metrics(returns,done)
        self.assertEqual(int(result['personal_episode_count']),3)
        self.assertAlmostEqual(float(result['personal_team_return']),3.)
        self.assertAlmostEqual(float(result['personal_mean_return']),1.5)
        self.assertAlmostEqual(float(result['personal_geometric_mean_return']),2/3,places=6)
        self.assertAlmostEqual(float(result['personal_all_zero_fraction']),1/3,places=6)
        self.assertTrue(np.isnan(episode_metrics(returns,jnp.zeros_like(done))['personal_team_return']))

    def test_validation_rejects_sharing_and_broken_batch_or_budget(self):
        for key,value in [('PARAMETER_SHARING',True),('NUM_MINIBATCHES',3),
                          ('TOTAL_TIMESTEPS',25),('CLIP_EPS',0.),('LR',float('nan'))]:
            cfg=config()
            cfg[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_config(cfg)


if __name__=='__main__':
    unittest.main()
