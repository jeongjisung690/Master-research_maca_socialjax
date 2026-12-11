from pathlib import Path
import unittest

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from . import test_ippo
from ..trainer import validate_config


def cleanup_config(name='cleanup_fcgrad'):
    directory = str(Path(__file__).resolve().parents[1]/'config')
    with initialize_config_dir(config_dir=directory, version_base=None):
        return OmegaConf.to_container(compose(config_name=name), resolve=True)


class CleanupTests(unittest.TestCase):
    def test_cleanup_presets_compose_and_validate(self):
        for name, schedule in [('cleanup_fcgrad', (64, 1000, 500)),
                               ('cleanup_short_rollout', (10, 50, 4))]:
            with self.subTest(name=name):
                cfg = cleanup_config(name)
                validate_config(cfg)
                self.assertEqual(cfg['ENV_NAME'], 'clean_up')
                self.assertEqual(cfg['ENV_KWARGS']['observation_version'], 'corrected')
                self.assertEqual(cfg['ENV_KWARGS']['num_agents'], 7)
                self.assertEqual(cfg['BETA'], .7)
                self.assertEqual(tuple(cfg[key] for key in
                                      ('NUM_ENVS', 'NUM_STEPS', 'NUM_MINIBATCHES')), schedule)
                self.assertIn('/clean_up/', cfg['OUTPUT_DIR'])
                self.assertEqual(cfg['PROJECT'], 'socialjax_clean_up')

    def test_seven_agent_cleanup_updates_evaluation_and_exact_resume(self):
        cfg = cleanup_config()
        small = test_ippo.config()
        for key in ('NUM_ENVS', 'NUM_STEPS', 'NUM_MINIBATCHES', 'UPDATE_EPOCHS',
                    'TOTAL_TIMESTEPS', 'INITIAL_STATE_COUNT', 'TEST_EPISODES',
                    'REQUIRE_GPU', 'LOG_INTERVAL_UPDATES'):
            cfg[key] = small[key]
        cfg['ENV_KWARGS']['num_inner_steps'] = 6
        cfg['GRADIENT_START_ENV_STEPS'] = 0
        test_ippo.IPPOTests.check_updates_evaluation_and_exact_resume(self, cfg)

    def test_cleanup_requires_corrected_observations(self):
        for version in (None, 'legacy', 'corrected_legacy_identity'):
            cfg = cleanup_config()
            if version is None:
                del cfg['ENV_KWARGS']['observation_version']
            else:
                cfg['ENV_KWARGS']['observation_version'] = version
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, 'observation_version'):
                validate_config(cfg)


if __name__ == '__main__':
    unittest.main()
