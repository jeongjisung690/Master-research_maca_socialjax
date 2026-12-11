import argparse
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .. import train_seeds


class TrainSeedsTests(unittest.TestCase):
    def test_presets_keep_seed_order_and_resolve_separate_outputs(self):
        for name in ('harvest_fcgrad', 'cleanup_fcgrad', 'harvest_adaptive', 'cleanup_adaptive'):
            with self.subTest(name=name), TemporaryDirectory() as directory:
                runs = train_seeds.plan_runs(name, [31, 32, 33, 34], [
                    f'OUTPUT_DIR={directory}/${{ENV_NAME}}/${{ACTOR_OBJECTIVE}}_seed${{SEED}}',
                    'WANDB_MODE=disabled',
                ])
                self.assertEqual([run.seed for run in runs], [31, 32, 33, 34])
                self.assertEqual(len({run.output for run in runs}), 4)
                for run in runs:
                    self.assertEqual(run.command[0], sys.executable)
                    self.assertEqual(run.command[4], name)
                    self.assertEqual(run.command[-1], f'SEED={run.seed}')
                    self.assertTrue(str(run.output).endswith(f'_seed{run.seed}'))

    def test_invalid_seeds_are_rejected(self):
        self.assertEqual(train_seeds.parse_seeds('31, 32,33,34'), [31, 32, 33, 34])
        for value in ('', '31,', '31,31', '-1,32', '1.5', '4294967296'):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                train_seeds.parse_seeds(value)

    def test_preflight_prevents_collisions_existing_later_seed_and_shared_resume(self):
        with TemporaryDirectory() as directory, patch.object(train_seeds.subprocess, 'Popen') as launch:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'same OUTPUT_DIR'):
                train_seeds.run_seeds('harvest_fcgrad', [31, 32], [f'OUTPUT_DIR={root}/fixed'])
            (root/'seed32').mkdir()
            with self.assertRaisesRegex(FileExistsError, 'Seed 32'):
                train_seeds.run_seeds('harvest_fcgrad', [31, 32], [f'OUTPUT_DIR={root}/seed${{SEED}}'])
            with self.assertRaisesRegex(ValueError, 'RESUME=null'):
                train_seeds.run_seeds('harvest_fcgrad', [31, 32], ['RESUME=/tmp/seed31.pkl'])
            launch.assert_not_called()

    def test_next_seed_starts_only_after_previous_process_and_pkl_saves(self):
        with TemporaryDirectory() as directory:
            events = []

            class Process:
                def __init__(self, command, **kwargs):
                    self.seed = int(command[-1].split('=')[1])
                    if self.seed > 31:
                        previous = Path(directory)/f'seed{self.seed-1}'
                        self_test.assertTrue((previous/'actor.pkl').is_file())
                        self_test.assertTrue((previous/'training_state.pkl').is_file())
                    self_test.assertEqual(kwargs['cwd'], train_seeds.PROJECT_ROOT)
                    self_test.assertTrue(kwargs['start_new_session'])
                    events.append(('start', self.seed))

                def wait(self):
                    output = Path(directory)/f'seed{self.seed}'
                    output.mkdir()
                    (output/'actor.pkl').write_bytes(b'actor')
                    (output/'training_state.pkl').write_bytes(b'state')
                    events.append(('saved', self.seed))
                    return 0

            self_test = self
            with patch.object(train_seeds.subprocess, 'Popen', Process):
                outputs = train_seeds.run_seeds('cleanup_adaptive', [31, 32, 33, 34],
                                                [f'OUTPUT_DIR={directory}/seed${{SEED}}'])
            self.assertEqual(events, [(event, seed) for seed in (31, 32, 33, 34)
                                      for event in ('start', 'saved')])
            self.assertEqual(len(outputs), 4)

    def test_failure_or_missing_pkl_stops_remaining_seeds(self):
        for returncode in (1, 0):
            with self.subTest(returncode=returncode), TemporaryDirectory() as directory, \
                 patch.object(train_seeds.subprocess, 'Popen') as launch:
                launch.return_value.wait.return_value = returncode
                error = subprocess.CalledProcessError if returncode else RuntimeError
                with self.assertRaises(error):
                    train_seeds.run_seeds('harvest_adaptive', [31, 32],
                                          [f'OUTPUT_DIR={directory}/seed${{SEED}}'])
                self.assertEqual(launch.call_count, 1)

    def test_interrupt_forwards_sigint_and_waits_for_checkpoint_before_exit(self):
        with TemporaryDirectory() as directory, patch.object(train_seeds.subprocess, 'Popen') as launch:
            process = launch.return_value
            process.wait.side_effect = [KeyboardInterrupt, 130]
            process.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt):
                train_seeds.run_seeds('harvest_fcgrad', [31, 32],
                                      [f'OUTPUT_DIR={directory}/seed${{SEED}}'])
            process.send_signal.assert_called_once_with(signal.SIGINT)
            self.assertEqual(process.wait.call_count, 2)
            self.assertEqual(launch.call_count, 1)

    def test_cli_passes_shared_overrides_and_preserves_failure_exit_status(self):
        with patch.object(train_seeds, 'run_seeds') as run:
            self.assertEqual(train_seeds.main(['--config-name', 'cleanup_adaptive', '--seeds',
                                               '31,32,33,34', 'WANDB_MODE=disabled']), 0)
            run.assert_called_once_with('cleanup_adaptive', [31, 32, 33, 34], ['WANDB_MODE=disabled'])
            run.side_effect = subprocess.CalledProcessError(2, ['python'])
            self.assertEqual(train_seeds.main(['--seeds', '31,32']), 2)


if __name__ == '__main__':
    unittest.main()
