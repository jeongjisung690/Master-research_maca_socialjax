"""Run independent FCGradIPPO seeds sequentially in fresh Python processes."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import signal
import subprocess
import sys

from hydra import compose, initialize_config_dir


DIRECTORY = Path(__file__).resolve().parent
PROJECT_ROOT = DIRECTORY.parents[1]


@dataclass(frozen=True)
class SeedRun:
    seed: int
    output: Path
    command: list[str]


def parse_seeds(value):
    try:
        seeds = [int(part.strip()) for part in value.split(',')]
    except ValueError as error:
        raise argparse.ArgumentTypeError('Use comma-separated integer seeds, e.g. 31,32,33,34') from error
    if not seeds or any(seed < 0 or seed >= 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError('Seeds must be integers in [0, 2**32)')
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError('Seeds must be distinct')
    return seeds


def plan_runs(config_name, seeds, overrides):
    """Resolve every output before starting training; keep Hydra seed templates."""
    if (not seeds or any(isinstance(seed, bool) or not isinstance(seed, int)
                         or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Provide distinct integer seeds in [0, 2**32)')
    runs = []
    with initialize_config_dir(config_dir=str(DIRECTORY/'config'), version_base=None):
        for seed in seeds:
            seed_overrides = [*overrides, f'SEED={seed}']
            config = compose(config_name=config_name, overrides=seed_overrides)
            if config.get('RESUME') is not None:
                raise ValueError('Sequential independent seeds require RESUME=null; resume one seed with train')
            output = Path(config['OUTPUT_DIR'])
            if not output.is_absolute():
                output = PROJECT_ROOT/output
            runs.append(SeedRun(seed, output.resolve(), [
                sys.executable, '-m', 'algorithms.FCGradIPPO.train',
                '--config-name', config_name, *seed_overrides,
            ]))
    if len({run.output for run in runs}) != len(runs):
        raise ValueError('Seeds resolve to the same OUTPUT_DIR; include ${SEED} in OUTPUT_DIR')
    for run in runs:
        if run.output.exists():
            raise FileExistsError(
                f'Seed {run.seed}: refusing to overwrite {run.output}; '
                'choose a new OUTPUT_DIR or omit this seed')
    return runs


def run_seeds(config_name, seeds, overrides=()):
    runs = plan_runs(config_name, seeds, overrides)
    for index, run in enumerate(runs, 1):
        print(f'[{index}/{len(runs)}] Starting seed {run.seed}: {run.output}', flush=True)
        # Wait for this process to finish and release its GPU allocations before
        # starting another. The parent never imports JAX or initializes a GPU.
        process = subprocess.Popen(run.command, cwd=PROJECT_ROOT, start_new_session=True)
        try:
            returncode = process.wait()
        except KeyboardInterrupt:
            print(f'Interrupting seed {run.seed}; waiting for its checkpoint save.', flush=True)
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
            process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, run.command)
        for filename in ('actor.pkl', 'training_state.pkl'):
            if not (run.output/filename).is_file():
                raise RuntimeError(f'Seed {run.seed} exited without saving {run.output/filename}')
        print(f'[{index}/{len(runs)}] Completed seed {run.seed}; final PKL files saved.', flush=True)
    return [run.output for run in runs]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-name', default='harvest_fcgrad')
    parser.add_argument('--seeds', required=True, type=parse_seeds,
                        help='Ordered comma-separated seeds, e.g. 31,32,33,34')
    parser.add_argument('overrides', nargs='*', help='Hydra overrides passed to every seed')
    args = parser.parse_args(argv)
    try:
        run_seeds(args.config_name, args.seeds, args.overrides)
    except KeyboardInterrupt:
        return 130
    except subprocess.CalledProcessError as error:
        print(f'Training failed (exit {error.returncode}); remaining seeds were not started.', file=sys.stderr)
        return error.returncode if error.returncode > 0 else 128-error.returncode
    except (ValueError, FileExistsError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
