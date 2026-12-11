"""Train FCGrad with independent local IPPO actor-critics."""

import hashlib
import json
from pathlib import Path
import pickle
import time

from flax import serialization
import hydra
import jax
import numpy as np
from omegaconf import OmegaConf
import wandb

from algorithms.GradientIntegration.run_io import json_value, write_json
from .trainer import make_trainer, validate_config


DIRECTORY = Path(__file__).resolve().parent
RESUME_MUTABLE = {'RESUME', 'OUTPUT_DIR', 'REQUIRE_GPU', 'WANDB_MODE', 'ENTITY', 'PROJECT',
                  'LOG_INTERVAL_UPDATES', 'CHECKPOINT_INTERVAL_STEPS', 'TEST_EPISODES',
                  'TEST_SEED', 'RUN_FINAL_EVALUATION'}
WANDB_METRIC_NAMES = {
    'personal_team_return': 'returned_episode_returns',
    'personal_min_return': 'train/min_return',
    'personal_jain_given_nonzero': 'train/jain_positive_episodes',
    'personal_gini_given_nonzero': 'train/gini_positive_episodes',
}


def save_checkpoint(path, runner, config):
    payload = dict(format='fcgrad_ippo_v1', config=config,
                   runner=jax.tree_util.tree_map(np.asarray, serialization.to_state_dict(runner)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def restore_checkpoint(path, template, config):
    with Path(path).open('rb') as stream:
        payload = pickle.load(stream)
    if payload.get('format') != 'fcgrad_ippo_v1':
        raise ValueError('Checkpoint is not an FCGrad IPPO training state')
    saved = dict(payload['config'])
    config = dict(config)
    # Older checkpoints/configs imply adjustment from the first rollout.
    saved.setdefault('GRADIENT_START_ENV_STEPS', 0)
    config.setdefault('GRADIENT_START_ENV_STEPS', 0)
    changed = [key for key in set(saved)|set(config) if key not in RESUME_MUTABLE
               and saved.get(key) != config.get(key)]
    if changed:
        raise ValueError(f'Resume changes training semantics: {sorted(changed)}')
    state = serialization.from_state_dict(template, payload['runner'])
    return jax.tree_util.tree_map(jax.numpy.asarray, state)


def run(config):
    validate_config(config)
    if config['REQUIRE_GPU'] and not any(device.platform == 'gpu' for device in jax.devices()):
        raise RuntimeError('REQUIRE_GPU=true but JAX GPU is unavailable; use REQUIRE_GPU=false for CPU checks')
    output = Path(config['OUTPUT_DIR']).resolve()
    resume = config.get('RESUME')
    if output.exists() and not resume:
        raise FileExistsError(f'Refusing to overwrite {output}; choose another OUTPUT_DIR or RESUME')
    network, initialize, update = make_trainer(config)
    runner = initialize(jax.random.PRNGKey(config['SEED']))
    jax.block_until_ready(runner)
    if resume:
        runner = restore_checkpoint(resume, runner, config)
        history = output/'training.jsonl'
        if history.exists():
            for line in history.read_text().splitlines():
                if json.loads(line)['env_step'] > int(runner.env_steps):
                    raise ValueError('Existing logs are newer than this checkpoint; resume into a new OUTPUT_DIR')
    output.mkdir(parents=True, exist_ok=True)
    if not (output/'config.yaml').exists():
        OmegaConf.save(OmegaConf.create(config), output/'config.yaml')
    sources = list(DIRECTORY.glob('*.py')) + list((DIRECTORY/'config').glob('*.yaml'))
    sources += [DIRECTORY.parent/'GradientIntegration/gradient/core.py',
                DIRECTORY.parent/'GradientIntegration/gradient/adaptive_revision.py',
                DIRECTORY.parent/'GradientIntegration/gradient/state_priority.py',
                DIRECTORY.parent/'GradientIntegration/evaluate.py']
    write_json(output/'implementation_hashes.json', {
        str(path.relative_to(DIRECTORY.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources})
    online = config['WANDB_MODE'] != 'disabled'
    if online:
        wandb.init(project=config['PROJECT'], entity=config['ENTITY'] or None,
                   mode=config['WANDB_MODE'], config=config, dir=str(output),
                   name=f"ippo_{config['ACTOR_OBJECTIVE']}_{config['ENV_NAME']}_seed{config['SEED']}",
                   tags=['FCGradIPPO', 'nonshared', config['ENV_NAME'], config['ACTOR_OBJECTIVE']])
    step_size = config['NUM_ENVS']*config['NUM_STEPS']
    total = config['TOTAL_TIMESTEPS']//step_size
    gradient_start = config.get('GRADIENT_START_ENV_STEPS', 0)
    gradient_boundary = (gradient_start+step_size-1)//step_size
    boundary = int(runner.env_steps)//config['CHECKPOINT_INTERVAL_STEPS']
    started, initial_steps = time.monotonic(), int(runner.env_steps)
    try:
        for index in range(int(runner.updates), total):
            runner, metrics = update(runner)
            # Complete each update before accepting a resumable state or log row.
            jax.block_until_ready(runner)
            at_gradient_start = (gradient_start > 0 and config['ACTOR_OBJECTIVE'] != 'collective'
                                 and index in (gradient_boundary-1, gradient_boundary))
            if (index == 0 or (index+1) % config['LOG_INTERVAL_UPDATES'] == 0
                    or index+1 == total or at_gradient_start):
                record = json_value(metrics)
                record['elapsed_seconds'] = time.monotonic()-started
                record['env_steps_per_second'] = (int(runner.env_steps)-initial_steps)/record['elapsed_seconds']
                with (output/'training.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False)+'\n')
                if online:
                    # Match MAE/MAPPO panels while preserving local log names.
                    wandb.log({WANDB_METRIC_NAMES.get(k, k): v
                               for k, v in record.items() if v is not None},
                              step=record['env_step'])
                # print(f"env_step={record['env_step']} team_return={record['personal_team_return']} "
                #       f"conflict={record['gradient_conflict_fraction']:.3f}", flush=True)
            current = int(runner.env_steps)//config['CHECKPOINT_INTERVAL_STEPS']
            if current > boundary:
                save_checkpoint(output/'checkpoints'/f'step_{int(runner.env_steps)}.pkl', runner, config)
                boundary = current
        save_checkpoint(output/'training_state.pkl', runner, config)
        with (output/'actor.pkl').open('wb') as stream:
            pickle.dump(jax.tree_util.tree_map(np.asarray, runner.agents.params), stream)
        write_json(output/'final_training_metrics.json', metrics)
        if config['RUN_FINAL_EVALUATION']:
            from .evaluate import evaluate
            result = evaluate(network, runner.agents.params, config)
            write_json(output/'evaluation.json', result)
            print(f"Final evaluation: team_return={result['team_return']:.3f}, min_return={result['min_return']:.3f}")
        print(f'Completed: {output}', flush=True)
    except KeyboardInterrupt:
        save_checkpoint(output/'interrupted.pkl', runner, config)
        print(f'Saved resumable state: {output / "interrupted.pkl"}', flush=True)
        raise
    finally:
        if online:
            wandb.finish()
    return output


@hydra.main(version_base=None, config_path='config', config_name='harvest_fcgrad')
def main(config):
    run(OmegaConf.to_container(config, resolve=True))


if __name__ == '__main__':
    main()
