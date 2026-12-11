"""Evaluate all independent local actors on identical held-out episodes."""

import argparse
from pathlib import Path
import pickle

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import socialjax

from algorithms.GradientIntegration.evaluate import evaluate as evaluate_policy
from algorithms.GradientIntegration.run_io import write_json
from .model import ActorCritic, local_predictions


class IndependentPolicy:
    def __init__(self, network, num_agents):
        self.network, self.num_agents = network, num_agents

    def apply(self, params, observations):
        grouped = observations.reshape((-1, self.num_agents, *observations.shape[-3:]))
        logits, _ = local_predictions(self.network, params, grouped)
        return distrax.Categorical(logits=logits.reshape((-1, logits.shape[-1])))


def evaluate(network, params, config, episodes=None, seed=None):
    policy = IndependentPolicy(network, config['ENV_KWARGS']['num_agents'])
    result = evaluate_policy(policy, params, config, episodes, seed)
    returns = result['returns']
    geometric = np.where((returns > 0).all(axis=-1),
                         np.exp(np.log(np.maximum(returns, 1e-12)).mean(axis=-1)), 0.)
    result.update(mean_individual_return=float(returns.mean()),
                  geometric_mean_return=float(geometric.mean()),
                  episode_geometric_mean_returns=geometric)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Full training checkpoint; defaults to actor.pkl')
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = OmegaConf.to_container(OmegaConf.load(args.run_dir/'config.yaml'), resolve=True)
    with (args.checkpoint or args.run_dir/'actor.pkl').open('rb') as stream:
        payload = pickle.load(stream)
    params = payload['runner']['agents']['params'] if args.checkpoint else payload
    params = jax.tree_util.tree_map(jnp.asarray, params)
    network = ActorCritic(socialjax.make(config['ENV_NAME'], **config['ENV_KWARGS']).action_space().n)
    output = args.output or args.run_dir/'evaluation_recheck.json'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    result = evaluate(network, params, config, args.episodes, args.seed)
    write_json(output, result)
    print(f"team_return={result['team_return']:.3f}, min_return={result['min_return']:.3f}; saved {output}")


if __name__ == '__main__':
    main()
