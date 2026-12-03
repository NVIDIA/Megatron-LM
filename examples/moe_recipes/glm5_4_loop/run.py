# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Render or run one distributed rank of a measured GLM Loop recipe."""

import argparse
import os
import shlex
import sys
from pathlib import Path
from string import Template

import yaml

REPO = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Print the per-rank command.')
    mode.add_argument(
        '--prewarm-deepgemm', action='store_true', help='Warm the JIT cache on one GPU.'
    )
    options = parser.parse_args()

    # A file invoked by torchrun or by path does not put the repository on sys.path.
    sys.path.insert(0, str(REPO))
    from examples.moe_recipes.glm5_2.run import _PREWARM_DEEPGEMM, _arguments

    profile = yaml.safe_load(options.recipe.read_text())
    base = yaml.safe_load(options.recipe.with_name(profile['BASE']).read_text())
    shared = yaml.safe_load(options.recipe.with_name(base['BASE']).read_text())
    runtime = yaml.safe_load(options.recipe.with_name('environment.yaml').read_text())
    arguments = {**shared['ARGS'], **base['ARGS'], **profile['ARGS']}
    variables = {**runtime['ENV_VARS'], **base.get('ENV_VARS', {}), **profile.get('ENV_VARS', {})}
    env = dict(os.environ, MEGATRON_ROOT=str(REPO))
    try:
        exports = {k: Template(str(v)).substitute(env) for k, v in variables.items()}
        env.update(exports)
        if options.prewarm_deepgemm:
            command = [
                sys.executable,
                '-c',
                _PREWARM_DEEPGEMM,
                str(arguments['dsa_indexer_n_heads']),
            ]
        else:
            flags = [Template(arg).substitute(env) for arg in _arguments(arguments)]
            command = [sys.executable, str(REPO / 'pretrain_hybrid.py'), *flags]
            if project := env.get('WANDB_PROJECT'):
                command.extend(['--wandb-project', project])
                command.extend(['--wandb-exp-name', env.get('WANDB_NAME', options.recipe.stem)])
                command.extend(['--wandb-save-dir', str(Path(env['GLM_RUN_DIR']) / 'wandb')])
                if entity := env.get('WANDB_ENTITY'):
                    command.extend(['--wandb-entity', entity])
    except KeyError as error:
        parser.error(f'Missing environment variable {error.args[0]}. See the recipe README.')

    if options.dry_run:
        assignments = [f'{name}={value}' for name, value in exports.items()]
        print(f'cd {shlex.quote(str(REPO))} && {shlex.join(["env", *assignments, *command])}')
        return
    if not options.prewarm_deepgemm:
        expected = base['DEPENDENCIES']['hardware']['num_gpus']
        if env.get('WORLD_SIZE') != str(expected):
            parser.error(f'Launch the recipe with {expected} distributed ranks.')
    os.chdir(REPO)
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
