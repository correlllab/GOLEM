"""Load the step skill's parameter values measured for one lmg_deploy policy."""

import math
from pathlib import PurePosixPath

# the `step_gait` value that names the policy lmg_deploy ships
SHIPPED = 'lmg_deploy'


def policy_key(checkpoint):
    """Return '<run>/<checkpoint stem>' of an export's source.checkpoint path."""
    path = PurePosixPath(checkpoint)
    if path.parent.name != 'checkpoints' or not path.parent.parent.name:
        raise ValueError(f'not a <run>/checkpoints/<agent>.pt path: {checkpoint!r}')
    return f'{path.parent.parent.name}/{path.stem}'


def _is_number(value):
    """Return whether a YAML value is a finite number, not a bool."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def gait_values(gaits, key, defaults):
    """
    Return {parameter: value} of policy `key` in `gaits`, each cast to its default's type.

    `gaits`: {policy key: {step_* parameter: number, bool, string or list}}; `defaults`:
    {parameter: default}. Raise ValueError when the policy has no entry, or an entry names
    an unknown parameter or holds a value of another kind.
    """
    if not isinstance(gaits, dict) or key not in gaits:
        raise ValueError(f'no step gait measured for policy {key!r} '
                         f'(known: {sorted(gaits or [])}): run '
                         'tests/blocks/test_blocks_stack.sh --step-sweep and add one')
    if not isinstance(gaits[key], dict):
        raise ValueError(f'step gait {key!r} is {gaits[key]!r}, not step_* values')
    out = {}
    for name, value in gaits[key].items():
        if name not in defaults:
            raise ValueError(f'step gait {key!r}: unknown parameter {name!r}')
        want = type(defaults[name])
        if want is list:
            if (not isinstance(value, list) or len(value) != len(defaults[name])
                    or not all(_is_number(v) for v in value)):
                raise ValueError(f'step gait {key!r}: {name} is {value!r}, not '
                                 f'{len(defaults[name])} numbers')
            out[name] = [float(v) for v in value]
            continue
        if not _is_number(value) if want is float else type(value) is not want:
            raise ValueError(f'step gait {key!r}: {name} is {value!r}, not a {want.__name__}')
        out[name] = want(value)
    return out


def load(gait, robot, defaults):
    """
    Return (policy key, {parameter: value}) of `gait` on `robot` ('h12', 'g1').

    `gait` is a policy key, or SHIPPED for the policy in lmg_deploy's policies/<robot>.
    Raise ValueError as gait_values, OSError when a file is missing.
    """
    import yaml
    from ament_index_python.packages import get_package_share_directory as share
    key = gait
    if gait == SHIPPED:
        with open(f'{share("lmg_deploy")}/policies/{robot}/export.yaml') as f:
            key = policy_key(yaml.safe_load(f)['source']['checkpoint'])
    with open(f'{share("golem_skills")}/config/{robot}/step_gaits.yaml') as f:
        return key, gait_values(yaml.safe_load(f), key, defaults)
