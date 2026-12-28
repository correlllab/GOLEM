"""
Refuse a lower_control_node launch that violates robot, domain, sim or real-robot rules.

Both launch/lower_control.launch.py and LowerControlNode apply lower_control_refusal so
direct node runs and launch bringups enforce the exact same safety gates. split_control.launch.py
runs the launch files' checks before its first node.
"""

import os

from launch import LaunchContext
from launch.actions import OpaqueFunction
from launch.condition import Condition
from launch.conditions import evaluate_condition_expression
from launch.some_substitutions_type import SomeSubstitutionsType
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions

from golem_control.lifecycle.policy_spec import load_policy_spec
from golem_control.lifecycle.run_config import load_run_config
from golem_control.model.profile import known_robots, load_profile

__all__ = ['lower_control_check', 'lower_control_refusal', 'verified_start_check']


def lower_control_refusal(
    robot: str,
    config: str,
    policy: str,
    sim: bool | None,
    domain: int,
) -> str | None:
    """Return why lower_control_node must not start, or None if permitted."""
    if robot not in known_robots():
        return f"unknown robot '{robot}': one of {', '.join(known_robots())}"
    try:
        run = load_run_config(robot, config)
    except (OSError, ValueError) as error:
        return str(error)
    if sim is not None and run.sim != sim:
        meant = 'a simulator' if run.sim else 'the real robot'
        return (
            f"run config '{config}' is for {meant} (sim: {str(run.sim).lower()}), and "
            f'sim is {str(sim).lower()}'
        )
    if run.sim and domain == 0:
        # SAFETY: simulator run configs must never run on hardware domain 0
        return (
            f"run config '{config}' is for a simulator, and ROS domain 0 is the real "
            "robots' bus: export ROS_DOMAIN_ID=1 or another simulation domain"
        )
    if not run.sim:
        # SAFETY: real robots require /control/confirm_engage and have no elastic band
        if not run.startup.wait_for_confirm:
            return (
                f"run config '{config}' is for the real robot and has "
                'startup.wait_for_confirm false: the policy would take the legs without '
                "the operator's /control/confirm_engage"
            )
        if run.band.release:
            return (
                f"run config '{config}' is for the real robot and has band.release "
                'true: a real robot has no elastic band to release'
            )
    profile = load_profile(robot)
    try:
        spec = load_policy_spec(robot, policy or profile.default_policy)
    except (OSError, ValueError) as error:
        return str(error)
    if spec.name not in profile.policies:
        return (
            f"policy '{spec.name}' ({spec.path}) is not one of robot {robot}'s policies: "
            f"{', '.join(profile.policies)} (config/{robot}/robot.yaml)"
        )
    return None


def lower_control_check(
    robot: SomeSubstitutionsType,
    config: SomeSubstitutionsType,
    policy: SomeSubstitutionsType,
    sim: SomeSubstitutionsType,
    condition: Condition | None = None,
) -> OpaqueFunction:
    """Return a launch action raising 'golem_control: not starting: <reason>' on refusal."""
    def check(context: LaunchContext) -> list:
        """Raise RuntimeError before starting any node if configuration is refused."""
        def text(value: SomeSubstitutionsType) -> str:
            """Return substitution text in context."""
            return perform_substitutions(context, normalize_to_list_of_substitutions(value))

        refusal = lower_control_refusal(
            text(robot),
            text(config),
            text(policy),
            sim=evaluate_condition_expression(context, normalize_to_list_of_substitutions(sim)),
            domain=int(os.environ.get('ROS_DOMAIN_ID') or 0),
        )
        if refusal is not None:
            raise RuntimeError(f'golem_control: not starting: {refusal}')
        return []

    return OpaqueFunction(function=check, condition=condition)


def verified_start_check(
    sim: SomeSubstitutionsType,
    start_position_verified: SomeSubstitutionsType,
) -> OpaqueFunction:
    """Return a launch action refusing a real robot whose start pose nobody has verified."""
    def check(context: LaunchContext) -> list:
        """Raise RuntimeError before starting any node on an unverified real robot."""
        def flag(value: SomeSubstitutionsType) -> bool:
            """Return substitution value in context as a boolean."""
            return evaluate_condition_expression(
                context, normalize_to_list_of_substitutions(value))

        if not flag(sim) and not flag(start_position_verified):
            raise RuntimeError(
                'golem_control: not starting: on a real robot the legs move to the pre-pose as '
                'soon as golem_safety relays. Support the robot, check its start pose and pass '
                'start_position_verified:=true'
            )
        return []

    return OpaqueFunction(function=check)
