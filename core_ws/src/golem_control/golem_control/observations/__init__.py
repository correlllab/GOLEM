"""Unified observation term registry for ALMI, FAME, Walk, HOMIE, LMG and residual policies."""

from golem_control.observations.registry import (
    ENCODER_KEYS,
    GAIT_FORMS,
    Observation,
    PolicyInput,
    StepData,
    TERMS,
    Term,
    TermContext,
)

__all__ = [
    'ENCODER_KEYS',
    'GAIT_FORMS',
    'Observation',
    'PolicyInput',
    'StepData',
    'TERMS',
    'Term',
    'TermContext',
]
