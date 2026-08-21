"""
atlas.core.exceptions — Project-wide exception hierarchy.

All Atlas exceptions derive from AtlasError so callers can catch
the entire family with a single ``except AtlasError`` clause.

Hierarchy
---------
AtlasError
├── ConfigValidationError   config values violate constraints
├── TensorShapeError        tensor does not match the frozen convention
└── PhaseNotImplementedError  code from a future phase was accessed
"""


class AtlasError(Exception):
    """Base class for all Atlas framework exceptions."""


class ConfigValidationError(AtlasError):
    """Raised when a configuration value fails its validation constraint.

    Parameters
    ----------
    field:
        Name of the configuration field that failed.
    message:
        Human-readable description of the failure.
    """

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        super().__init__(f"[{field}] {message}")


class TensorShapeError(AtlasError):
    """Raised when a tensor does not conform to the frozen Atlas convention.

    Parameters
    ----------
    tensor_name:
        Logical name of the tensor (e.g. ``"hidden_states"``).
    expected:
        The expected shape description string.
    actual:
        The actual shape observed at runtime.
    """

    def __init__(
        self,
        tensor_name: str,
        expected: str,
        actual: tuple[int, ...],
    ) -> None:
        self.tensor_name = tensor_name
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Tensor '{tensor_name}' has wrong shape. "
            f"Expected {expected}, got {actual}."
        )


class PhaseNotImplementedError(AtlasError):
    """Raised when a component from a future phase is accessed prematurely.

    Parameters
    ----------
    component:
        The name of the component or class that is not yet implemented.
    target_phase:
        The phase number in which this component will be implemented.
    """

    def __init__(self, component: str, target_phase: int) -> None:
        self.component = component
        self.target_phase = target_phase
        super().__init__(
            f"'{component}' is not implemented yet. "
            f"It will be available in Phase {target_phase}."
        )
