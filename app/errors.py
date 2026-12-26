"""Domain errors that are safe to map to API responses."""


class CoachError(Exception):
    """Base error with a human-safe message."""


class NotFoundError(CoachError):
    pass


class ConflictError(CoachError):
    pass


class ValidationError(CoachError):
    pass


class LLMError(CoachError):
    pass


class LLMQuotaError(LLMError):
    pass


class BudgetExceeded(LLMError):
    """Per-session hard model-call budget reached; no further provider attempt is allowed."""

    def __init__(self, message: str = "本场模型调用预算已用尽，系统已转入确定性收束。" ):
        super().__init__(message)
