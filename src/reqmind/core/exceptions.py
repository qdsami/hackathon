"""Exception hierarchy. Messages are safe to show to the user (never contain secrets)."""


class ReqMindError(Exception):
    """Base class for all expected ReqMind AI errors."""


class ConfigError(ReqMindError):
    """Missing or invalid configuration."""


class MissingAPIKeyError(ConfigError):
    MESSAGE = (
        "Gemini API key not found.\n\n"
        "1. Copy .env.example to .env\n"
        "2. Open .env\n"
        "3. Set GEMINI_API_KEY\n"
        "4. Run the command again"
    )

    def __init__(self) -> None:
        super().__init__(self.MESSAGE)


class DocumentError(ReqMindError):
    """Problems with the input document."""


class UnsupportedFormatError(DocumentError):
    pass


class EmptyDocumentError(DocumentError):
    pass


class CorruptedDocumentError(DocumentError):
    pass


# --- LLM errors -------------------------------------------------------------
class LLMError(ReqMindError):
    """Any failure talking to the model."""

    retryable = False


class LLMAuthError(LLMError):
    """Invalid / revoked API key or no permission for the model."""


class LLMQuotaError(LLMError):
    """Quota exhausted or rate limit hit and retries did not help."""

    retryable = True


class LLMTransientError(LLMError):
    """Network problem, timeout or 5xx — worth retrying."""

    retryable = True


class LLMBadRequestError(LLMError):
    """Request rejected (e.g. unknown model, schema not accepted)."""


class LLMInvalidResponseError(LLMError):
    """Model answered, but the answer does not match the required schema."""
