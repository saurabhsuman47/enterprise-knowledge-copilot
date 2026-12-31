from openai import OpenAI

from app.core.config import Settings, get_settings
from app.infrastructure.llm.llm_provider import LLMProvider


class EmptyLLMResponseError(RuntimeError):
    """The provider returned no answer text."""


class OpenAIProvider(LLMProvider):
    def __init__(self, client: OpenAI, model: str, output_limit: int = 512):
        self.client = client
        self.model = model
        self.output_limit = output_limit

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "OpenAIProvider":
        settings = settings or get_settings()
        if not settings.llm_model or not settings.llm_api_key:
            raise ValueError("LLM_MODEL and LLM_API_KEY are required")
        client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_endpoint,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        return cls(client, settings.llm_model, settings.llm_output_limit)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.output_limit,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        if not response.choices:
            raise EmptyLLMResponseError("LLM returned no answer")

        answer = response.choices[0].message.content
        if not answer or not answer.strip():
            raise EmptyLLMResponseError("LLM returned no answer")
        return answer
