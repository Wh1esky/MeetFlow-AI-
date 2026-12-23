from openai import OpenAI


class OpenAICompatibleLLM:
    """Any endpoint that speaks the OpenAI chat completions API.

    Covers OpenAI, OpenRouter, Groq, Together, Fireworks, Mistral, Cerebras,
    Anthropic and Gemini compatibility endpoints, and local servers such as
    Ollama, LM Studio, vLLM and llama.cpp.
    """

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.2, max_tokens: int = 4000, timeout: int = 300):
        if not base_url:
            raise RuntimeError("No LLM base URL configured. Set one in Settings → LLM provider.")
        if not model:
            raise RuntimeError("No LLM model configured. Set one in Settings → LLM provider.")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(
            base_url=base_url, api_key=api_key or "not-needed", timeout=timeout, max_retries=3
        )

    def complete_with_usage(self, system: str, user: str) -> tuple[str, dict]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if not response.choices:
            raise RuntimeError("The LLM returned no choices.")
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise RuntimeError("The LLM returned an empty response.")
        usage = getattr(response, "usage", None)
        details = getattr(usage, "prompt_tokens_details", None) if usage else None
        return content, {
            "requests": 1,
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0)
            if usage else 0,
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0)
            if usage else 0,
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0)
            if usage else 0,
            "cache_read_tokens": int(
                getattr(details, "cached_tokens", 0) or 0
            ) if details else 0,
            "cache_write_tokens": 0,
        }

    def complete(self, system: str, user: str) -> str:
        content, _ = self.complete_with_usage(system, user)
        return content

    def check(self) -> str:
        reply = self.complete("Reply with the single word OK.", "ping")
        return f"Model {self.model} responded: {reply[:60]}"
