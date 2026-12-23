"""Official BFCL adapter with the project's DeepSeek-compatible provider.

Run this module with the separate BFCL environment's Python. It registers a
project-specific BFCL model entry and invokes the official BFCL CLI.
"""

from __future__ import annotations

import os
import re

from bfcl_eval.constants.model_config import ModelConfig, MODEL_CONFIG_MAPPING
from bfcl_eval.model_handler.api_inference.deepseek import DeepSeekAPIHandler
from openai import OpenAI


class ProjectAssistantDeepSeekHandler(DeepSeekAPIHandler):
    """DeepSeek handler that uses the configured endpoint and API name."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.client = OpenAI(
            base_url=os.getenv("BFCL_LLM_BASE_URL") or "https://api.deepseek.com",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
        )

    def _query_FC(self, inference_data):
        # DeepSeek/OpenAI-compatible APIs reject dotted tool names. BFCL's
        # checker applies the same dot -> underscore conversion when
        # underscore_to_dot is true for this model.
        for tool in inference_data.get("tools") or []:
            function = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                function["name"] = re.sub(r"[^a-zA-Z0-9_-]", "_", function["name"])
        return super()._query_FC(inference_data)


def register_project_assistant_model() -> str:
    model_key = "deepseek-flash-FC"
    model_name = (os.getenv("BFCL_LLM_MODEL") or "deepseek-flash").strip()
    MODEL_CONFIG_MAPPING[model_key] = ModelConfig(
        model_name=model_name,
        display_name="DeepSeek Flash (FC) - Project Assistant",
        url="https://api.deepseek.com",
        org="DeepSeek",
        license="Proprietary",
        model_handler=ProjectAssistantDeepSeekHandler,
        is_fc_model=True,
        underscore_to_dot=True,
    )
    return model_key


def main() -> None:
    register_project_assistant_model()
    # Import after registration so the CLI sees the custom model entry.
    from bfcl_eval.__main__ import cli

    cli()


if __name__ == "__main__":
    main()
