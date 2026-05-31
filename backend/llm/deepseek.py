from typing import List, Dict, Any
from openai import OpenAI
from backend.llm.base import LLMService
from backend.config import LLMConfig


class DeepSeekService(LLMService):
    def __init__(self, config: LLMConfig):
        self.api_key = config.deepseek_api_key
        self.base_url = config.deepseek_base_url
        self.model = config.deepseek_model
        self.temperature = config.temperature
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(self, messages: List[Dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response.choices[0].message.content or ""

    def chat_with_tools(self, messages: List[Dict[str, str]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
        )
        choice = response.choices[0]
        if choice.message.tool_calls:
            import json
            return [
                {
                    "name": tc.function.name,
                    "args": json.loads(tc.function.arguments),
                    "id": tc.id,
                }
                for tc in choice.message.tool_calls
            ]
        return []
