from abc import ABC, abstractmethod
from typing import List, Dict, Any


class LLMService(ABC):
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]]) -> str:
        ...

    @abstractmethod
    def chat_with_tools(self, messages: List[Dict[str, str]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ...
