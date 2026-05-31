# tests/test_llm_adapter.py
import pytest
from backend.llm.base import LLMService
from backend.llm.deepseek import DeepSeekService
from backend.llm.ollama import OllamaService
from backend.config import LLMConfig


class TestLLMServiceABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            LLMService()

    def test_subclass_must_implement_chat(self):
        class BadService(LLMService):
            pass
        with pytest.raises(TypeError):
            BadService()

    def test_subclass_must_implement_chat_with_tools(self):
        class PartialService(LLMService):
            def chat(self, messages):
                pass
        with pytest.raises(TypeError):
            PartialService()


class TestDeepSeekService:
    def test_init_stores_config(self):
        cfg = LLMConfig(
            deepseek_api_key="sk-test",
            deepseek_base_url="https://test.api.com/v1",
            deepseek_model="test-model",
            temperature=0.5,
        )
        svc = DeepSeekService(cfg)
        assert svc.api_key == "sk-test"
        assert svc.base_url == "https://test.api.com/v1"
        assert svc.model == "test-model"
        assert svc.temperature == 0.5

    def test_chat_formats_messages(self, mocker):
        mock_openai = mocker.patch("backend.llm.deepseek.OpenAI")
        mock_client = mock_openai.return_value
        mock_response = mocker.MagicMock()
        mock_response.choices = [mocker.MagicMock()]
        mock_response.choices[0].message.content = "你好，请问有什么症状？"
        mock_client.chat.completions.create.return_value = mock_response

        cfg = LLMConfig(deepseek_api_key="sk-test")
        svc = DeepSeekService(cfg)
        result = svc.chat([{"role": "user", "content": "我头痛"}])

        assert result == "你好，请问有什么症状？"
        mock_client.chat.completions.create.assert_called_once()
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args["model"] == "deepseek-chat"
        assert call_args["messages"][0]["content"] == "我头痛"

    def test_chat_with_tools_includes_tool_definitions(self, mocker):
        mock_openai = mocker.patch("backend.llm.deepseek.OpenAI")
        mock_client = mock_openai.return_value
        mock_response = mocker.MagicMock()
        mock_choice = mocker.MagicMock()
        mock_choice.message.content = None
        mock_func = mocker.MagicMock(arguments='{"query": "头痛发热"}')
        mock_func.name = "search_guidelines"
        mock_choice.message.tool_calls = [
            mocker.MagicMock(id="call_1", function=mock_func)
        ]
        mock_response.choices = [mock_choice]
        mock_client.chat.completions.create.return_value = mock_response

        cfg = LLMConfig(deepseek_api_key="sk-test")
        svc = DeepSeekService(cfg)
        tools = [{"type": "function", "function": {"name": "search_guidelines", "description": "search guidelines"}}]
        result = svc.chat_with_tools([{"role": "user", "content": "头痛"}], tools)

        assert len(result) == 1
        assert result[0]["name"] == "search_guidelines"
        assert result[0]["args"] == {"query": "头痛发热"}


class TestOllamaService:
    def test_init_stores_config(self):
        cfg = LLMConfig(
            provider="ollama",
            ollama_base_url="http://localhost:11434/v1",
            ollama_model="custom-model",
            temperature=0.1,
        )
        svc = OllamaService(cfg)
        assert svc.base_url == "http://localhost:11434/v1"
        assert svc.model == "custom-model"

    def test_chat_formats_messages(self, mocker):
        mock_openai = mocker.patch("backend.llm.ollama.OpenAI")
        mock_client = mock_openai.return_value
        mock_response = mocker.MagicMock()
        mock_response.choices = [mocker.MagicMock()]
        mock_response.choices[0].message.content = "回答"
        mock_client.chat.completions.create.return_value = mock_response

        cfg = LLMConfig(provider="ollama")
        svc = OllamaService(cfg)
        result = svc.chat([{"role": "user", "content": "test"}])

        assert result == "回答"
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args["model"] == "qwen-medical:1.6b"
