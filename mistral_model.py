from mistralai.client import Mistral
from smolagents.models import ChatMessage, MessageRole
from dotenv import load_dotenv
import os
import json
import re
from typing import List

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")


class MistralModel:
    """
    Модель Mistral AI для использования с smolagents.
    Поддерживает tool calling через описание инструментов в промпте.
    
    Доступные модели (free tier):
    - mistral-small-latest (быстрая, для простых задач)
    - mistral-medium-latest (баланс скорости и качества)
    - mistral-large-latest (самая мощная)
    - codestral-latest (для кодинга)
    - ministral-8b-latest (лёгкая)
    """
    
    # Лимиты входных данных
    MAX_INPUT_CHARS = 60000  # Максимум символов на вход (примерно 10000 токенов)
    MAX_TOKENS = 10000  # Максимум токенов на вход для безопасности
    
    def __init__(self, model_id: str = "mistral-small-latest", max_input_chars: int = 60000, **kwargs):
        self.model_id = model_id
        self.api_key = MISTRAL_API_KEY
        self.max_input_chars = max_input_chars or self.MAX_INPUT_CHARS
        self._last_chat_message = None
        self._tools_description = ""
        self._tools = []
    
    def set_tools(self, tools: List):
        """Устанавливает доступные инструменты и добавляет их описание в промпт"""
        self._tools = tools
        self._tools_description = self._format_tools_description(tools)
    
    def _format_tools_description(self, tools: List) -> str:
        """Форматирует описание инструментов для промпта"""
        lines = ["You have access to the following tools:"]
        for tool in tools:
            name = getattr(tool, 'name', 'unknown')
            desc = getattr(tool, 'description', 'No description')
            inputs = getattr(tool, 'inputs', {})
            
            lines.append(f"\n### {name}")
            lines.append(f"Description: {desc}")
            if inputs:
                lines.append("Inputs:")
                for key, val in inputs.items():
                    if isinstance(val, dict):
                        dtype = val.get('type', 'string')
                        ddesc = val.get('description', '')
                        lines.append(f"  - {key} ({dtype}): {ddesc}")
        
        lines.append("\nTo use a tool, respond with a JSON object:")
        lines.append('{"name": "tool_name", "arguments": {"arg1": "value1", ...}}')
        
        return "\n".join(lines)
    
    def __call__(self, messages: list, **kwargs):
        return self.generate(messages, **kwargs)
    
    def generate(self, messages: list, **kwargs):
        """Генерация ответа с поддержкой tool calls"""
        if not self.api_key:
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content="Error: MISTRAL_API_KEY not configured"
            )
        
        try:
            # Преобразуем ChatMessage в dict если нужно
            processed_messages = []
            total_chars = 0
            for msg in messages:
                if hasattr(msg, 'content') and hasattr(msg, 'role'):
                    content = msg.content
                    if isinstance(content, list):
                        content = ' '.join([c.get('text', '') for c in content if isinstance(c, dict)])
                    elif isinstance(content, dict):
                        content = content.get('text', '')
                    role_str = str(msg.role).lower() if hasattr(msg.role, 'value') else str(msg.role)
                    # Нормализуем роли
                    if 'system' in role_str:
                        role = 'system'
                    elif 'assistant' in role_str:
                        role = 'assistant'
                    else:
                        role = 'user'
                    processed_messages.append({'role': role, 'content': content})
                    total_chars += len(content) if content else 0
                else:
                    processed_messages.append(msg)
                    if isinstance(msg, dict) and 'content' in msg:
                        total_chars += len(msg['content']) if msg['content'] else 0
            
            # ПРОВЕРКА ЛИМИТА ВХОДНЫХ СИМВОЛОВ
            if total_chars > self.max_input_chars:
                error_msg = f"InputTooLong: Prompt has {total_chars} chars, but limit is {self.max_input_chars} chars (~{self.MAX_TOKENS} tokens). Please reduce the input size."
                raise ValueError(error_msg)
            
            # Добавляем описание инструментов к первому user сообщению
            enhanced_messages = []
            tools_added = False
            for i, msg in enumerate(processed_messages):
                content = msg.get("content", "")
                role = msg.get("role", "user")
                
                # Добавляем инструменты к первому user сообщению (не system)
                if role == 'user' and not tools_added and self._tools_description:
                    content = f"{self._tools_description}\n\n{content}"
                    tools_added = True
                
                enhanced_messages.append({
                    "role": role,
                    "content": content
                })
            
            # Вызываем Mistral API через контекстный менеджер (без прокси)
            import httpx
            # Создаём клиент без прокси
            client_kwargs = {"api_key": self.api_key, "timeout_ms": 60000}
            
            # Проверяем, есть ли proxy переменные и игнорируем их
            import os
            proxy_vars = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy', 'NO_PROXY', 'no_proxy']
            original_values = {}
            for var in proxy_vars:
                if var in os.environ:
                    original_values[var] = os.environ.pop(var)
            
            try:
                with Mistral(**client_kwargs) as client:
                    response = client.chat.complete(
                        model=self.model_id,
                        messages=enhanced_messages,
                        stream=False,
                    )
            finally:
                # Восстанавливаем proxy переменные
                for var, val in original_values.items():
                    os.environ[var] = val
            
            answer = response.choices[0].message.content.strip() if response.choices else ""
            
            # Пытаемся распарсить tool call
            tool_calls = self._extract_tool_calls(answer)
            
            if tool_calls:
                self._last_chat_message = ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=None,
                    tool_calls=tool_calls
                )
            else:
                self._last_chat_message = ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=answer
                )
            
            return self._last_chat_message

        except ValueError as e:
            # Пробрасываем ошибки валидации (например, InputTooLong)
            raise
        
        except Exception as e:
            self._last_chat_message = ChatMessage(
                role=MessageRole.ASSISTANT,
                content=f"Error: {str(e)}"
            )
            return self._last_chat_message
    
    def _extract_tool_calls(self, text: str) -> list:
        """Извлекает tool calls из текста ответа"""
        tool_calls = []
        
        # Ищем JSON с name и arguments
        patterns = [
            r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{[^}]+\})\s*\}',
            r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"input"\s*:\s*(\{[^}]+\})\s*\}',
            r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{[^}]*\})\s*\}',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for match in matches:
                try:
                    name = match[0]
                    args_str = match[1].replace("'", '"')
                    args = json.loads(args_str)
                    tool_calls.append({
                        "id": f"call_{hash(text + name)}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args
                        }
                    })
                    break
                except:
                    continue
            
            if tool_calls:
                break
        
        return tool_calls
    
    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        """Парсинг tool calls для совместимости со smolagents"""
        message.role = MessageRole.ASSISTANT
        
        if not message.tool_calls and message.content:
            tool_calls = self._extract_tool_calls(message.content)
            if tool_calls:
                message.tool_calls = tool_calls
                message.content = None
        
        return message


def create_mistral_model(model_id: str = "mistral-small-latest", **kwargs):
    """
    Фабричная функция для создания модели Mistral AI.
    
    Args:
        model_id: ID модели из доступных:
            - mistral-small-latest (быстрая, free tier)
            - mistral-medium-latest (баланс, free tier)
            - mistral-large-latest (мощная, free tier с лимитами)
            - codestral-latest (для кодинга, free tier)
            - ministral-8b-latest (лёгкая, free tier)
    """
    if not MISTRAL_API_KEY:
        raise ValueError("MISTRAL_API_KEY not found in environment variables")
    
    return MistralModel(model_id=model_id, **kwargs)
