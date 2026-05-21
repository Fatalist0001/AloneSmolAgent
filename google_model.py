from google import genai
from google.genai import types
from smolagents.models import ChatMessage, MessageRole
from smolagents.agents import ToolCall
from dotenv import load_dotenv
from typing import List, Optional
import os
import json
import re

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


class GoogleModel:
    """
    Модель Google AI (Gemini/Gemma) для использования с smolagents.
    Поддерживает tool calling через описание инструментов в промпте.
    """
    
    def __init__(self, model_id: str = "gemma-3-27b-it", **kwargs):
        self.model_id = model_id
        self.client = genai.Client(api_key=GOOGLE_API_KEY)
        self._last_chat_message = None
        self.tool_name_key = "name"
        self.tool_arguments_key = "arguments"
        self._tools_description = ""
    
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
        try:
            # Преобразуем ChatMessage в dict если нужно
            processed_messages = []
            for msg in messages:
                if hasattr(msg, 'content') and hasattr(msg, 'role'):
                    # Это ChatMessage объект
                    content = msg.content
                    if isinstance(content, list):
                        # Извлекаем текст из списка
                        content = ' '.join([c.get('text', '') for c in content if isinstance(c, dict)])
                    elif isinstance(content, dict):
                        content = content.get('text', '')
                    processed_messages.append({
                        'role': str(msg.role).lower() if hasattr(msg.role, 'value') else str(msg.role),
                        'content': content
                    })
                else:
                    processed_messages.append(msg)
            
            # Добавляем описание инструментов к первому сообщению
            enhanced_messages = []
            for i, msg in enumerate(processed_messages):
                content = msg.get("content", "")
                if i == 0 and self._tools_description:
                    content = f"{self._tools_description}\n\n{content}"
                enhanced_messages.append({
                    "role": msg.get("role", "user"),
                    "content": content
                })
            
            # Преобразуем в формат Google AI
            contents = []
            for msg in enhanced_messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                g_role = "user" if role in ["user", "User"] else "model"
                contents.append(types.Content(
                    role=g_role,
                    parts=[types.Part(text=content)]
                ))
            
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=contents
            )
            
            answer = response.text.strip()
            
            # Пытаемся распарсить tool call из текста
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
            
        except Exception as e:
            self._last_chat_message = ChatMessage(
                role=MessageRole.ASSISTANT,
                content=f"Error: {str(e)}"
            )
            return self._last_chat_message
    
    def _extract_tool_calls(self, text: str) -> list:
        """Извлекает tool calls из текста ответа. Возвращает список dict для smolagents."""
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
                    # Возвращаем dict в формате smolagents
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
    
    def get_last_chat_message(self):
        return self._last_chat_message


def create_google_model(model_id: str = "gemma-3-27b-it", **kwargs):
    """Фабричная функция для создания модели Google AI."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in environment variables")
    
    return GoogleModel(model_id=model_id, **kwargs)
