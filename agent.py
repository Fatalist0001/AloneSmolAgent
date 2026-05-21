import requests
from smolagents import ToolCallingAgent
from model import create_model
from tools import BashTool, DuckDuckGoSearchTool, QwenTool, create_memory_tools, create_soul_tools, get_soul_context
from memory import SimpleVectorMemory

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant with access to tools, long-term memory, and a personality profile (SOUL).

Available tools:
- bash: Execute bash commands
- duckduckgo: Search the internet using DuckDuckGo
- memory_add: Save IMPORTANT information to long-term memory (facts, preferences, key details the user explicitly asks to remember)
- memory_search: Search for information in long-term memory
- soul_update: Update the personality profile (user name, language, preferences, important facts)
- soul_read: Read the current personality profile
- qwen: Call Qwen model via Ollama for complex tasks

IMPORTANT RULES:
1. Use memory_add ONLY for important facts the user explicitly asks to remember (e.g., "remember that...", "save this:...")
2. Use soul_update when user shares personal preferences (language, tone, name) or important facts about themselves
3. For context within this conversation, rely on the conversation history provided in the prompt
4. Use memory_search when user asks about something they mentioned before in PREVIOUS sessions
5. Always follow the language and tone preferences from the SOUL profile when responding
6. Use qwen tool ONLY when user explicitly asks to use qwen/ollama model for complex tasks
"""


class SessionMemory:
    """
    Кратковременная память для хранения контекста сессии с автоматическим саммари.

    Когда количество сообщений превышает max_messages, старые сообщения
    сжимаются в краткое саммари через LLM, чтобы сохранить контекст.
    """

    def __init__(self, max_messages: int = 8, summary_model=None):
        self.max_messages = max_messages
        self.messages: list[dict] = []
        self.summary: str = ""  # Саммари предыдущей части диалога
        self.summary_model = summary_model

    def add(self, role: str, content: str):
        """Добавление сообщения в историю сессии"""
        self.messages.append({"role": role, "content": content})

        # Если превышен лимит — создаём саммари
        if len(self.messages) > self.max_messages:
            self._summarize_and_trim()

    def _summarize_and_trim(self):
        """Создание саммари старых сообщений и обрезка"""
        # Берём первые half сообщений для саммари
        half = len(self.messages) // 2
        to_summarize = self.messages[:half]
        remaining = self.messages[half:]

        # Формируем текст для саммари (просто диалог)
        context = "\n".join([f"{m['role']}: {m['content']}" for m in to_summarize])

        # Создаём саммари через модель
        new_summary = self._create_summary(context)

        # Обновляем саммари
        if self.summary:
            self.summary = f"{self.summary}\n\n{new_summary}"
        else:
            self.summary = new_summary

        # Оставляем только новые сообщения
        self.messages = remaining

    def _create_summary(self, context: str) -> str:
        """Создание краткого саммари через LLM"""
        if self.summary_model:
            try:
                result = self.summary_model(context)
                return f"[Earlier conversation summary]: {result}"
            except Exception as e:
                # Фолбэк: просто сохраняем факт саммари
                lines = context.split('\n')
                return f"[Earlier conversation: {len(lines)} messages summarized]"
        else:
            # Без модели — просто сохраняем факт саммари
            return "[Earlier conversation]"

    def get_context(self) -> str:
        """Получение полного контекста сессии (саммари + последние сообщения)"""
        parts = []

        if self.summary:
            parts.append(self.summary)

        if self.messages:
            lines = []
            for msg in self.messages:
                lines.append(f"{msg['role']}: {msg['content']}")
            parts.append("\n".join(lines))

        return "\n".join(parts) if parts else ""

    def clear(self):
        """Очистка истории сессии"""
        self.messages = []
        self.summary = ""


def _summarize_with_ollama(text: str, model: str = "qwen2.5-coder:1.5b") -> str:
    """Прямой вызов Ollama API для суммаризации (локальная модель)"""
    prompt = f"""Read this conversation and extract KEY FACTS only:
- Names of people
- Locations (cities, countries)
- Jobs/professions
- Technologies mentioned
- Hobbies/preferences

Write a 2-3 sentence summary with these facts.

Conversation:
{text}

Summary:"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60
        )
        response.raise_for_status()
        return response.json()["response"].strip()
    except Exception as e:
        return f"[Summary unavailable: {str(e)}]"


def _summarize_with_google(text: str, model: str = "gemma-3-27b-it") -> str:
    """Создание саммари через Google AI API"""
    from google_model import create_google_model
    
    prompt = f"""Read this conversation and extract KEY FACTS only:
- Names of people
- Locations (cities, countries)
- Jobs/professions
- Technologies mentioned
- Hobbies/preferences

Write a 2-3 sentence summary with these facts.

Conversation:
{text}

Summary:"""
    
    try:
        model_instance = create_google_model(model)
        return model_instance(prompt)
    except Exception as e:
        return f"[Summary unavailable: {str(e)}]"


def create_agent(
    memory_db: str = "memory_db.json",
    system_prompt: str = None,
    session_memory: SessionMemory = None,
    model_id: str = None,
    provider: str = "ollama"
):
    # Создаём модель в зависимости от провайдера
    if provider == "google":
        from google_model import create_google_model
        model = create_google_model(model_id or "gemma-3-27b-it")
    elif provider == "mistral":
        from mistral_model import create_mistral_model
        model = create_mistral_model(model_id or "mistral-small-latest")
    else:
        # Ollama по умолчанию
        if model_id:
            from smolagents import LiteLLMModel
            model = LiteLLMModel(
                model_id=f"ollama/{model_id}" if not model_id.startswith("ollama/") else model_id,
                api_base="http://localhost:11434"
            )
        else:
            model = create_model()

    # Векторная память для RAG (долговременная)
    vector_memory = SimpleVectorMemory(db_path=memory_db)

    # Инструменты памяти
    memory_tools = create_memory_tools(vector_memory)

    # Инструменты SOUL
    soul_tools = create_soul_tools()

    # Получаем контекст SOUL для промпта
    soul_context = get_soul_context()

    # Формируем системный промпт
    base_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
    base_prompt = f"{soul_context}\n\n{base_prompt}"

    # Добавляем контекст сессии
    if session_memory:
        session_context = session_memory.get_context()
        if session_context:
            base_prompt += f"\n\n=== CONVERSATION HISTORY (current session) ===\n{session_context}\n=== END OF HISTORY ===\n"

    # Создаём агента с системным промптом
    prompt_templates = {
        "system_prompt": base_prompt,
        "planning": {
            "initial_plan": "",
            "update_plan_pre_messages": "",
            "update_plan_post_messages": ""
        },
        "managed_agent": {
            "task": "",
            "report": ""
        },
        "final_answer": {
            "pre_messages": "",
            "post_messages": ""
        }
    }

    all_tools = [BashTool(), DuckDuckGoSearchTool(), QwenTool()] + memory_tools + soul_tools
    
    agent = ToolCallingAgent(
        tools=all_tools,
        model=model,
        max_steps=3,
        prompt_templates=prompt_templates
    )
    
    # Для Google AI и Mistral передаём описание инструментов в модель
    if provider in ["google", "mistral"] and hasattr(model, 'set_tools'):
        model.set_tools(all_tools)

    # Сохраняем ссылку на векторную память
    agent.vector_memory = vector_memory

    return agent
