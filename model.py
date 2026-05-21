from smolagents import LiteLLMModel
from dotenv import load_dotenv
import os

# Загрузка переменных окружения
load_dotenv()


def create_model(
    model_id: str = None,
    api_base: str = "http://localhost:11434"
):
    """
    Создание модели для smolagents.
    
    Args:
        model_id: ID модели (по умолчанию из env или qwen2.5-coder:1.5b)
        api_base: Базовый URL API (для Ollama: http://localhost:11434)
    
    Returns:
        LiteLLMModel instance
    
    Примеры:
        # Ollama (локально)
        create_model("qwen2.5-coder:1.5b")
        create_model("qwen2.5:7b")
        create_model("llama3.2:3b")
        
        # Google AI (через LiteLLM)
        create_model("gemini/gemini-2.0-flash")
    """
    # Получаем модель из env или используем дефолт
    if model_id is None:
        model_id = os.getenv("MODEL_ID", "qwen2.5-coder:1.5b")
    
    # Добавляем префикс ollama/ если не указан другой провайдер
    if not any(model_id.startswith(p) for p in ["gemini/", "groq/", "anthropic/", "openai/"]):
        model_id = f"ollama/{model_id}"
    
    return LiteLLMModel(
        model_id=model_id,
        api_base=api_base
    )
