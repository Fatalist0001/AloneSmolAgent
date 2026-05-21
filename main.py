import argparse
from agent import create_agent, SessionMemory, _summarize_with_ollama
from tools import get_soul_context


def main():
    parser = argparse.ArgumentParser(description="SmolAgent — AI assistant with tools and memory")
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="qwen2.5-coder:1.5b",
        help="Model to use (default: qwen2.5-coder:1.5b)"
    )
    parser.add_argument(
        "--summary-model",
        type=str,
        default="qwen2.5-coder:1.5b",
        help="Model for session summarization (default: qwen2.5-coder:1.5b)"
    )
    parser.add_argument(
        "--memory-db",
        type=str,
        default="memory_db.json",
        help="Path to memory database (default: memory_db.json)"
    )
    parser.add_argument(
        "--max-messages",
        type=int,
        default=8,
        help="Max messages in session memory before summarization (default: 8)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["ollama", "google", "mistral"],
        default="ollama",
        help="AI provider for summarization (default: ollama)"
    )
    
    args = parser.parse_args()
    
    # Выбираем функцию для саммари в зависимости от провайдера
    if args.provider == "google":
        from agent import _summarize_with_google
        summary_func = lambda text: _summarize_with_google(text, args.summary_model)
    else:
        summary_func = lambda text: _summarize_with_ollama(text, args.summary_model)
    
    # Создаём память сессии
    session_memory = SessionMemory(
        max_messages=args.max_messages,
        summary_model=summary_func
    )
    
    # Создаём агента с указанной моделью и провайдером
    agent = create_agent(
        memory_db=args.memory_db,
        session_memory=session_memory,
        model_id=args.model,
        provider=args.provider
    )
    
    # Показываем текущий профиль
    print("=== Current SOUL ===")
    print(get_soul_context())
    print(f"\nModel: {args.model}")
    print(f"Summary Model: {args.summary_model} ({args.provider})")
    print(f"Memory DB: {args.memory_db}")
    print("Agent started. Type 'exit' or 'quit' to stop.\n")
    
    while True:
        task = input(">> ")
        
        if task.lower() in ("exit", "quit"):
            break
        
        # Добавляем запрос пользователя в историю сессии
        session_memory.add("User", task)
        
        # Получаем ответ
        response = agent.run(task)
        
        # Добавляем ответ в историю сессии
        session_memory.add("Assistant", str(response))
        
        print(response)
        print()


if __name__ == "__main__":
    main()
