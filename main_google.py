import argparse
from google_model import create_google_model
from tools import get_soul_context


def main():
    parser = argparse.ArgumentParser(description="Google AI Agent — Assistant with Gemma/Gemini")
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="gemma-3-27b-it",
        help="Model to use (default: gemma-3-27b-it)"
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Custom system prompt"
    )
    
    args = parser.parse_args()
    
    # Создаём модель Google AI
    model = create_google_model(args.model)
    
    # Получаем контекст SOUL
    soul_context = get_soul_context()
    
    # Системный промпт
    system_prompt = args.system_prompt or f"""{soul_context}

You are a helpful assistant. Follow the user's language preference from the profile above.
Be concise and professional."""
    
    print("=== Google AI Agent ===")
    print(get_soul_context())
    print(f"\nModel: {args.model}")
    print("Agent started. Type 'exit' or 'quit' to stop.\n")
    
    # Простой цикл диалога
    chat = model.client.chats.create(model=args.model)
    
    while True:
        task = input(">> ")
        
        if task.lower() in ("exit", "quit"):
            break
        
        try:
            response = chat.send_message(task)
            result = response.text.strip()
            print(result)
        except Exception as e:
            print(f"Error: {e}")
        
        print()


if __name__ == "__main__":
    main()
