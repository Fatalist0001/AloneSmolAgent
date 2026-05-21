smolagent/
├── .venv/                      # Виртуальное окружение Python
│   └── ...
│
├── tools/                      # Инструменты агента
│   ├── __init__.py            # Экспорт всех инструментов
│   ├── bash_tool.py           # BashTool — выполнение bash-команд
│   ├── curl_tool.py           # CurlTool — HTTP-запросы через curl
│   ├── qwen_tool.py           # QwenTool — вызов Qwen через Ollama CLI
│   ├── memory_tool.py         # MemoryAddTool, MemorySearchTool — долговременная память
│   └── soul_tool.py           # SoulUpdateTool, SoulReadTool — профиль пользователя
│
├── main.py                     # Точка входа: цикл диалога (Ollama)
├── main_google.py              # Точка входа: цикл диалога (Google AI)
├── agent.py                    # Создание агента + SessionMemory (с саммари)
├── model.py                    # LiteLLMModel (Ollama, qwen2.5-coder:1.5b)
├── google_model.py             # GoogleModel (Gemma 3 27B, Gemini 2.0)
├── memory.py                   # SimpleVectorMemory — векторная RAG-память
│
├── .env                        # Переменные окружения (API ключи)
├── .gitignore                  # Игнорируемые файлы
├── activate_venv.sh            # Активация venv
├── SOUL.md                     # Профиль пользователя (имя, язык, предпочтения, факты)
├── PROJECT_STRUCTURE.md        # Этот файл
└── memory_db.json              # Векторная база памяти

=== Архитектура памяти ===

1. SOUL (профиль пользователя):
   - Файл SOUL.md в JSON-формате
   - Хранит: имя, язык, тон, предпочтения, факты
   - Модель обновляет через soul_update
   - Загружается в промпт при каждом запуске

2. Кратковременная (SessionMemory):
   - Последние 8 сообщений сессии в RAM
   - При превышении — саммари через LLM
   - Сохраняет контекст диалога
   - Очищается при выходе

3. Долговременная (SimpleVectorMemory):
   - Векторная БД на Ollama embeddings (embeddinggemma)
   - Семантический поиск (cosine similarity)
   - Для фактов из других сессий
   - Данные в memory_db.json

Запуск:
    source activate_venv.sh && python main.py          # Ollama (qwen2.5-coder:1.5b)
    source activate_venv.sh && python main.py --provider google -m gemma-3-27b-it  # Google AI
    source activate_venv.sh && python main.py --provider mistral -m mistral-small-latest  # Mistral AI

Инструменты:
    - bash         — команды системы
    - duckduckgo   — поиск в интернете
    - qwen         — вызов Qwen/Ollama для сложных задач (только по явному запросу)
    - memory_add   — сохранить в RAG-память
    - memory_search — поиск в RAG-памяти
    - soul_update   — обновить профиль (JSON: {"key": "...", "value": "..."})
    - soul_read     — прочитать профиль

Модели:
    - Ollama: qwen2.5-coder:1.5b, qwen2.5:7b, llama3.2:3b (локально)
    - Google AI: gemma-3-27b-it, gemini-2.0-flash, gemini-2.0-flash-lite
    - Mistral AI: mistral-small-latest, mistral-medium-latest, mistral-large-latest, codestral-latest
