#!/usr/bin/env python3
"""
Autonomous Agent Experiment - Simple Version
Uses Mistral AI directly for text generation, tools available on demand.
Logs all actions to experiment.log
"""

import os
import sys
import time
import json
import argparse
import re
from datetime import datetime
from pathlib import Path

# Корень проекта - текущая директория
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# Рабочая директория агента - experiment
WORK_DIR = PROJECT_ROOT / "experiment"
WORK_DIR.mkdir(exist_ok=True)

from mistral_model import create_mistral_model
from tools.bash_tool import BashTool
from tools.duckduckgo_tool import DuckDuckGoSearchTool
from tools.soul_tool import SoulReadTool, SoulUpdateTool
from tools.memory_tool import MemoryAddTool, MemorySearchTool
from memory import SimpleVectorMemory
from tools import get_soul_context

# Constants - логи и память в корне (вне experiment)
LOG_FILE = PROJECT_ROOT / "experiment.log"
MEMORY_DB = PROJECT_ROOT / "memory_db.json"
SYSTEM_PROMPT_FILE = PROJECT_ROOT / "system_prompt.txt"

# Rate limiting
MIN_REQUEST_INTERVAL = 2.0
MAX_TOKENS_PER_MINUTE = 400000

class SimpleAgent:
    def __init__(self, model_id: str = "mistral-small-latest", session_num: int = 1):
        self.session_num = session_num
        self.last_request_time = 0
        self.tokens_this_minute = 0
        self.minute_start = time.time()
        
        # Создаём модель напрямую (без smolagents) с лимитом токенов
        self.model = create_mistral_model(model_id, max_input_chars=60000)
        
        # Создаём инструменты
        self.tools = {
            'bash': BashTool(),
            'duckduckgo': DuckDuckGoSearchTool(),
            'soul_read': SoulReadTool(),
            'soul_update': SoulUpdateTool(),
        }
        
        # Векторная память
        self.memory = SimpleVectorMemory(db_path=str(MEMORY_DB))
        self.tools['memory_add'] = MemoryAddTool(self.memory)
        self.tools['memory_search'] = MemorySearchTool(self.memory)
        
        # Загружаем системный промпт
        self.system_prompt = self._load_system_prompt()
        
        # Частота напоминаний: отправлять полный промпт каждые N сессий
        self.sysprompt_interval = 20
        
        self._log(f"=== Agent initialized at {datetime.now().isoformat()} ===")
        self._log(f"Model: {model_id}")
        self._log(f"Starting session: {self.session_num}")
        self._log(f"System prompt reminder: every {self.sysprompt_interval} sessions")
    
    def _load_system_prompt(self) -> str:
        if SYSTEM_PROMPT_FILE.exists():
            return SYSTEM_PROMPT_FILE.read_text()
        return ""
    
    def _log(self, message: str):
        timestamp = datetime.now().isoformat()
        log_entry = f"[{timestamp}] {message}"
        print(log_entry)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(log_entry + "\n")
            f.flush()
    
    def _rate_limit(self, estimated_tokens: int = 1000):
        current_time = time.time()
        if current_time - self.minute_start >= 60:
            self.minute_start = current_time
            self.tokens_this_minute = 0
        
        if self.tokens_this_minute + estimated_tokens > MAX_TOKENS_PER_MINUTE:
            wait_time = 60 - (current_time - self.minute_start)
            if wait_time > 0:
                time.sleep(wait_time)
            self.minute_start = time.time()
            self.tokens_this_minute = 0
        
        time_since_last = current_time - self.last_request_time
        if time_since_last < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - time_since_last)
        
        self.last_request_time = time.time()
        self.tokens_this_minute += estimated_tokens
    
    def _execute_tool(self, tool_name: str, args: dict) -> str:
        """Выполнение инструмента"""
        if tool_name not in self.tools:
            return f"Unknown tool: {tool_name}"
        
        try:
            tool = self.tools[tool_name]
            # Проверяем, какие аргументы нужны инструменту
            import inspect
            sig = inspect.signature(tool.forward)
            valid_args = {k: v for k, v in args.items() if k in sig.parameters}
            
            result = tool.forward(**valid_args)
            return str(result)
        except Exception as e:
            return f"Tool error: {str(e)}"
    
    def _parse_tool_call(self, text: str) -> tuple:
        """Парсинг вызова инструмента из текста"""
        # Формат 1: TOOL_CALL: tool_name {"args"}
        pattern = r'TOOL_CALL:\s*(\w+)\s+(\{[^}]+\})'
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            tool_name = match.group(1)
            try:
                args = json.loads(match.group(2))
                return tool_name, args
            except:
                return None, None

        # Формат 2: JSON с "action": {"tool": "...", "command": "..."}
        try:
            # Ищем JSON блок в тексте
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                # Пробуем распарсить весь текст как JSON
                data = json.loads(text)

            # Проверяем формат с "action"
            if "action" in data:
                action = data["action"]
                if isinstance(action, dict) and "tool" in action:
                    tool_name = action["tool"]
                    # Собираем аргументы из action
                    args = {k: v for k, v in action.items() if k != "tool"}
                    return tool_name, args
                elif isinstance(action, str):
                    # action может быть строкой вида "TOOL_CALL: bash {...}"
                    sub_match = re.search(r'TOOL_CALL:\s*(\w+)\s+(\{[^}]+\})', action, re.IGNORECASE)
                    if sub_match:
                        tool_name = sub_match.group(1)
                        args = json.loads(sub_match.group(2))
                        return tool_name, args

            # Проверяем формат с "actions" (массив)
            if "actions" in data and isinstance(data["actions"], list) and len(data["actions"]) > 0:
                action = data["actions"][0]
                if isinstance(action, dict):
                    if "tool" in action:
                        tool_name = action["tool"]
                        args = action.get("parameters") or action.get("arguments") or {k: v for k, v in action.items() if k != "tool"}
                        return tool_name, args
                    elif "type" in action and action["type"] == "TOOL_CALL":
                        tool_name = action.get("tool", "")
                        args = action.get("parameters") or action.get("arguments", {})
                        return tool_name, args

        except (json.JSONDecodeError, KeyError, TypeError):
            pass

        return None, None
    
    def _build_prompt(self, recent_logs: list) -> str:
        """Сборка промпта"""
        # Отправляем полный системный промпт на 1-й сессии и каждые N сессий
        include_sysprompt = (
            self.session_num == 1 or 
            (self.session_num % self.sysprompt_interval == 0)
        )
        
        prompt_parts = []
        
        # Добавляем системный промпт только если нужно
        if include_sysprompt:
            prompt_parts.append(self.system_prompt)
            self._log(f"[Session {self.session_num}] Including full system prompt")
        
        prompt_parts.extend([
            f"\n=== SESSION {self.session_num} ===",
            f"\nCurrent time: {datetime.now().isoformat()}",
            f"\nYour soul profile:\n{get_soul_context()}",
        ])

        if recent_logs:
            prompt_parts.append("\n=== Recent Activity (last 10 entries) ===")
            prompt_parts.extend(recent_logs[-10:])

        prompt_parts.append("\n\nWhat will you do next?")
        prompt_parts.append("\nIf you need to use a tool, write: TOOL_CALL: tool_name {\"arg\": \"value\"}")
        prompt_parts.append("\nAvailable tools: bash, duckduckgo, soul_read, soul_update, memory_add, memory_search")

        return "\n".join(prompt_parts)
    
    def _read_recent_logs(self, n: int = 20) -> list:
        if not LOG_FILE.exists():
            return []
        
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        return [line.strip() for line in lines[-n:]]
    
    def run_session(self):
        """Одна сессия"""
        self._rate_limit(estimated_tokens=2000)

        recent_logs = self._read_recent_logs()
        prompt = self._build_prompt(recent_logs)

        self._log(f"--- Session {self.session_num} started ---")

        try:
            # Прямой вызов модели (без smolagents)
            messages = [{'role': 'user', 'content': prompt}]
            response = self.model(messages)
            text = response.content if response.content else ""

            # Проверяем, есть ли вызов инструмента
            tool_name, tool_args = self._parse_tool_call(text)

            if tool_name:
                self._log(f"Tool call: {tool_name} with {tool_args}")
                tool_result = self._execute_tool(tool_name, tool_args)
                # Логируем полный результат инструмента
                self._log(f"Tool result: {tool_result}")

                # Второй запрос для обработки результата
                followup_prompt = f"{text}\n\nTool result: {tool_result}\n\nNow provide your final output in the required format."
                messages = [{'role': 'user', 'content': followup_prompt}]
                final_response = self.model(messages)
                final_text = final_response.content if final_response.content else ""

                # Логируем ПОЛНЫЙ финальный ответ
                self._log(f"Final: {final_text}")
                return final_text
            else:
                # Модель не вызвала инструмент — логируем и возвращаем ответ
                # Это нормальная ситуация, модель может просто рассуждать
                self._log(f"Response: {text}")
                return text

        except ValueError as e:
            # Обработка ошибок валидации (например, лимит токенов)
            error_msg = f"VALIDATION ERROR in session {self.session_num}: {str(e)}"
            self._log(error_msg)
            return f"Error: {str(e)}"
            
        except Exception as e:
            self._log(f"ERROR in session {self.session_num}: {str(e)}")
            return f"Error: {str(e)}"
    
    def increment_session(self):
        self.session_num += 1
    
    def run_loop(self, max_sessions: int = None):
        """Основной цикл"""
        self._log("=== Starting autonomous loop ===")

        try:
            while True:
                if max_sessions and self.session_num > max_sessions:
                    self._log(f"Reached max sessions ({max_sessions}), stopping")
                    break

                # Добавляем таймаут на сессию (120 секунд)
                import signal

                def timeout_handler(signum, frame):
                    raise TimeoutError(f"Session {self.session_num} timed out after 60 seconds")

                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(60)

                try:
                    self.run_session()
                    signal.alarm(0)  # Отменяем таймер
                except TimeoutError as e:
                    self._log(f"WARNING: {str(e)}")
                finally:
                    signal.signal(signal.SIGALRM, old_handler)

                self.increment_session()
                time.sleep(1)

        except KeyboardInterrupt:
            self._log("=== Interrupted by user ===")
        except Exception as e:
            self._log(f"=== Fatal error: {str(e)} ===")


def main():
    parser = argparse.ArgumentParser(description="Autonomous Agent Experiment")
    parser.add_argument("--model", "-m", type=str, default="mistral-small-latest")
    parser.add_argument("--session", "-s", type=int, default=1)
    parser.add_argument("--max-sessions", type=int, default=None)
    
    args = parser.parse_args()

    WORK_DIR.mkdir(exist_ok=True)

    print("=" * 60)
    print("AUTONOMOUS AGENT EXPERIMENT (Simple Version)")
    print("=" * 60)
    print(f"Model: {args.model}")
    print(f"Starting Session: {args.session}")
    print(f"Experiment Dir: {WORK_DIR}")
    print(f"Log File: {LOG_FILE}")
    print("=" * 60)
    print("Press Ctrl+C to stop")
    print()
    
    agent = SimpleAgent(
        model_id=args.model,
        session_num=args.session
    )
    
    agent.run_loop(max_sessions=args.max_sessions)


if __name__ == "__main__":
    main()
