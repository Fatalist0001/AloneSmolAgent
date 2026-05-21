import subprocess
from smolagents import Tool


class QwenTool(Tool):
    """Call Qwen model via Ollama CLI for complex tasks"""
    name = "qwen"
    description = "Call Qwen model directly for complex reasoning, coding, or analysis tasks. Use ONLY when user explicitly asks to use qwen/ollama model."

    inputs = {
        "prompt": {
            "type": "string",
            "description": "The prompt to send to Qwen model"
        },
        "model": {
            "type": "string",
            "description": "Model name (default: qwen2.5-coder:1.5b)",
            "default": "qwen2.5-coder:1.5b",
            "nullable": True
        }
    }

    output_type = "string"

    def forward(self, prompt: str, model: str = "qwen2.5-coder:1.5b") -> str:
        try:
            result = subprocess.run(
                ["ollama", "run", model, prompt],
                capture_output=True,
                text=True,
                timeout=120
            )
            if result.returncode != 0:
                return f"Error: {result.stderr}"
            return result.stdout.strip()
        except subprocess.TimeoutExpired:
            return "Error: Request timed out (120s limit)"
        except FileNotFoundError:
            return "Error: ollama command not found. Make sure Ollama is installed."
        except Exception as e:
            return f"Error: {str(e)}"
