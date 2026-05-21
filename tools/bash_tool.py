import subprocess
from smolagents import Tool


class BashTool(Tool):
    name = "bash"
    description = "Execute bash commands in the system terminal"

    inputs = {
        "command": {"type": "string", "description": "bash command"}
    }

    output_type = "string"

    def forward(self, command: str):
        try:
            result = subprocess.check_output(
                command, shell=True, stderr=subprocess.STDOUT, timeout=7
            )
            return result.decode()
        except subprocess.CalledProcessError as e:
            return e.output.decode()
