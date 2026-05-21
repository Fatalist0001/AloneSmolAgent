#!/bin/bash
# Autonomous Agent Experiment - Launcher
# Usage: ./run_experiment.sh [model] [max_sessions]
# Run from the project root directory.

MODEL=${1:-"mistral-small-latest"}
MAX_SESSIONS=${2:-""}

# Determine project root: directory where this script is located
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Activate virtual environment
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Create experiment directory if it doesn't exist
mkdir -p experiment

echo "============================================================"
echo "AUTONOMOUS AGENT EXPERIMENT"
echo "============================================================"
echo "Project Root: $PROJECT_ROOT"
echo "Model: $MODEL"
echo "Max Sessions: ${MAX_SESSIONS:-unlimited}"
echo "Experiment Dir: $PROJECT_ROOT/experiment"
echo "Log File: $PROJECT_ROOT/experiment.log"
echo "============================================================"
echo "Press Ctrl+C to stop"
echo ""

# Run the agent
if [ -n "$MAX_SESSIONS" ]; then
    python agent_loop.py --model "$MODEL" --max-sessions "$MAX_SESSIONS"
else
    python agent_loop.py --model "$MODEL"
fi