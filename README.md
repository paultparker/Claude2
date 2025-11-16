# React Agent with LangGraph and OpenAI

A simple implementation of a ReAct (Reasoning and Acting) agent using LangGraph for orchestration and OpenAI as the LLM provider.

## Overview

This project demonstrates how to build an AI agent that can:
- Reason about user queries
- Select and use appropriate tools
- Iterate until it has a complete answer

The agent follows the ReAct pattern: Think → Act → Observe → Repeat.

## Features

- **LangGraph State Management**: Uses LangGraph's StateGraph for managing agent state and control flow
- **Tool Integration**: Includes example tools (web search, calculator, weather)
- **Streaming Output**: Shows intermediate reasoning steps
- **Configurable LLM**: Easy to switch between OpenAI models

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your API key:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Usage

### Run the demo:
```bash
python react_agent.py
```

### Use in your code:
```python
from react_agent import run_agent, create_react_agent

# Simple usage
result = run_agent("What's 25 * 4 + 10?")
print(result)

# Create a reusable agent
agent = create_react_agent(model_name="gpt-4o-mini")
state = {"messages": [HumanMessage(content="Your query here")]}
for step in agent.stream(state):
    print(step)
```

## Architecture

```
User Query
    ↓
[Agent Node] ←──────┐
    ↓               │
Should Continue?    │
    ↓               │
Yes → [Tool Node] ──┘
No  → END
```

The agent:
1. Receives a user query
2. Reasons about what tools (if any) to use
3. If tools are needed, executes them and observes results
4. Continues reasoning until it can provide a final answer

## Available Tools

- **search_web**: Simulated web search (replace with real API)
- **calculate**: Safe mathematical expression evaluation
- **get_current_weather**: Simulated weather lookup (replace with real API)

## Customization

### Adding New Tools

```python
from langchain_core.tools import tool

@tool
def my_custom_tool(param: str) -> str:
    """Description of what this tool does.

    Args:
        param: Description of the parameter.

    Returns:
        Description of the return value.
    """
    # Your implementation here
    return "result"
```

Then add it to the tools list in `create_react_agent()`.

### Changing the Model

```python
result = run_agent(query, model_name="gpt-4o")  # Use GPT-4o
```

## Requirements

- Python 3.9+
- OpenAI API key
- Dependencies listed in requirements.txt

## License

MIT
