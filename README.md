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

## Testing

This project includes a comprehensive test suite with unit tests, integration tests, and edge case coverage.

### Install Test Dependencies

```bash
pip install -r requirements-dev.txt
```

### Run All Tests

```bash
# Using pytest directly
pytest

# Using the test runner script
./run_tests.sh

# With coverage report
./run_tests.sh --coverage

# Verbose output
./run_tests.sh --verbose
```

### Test Structure

- **`test_react_agent.py`** - Main test suite with:
  - Unit tests for individual tools (search_web, calculate, get_current_weather)
  - Agent state management tests
  - Graph structure and routing tests
  - Integration tests with mocked LLM
  - Performance and security tests

- **`test_tools_extended.py`** - Extended tool testing:
  - Comprehensive calculation tests (operations, edge cases, security)
  - Search query variations
  - Weather location formats
  - Cross-tool consistency checks

- **`test_integration.py`** - End-to-end integration tests:
  - Graph construction verification
  - Routing logic tests
  - Tool execution workflows
  - Message flow through the agent
  - Error scenario handling

- **`conftest.py`** - Shared pytest fixtures and configuration
- **`pytest.ini`** - Pytest configuration file

### Running Specific Tests

```bash
# Run a specific test file
pytest test_react_agent.py -v

# Run a specific test class
pytest test_react_agent.py::TestCalculateTool -v

# Run a specific test function
pytest test_react_agent.py::TestCalculateTool::test_calculate_simple_addition -v

# Run tests matching a pattern
pytest -k "calculate" -v

# Run only security tests
pytest -k "security" -v
```

### Coverage Report

```bash
# Generate coverage report
pytest --cov=react_agent --cov-report=term-missing --cov-report=html

# View HTML report
open htmlcov/index.html  # macOS
xdg-open htmlcov/index.html  # Linux
```

### Test Markers

Tests are organized with markers:
- `@pytest.mark.unit` - Unit tests
- `@pytest.mark.integration` - Integration tests
- `@pytest.mark.slow` - Slow-running tests
- `@pytest.mark.security` - Security-related tests

```bash
# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration
```

## Requirements

- Python 3.9+
- OpenAI API key
- Dependencies listed in requirements.txt

## Development

For development, install the dev dependencies which include testing and code quality tools:

```bash
pip install -r requirements-dev.txt
```

This includes:
- pytest and pytest-cov for testing
- black for code formatting
- flake8 for linting
- mypy for type checking

## License

MIT
