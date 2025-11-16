"""
Pytest configuration and shared fixtures for React Agent tests.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


@pytest.fixture(scope="session")
def mock_openai_api_key():
    """Set a mock API key for the test session."""
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-api-key-12345'}):
        yield


@pytest.fixture
def mock_chat_openai():
    """Fixture providing a mocked ChatOpenAI instance."""
    with patch('react_agent.ChatOpenAI') as mock_class:
        mock_instance = Mock()
        mock_instance.bind_tools = Mock(return_value=mock_instance)
        mock_class.return_value = mock_instance
        yield mock_instance


@pytest.fixture
def simple_ai_response():
    """Fixture providing a simple AI response without tool calls."""
    return AIMessage(content="This is a simple response without using any tools.")


@pytest.fixture
def ai_response_with_tool_call():
    """Fixture providing an AI response with a tool call."""
    return AIMessage(
        content="",
        tool_calls=[{
            "id": "call_test_123",
            "name": "calculate",
            "args": {"expression": "10 + 20"}
        }]
    )


@pytest.fixture
def ai_response_with_multiple_tool_calls():
    """Fixture providing an AI response with multiple tool calls."""
    return AIMessage(
        content="Let me check multiple things.",
        tool_calls=[
            {
                "id": "call_1",
                "name": "get_current_weather",
                "args": {"location": "New York"}
            },
            {
                "id": "call_2",
                "name": "calculate",
                "args": {"expression": "72 - 32"}
            }
        ]
    )


@pytest.fixture
def tool_message():
    """Fixture providing a ToolMessage."""
    return ToolMessage(
        content="The result of 10 + 20 is 30",
        tool_call_id="call_test_123"
    )


@pytest.fixture
def conversation_history():
    """Fixture providing a sample conversation history."""
    return [
        HumanMessage(content="What's 5 + 5?"),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call_1",
                "name": "calculate",
                "args": {"expression": "5 + 5"}
            }]
        ),
        ToolMessage(content="The result of 5 + 5 is 10", tool_call_id="call_1"),
        AIMessage(content="The answer is 10."),
    ]


@pytest.fixture
def mock_agent_stream():
    """Fixture providing a mock agent stream generator."""
    def _create_stream(responses):
        """Create a stream of agent states from responses."""
        for i, response in enumerate(responses):
            if isinstance(response, AIMessage):
                yield {"agent": {"messages": [response]}}
            elif isinstance(response, ToolMessage):
                yield {"tools": {"messages": [response]}}
        return
    return _create_stream


@pytest.fixture
def sample_queries():
    """Fixture providing sample test queries."""
    return [
        "What is 2 + 2?",
        "What's the weather in London?",
        "Search for Python tutorials",
        "Calculate 100 / 4",
        "Tell me about machine learning",
    ]


# Markers for categorizing tests
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow running"
    )
    config.addinivalue_line(
        "markers", "security: marks tests as security-related"
    )
