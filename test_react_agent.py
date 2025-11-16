"""
Comprehensive test suite for the React Agent implementation.

This module contains unit tests, integration tests, and edge case tests
for the LangGraph-based React agent.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from typing import Any
import json

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool as langchain_tool
from langgraph.graph import StateGraph, START, END

# Import the module under test
from react_agent import (
    AgentState,
    search_web,
    calculate,
    get_current_weather,
    create_react_agent,
    run_agent,
)


# =============================================================================
# Tool Unit Tests
# =============================================================================

class TestSearchWebTool:
    """Tests for the search_web tool."""

    def test_search_web_returns_string(self):
        """Test that search_web returns a string."""
        result = search_web.invoke({"query": "test query"})
        assert isinstance(result, str)

    def test_search_web_contains_query(self):
        """Test that search results contain the query term."""
        query = "LangGraph tutorial"
        result = search_web.invoke({"query": query})
        assert query in result

    def test_search_web_has_expected_format(self):
        """Test that search results have the expected format."""
        query = "Python testing"
        result = search_web.invoke({"query": query})
        assert "Search results for" in result
        assert "Found relevant information" in result

    def test_search_web_with_empty_query(self):
        """Test search_web with empty query string."""
        result = search_web.invoke({"query": ""})
        assert isinstance(result, str)
        assert "Search results for" in result

    def test_search_web_with_special_characters(self):
        """Test search_web with special characters in query."""
        query = "test@#$%^&*()query"
        result = search_web.invoke({"query": query})
        assert query in result

    def test_search_web_with_long_query(self):
        """Test search_web with a very long query string."""
        query = "test " * 100
        result = search_web.invoke({"query": query})
        assert isinstance(result, str)


class TestCalculateTool:
    """Tests for the calculate tool."""

    def test_calculate_simple_addition(self):
        """Test simple addition calculation."""
        result = calculate.invoke({"expression": "2 + 2"})
        assert "4" in result
        assert "2 + 2" in result

    def test_calculate_simple_subtraction(self):
        """Test simple subtraction calculation."""
        result = calculate.invoke({"expression": "10 - 3"})
        assert "7" in result

    def test_calculate_multiplication(self):
        """Test multiplication calculation."""
        result = calculate.invoke({"expression": "7 * 8"})
        assert "56" in result

    def test_calculate_division(self):
        """Test division calculation."""
        result = calculate.invoke({"expression": "20 / 4"})
        assert "5" in result

    def test_calculate_complex_expression(self):
        """Test complex mathematical expression."""
        result = calculate.invoke({"expression": "15 * 7 + 23"})
        assert "128" in result

    def test_calculate_with_parentheses(self):
        """Test expression with parentheses."""
        result = calculate.invoke({"expression": "(10 + 5) * 2"})
        assert "30" in result

    def test_calculate_with_exponentiation(self):
        """Test exponentiation."""
        result = calculate.invoke({"expression": "2 ** 10"})
        assert "1024" in result

    def test_calculate_with_modulo(self):
        """Test modulo operation."""
        result = calculate.invoke({"expression": "17 % 5"})
        assert "2" in result

    def test_calculate_float_result(self):
        """Test calculation resulting in float."""
        result = calculate.invoke({"expression": "10 / 3"})
        assert "3.333" in result

    def test_calculate_negative_numbers(self):
        """Test calculation with negative numbers."""
        result = calculate.invoke({"expression": "-5 + 10"})
        assert "5" in result

    def test_calculate_invalid_expression(self):
        """Test error handling for invalid expression."""
        result = calculate.invoke({"expression": "2 + + 2"})
        assert "Error" in result

    def test_calculate_division_by_zero(self):
        """Test division by zero handling."""
        result = calculate.invoke({"expression": "10 / 0"})
        assert "Error" in result or "inf" in result.lower()

    def test_calculate_empty_expression(self):
        """Test empty expression handling."""
        result = calculate.invoke({"expression": ""})
        assert "Error" in result

    def test_calculate_non_numeric_expression(self):
        """Test non-numeric expression handling."""
        result = calculate.invoke({"expression": "hello + world"})
        assert "Error" in result

    def test_calculate_security_no_builtins(self):
        """Test that dangerous builtins are not accessible."""
        # This should fail because __import__ is not available
        result = calculate.invoke({"expression": "__import__('os').system('echo test')"})
        assert "Error" in result

    def test_calculate_security_no_file_access(self):
        """Test that file operations are blocked."""
        result = calculate.invoke({"expression": "open('/etc/passwd')"})
        assert "Error" in result


class TestGetCurrentWeatherTool:
    """Tests for the get_current_weather tool."""

    def test_weather_returns_string(self):
        """Test that get_current_weather returns a string."""
        result = get_current_weather.invoke({"location": "New York"})
        assert isinstance(result, str)

    def test_weather_contains_location(self):
        """Test that weather result contains the location."""
        location = "San Francisco"
        result = get_current_weather.invoke({"location": location})
        assert location in result

    def test_weather_has_temperature(self):
        """Test that weather result contains temperature information."""
        result = get_current_weather.invoke({"location": "Boston"})
        assert "°F" in result or "°C" in result

    def test_weather_has_conditions(self):
        """Test that weather result contains weather conditions."""
        result = get_current_weather.invoke({"location": "Seattle"})
        assert any(word in result for word in ["Sunny", "Cloudy", "Rain", "winds"])

    def test_weather_with_city_state(self):
        """Test weather with city and state format."""
        location = "Austin, Texas"
        result = get_current_weather.invoke({"location": location})
        assert location in result

    def test_weather_with_country(self):
        """Test weather with international location."""
        location = "London, UK"
        result = get_current_weather.invoke({"location": location})
        assert location in result

    def test_weather_with_empty_location(self):
        """Test weather with empty location string."""
        result = get_current_weather.invoke({"location": ""})
        assert isinstance(result, str)


# =============================================================================
# Agent State Tests
# =============================================================================

class TestAgentState:
    """Tests for AgentState type definition."""

    def test_agent_state_structure(self):
        """Test that AgentState has the expected structure."""
        state: AgentState = {"messages": []}
        assert "messages" in state
        assert isinstance(state["messages"], list)

    def test_agent_state_with_human_message(self):
        """Test AgentState with HumanMessage."""
        msg = HumanMessage(content="Hello")
        state: AgentState = {"messages": [msg]}
        assert len(state["messages"]) == 1
        assert isinstance(state["messages"][0], HumanMessage)

    def test_agent_state_with_multiple_messages(self):
        """Test AgentState with multiple message types."""
        messages = [
            HumanMessage(content="What is 2+2?"),
            AIMessage(content="The answer is 4"),
        ]
        state: AgentState = {"messages": messages}
        assert len(state["messages"]) == 2
        assert isinstance(state["messages"][0], HumanMessage)
        assert isinstance(state["messages"][1], AIMessage)


# =============================================================================
# Graph Structure Tests
# =============================================================================

class TestCreateReactAgent:
    """Tests for the create_react_agent function."""

    @patch('react_agent.ChatOpenAI')
    def test_agent_creation_returns_compiled_graph(self, mock_openai):
        """Test that create_react_agent returns a compiled graph."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        assert agent is not None
        # Compiled graphs have a stream method
        assert hasattr(agent, 'stream')
        assert hasattr(agent, 'invoke')

    @patch('react_agent.ChatOpenAI')
    def test_agent_uses_specified_model(self, mock_openai):
        """Test that the specified model is used."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        create_react_agent(model_name="gpt-4o")
        mock_openai.assert_called_once_with(model="gpt-4o", temperature=0)

    @patch('react_agent.ChatOpenAI')
    def test_agent_default_model(self, mock_openai):
        """Test that default model is gpt-4o-mini."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        create_react_agent()
        mock_openai.assert_called_once_with(model="gpt-4o-mini", temperature=0)

    @patch('react_agent.ChatOpenAI')
    def test_agent_binds_all_tools(self, mock_openai):
        """Test that all tools are bound to the LLM."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        create_react_agent()

        # Check that bind_tools was called with a list of tools
        call_args = mock_llm.bind_tools.call_args
        tools_list = call_args[0][0]
        assert len(tools_list) == 3
        tool_names = [t.name for t in tools_list]
        assert "search_web" in tool_names
        assert "calculate" in tool_names
        assert "get_current_weather" in tool_names


# =============================================================================
# Integration Tests with Mocked LLM
# =============================================================================

class TestAgentIntegration:
    """Integration tests for the React agent with mocked LLM responses."""

    @patch('react_agent.ChatOpenAI')
    def test_agent_simple_response_no_tools(self, mock_openai):
        """Test agent responds directly without using tools."""
        mock_llm = Mock()
        mock_response = AIMessage(content="Hello! How can I help you today?")
        mock_llm.invoke = Mock(return_value=mock_response)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Hello")]}

        # Collect all states from streaming
        states = list(agent.stream(initial_state))

        # Should have at least one state with agent response
        assert len(states) >= 1

        # Check that the agent node was executed
        agent_states = [s for s in states if "agent" in s]
        assert len(agent_states) > 0

        # Verify the response message
        last_state = agent_states[-1]
        last_message = last_state["agent"]["messages"][-1]
        assert isinstance(last_message, AIMessage)
        assert "Hello" in last_message.content

    @patch('react_agent.ChatOpenAI')
    def test_agent_uses_tool_and_responds(self, mock_openai):
        """Test agent uses a tool and then provides final response."""
        mock_llm = Mock()

        # First call: AI decides to use calculate tool
        tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_123",
                "name": "calculate",
                "args": {"expression": "2 + 2"}
            }]
        )

        # Second call: AI provides final answer after seeing tool result
        final_response = AIMessage(content="The result of 2 + 2 is 4.")

        mock_llm.invoke = Mock(side_effect=[tool_call_response, final_response])
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Calculate 2 + 2")]}

        states = list(agent.stream(initial_state))

        # Should have multiple states: agent -> tools -> agent
        assert len(states) >= 2

        # Verify tool node was executed
        tool_states = [s for s in states if "tools" in s]
        assert len(tool_states) > 0

        # Verify tool result
        tool_result = tool_states[0]["tools"]["messages"][-1]
        assert isinstance(tool_result, ToolMessage)
        assert "4" in tool_result.content

    @patch('react_agent.ChatOpenAI')
    def test_agent_multiple_tool_calls(self, mock_openai):
        """Test agent making multiple sequential tool calls."""
        mock_llm = Mock()

        # First call: use weather tool
        first_tool_call = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_1",
                "name": "get_current_weather",
                "args": {"location": "NYC"}
            }]
        )

        # Second call: use calculate tool
        second_tool_call = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_2",
                "name": "calculate",
                "args": {"expression": "72 - 32"}
            }]
        )

        # Third call: final response
        final_response = AIMessage(
            content="The temperature in NYC is 72°F, which is 40°F above freezing."
        )

        mock_llm.invoke = Mock(side_effect=[
            first_tool_call,
            second_tool_call,
            final_response
        ])
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Weather in NYC")]}

        states = list(agent.stream(initial_state))

        # Should have tool states for both tool calls
        tool_states = [s for s in states if "tools" in s]
        assert len(tool_states) >= 2


# =============================================================================
# Run Agent Function Tests
# =============================================================================

class TestRunAgent:
    """Tests for the run_agent function."""

    @patch('react_agent.create_react_agent')
    def test_run_agent_returns_string(self, mock_create_agent):
        """Test that run_agent returns a string response."""
        mock_agent = Mock()
        mock_state = {
            "agent": {
                "messages": [AIMessage(content="Test response")]
            }
        }
        mock_agent.stream = Mock(return_value=[mock_state])
        mock_create_agent.return_value = mock_agent

        result = run_agent("Test query", verbose=False)
        assert isinstance(result, str)
        assert result == "Test response"

    @patch('react_agent.create_react_agent')
    def test_run_agent_with_empty_response(self, mock_create_agent):
        """Test run_agent when no response is generated."""
        mock_agent = Mock()
        mock_agent.stream = Mock(return_value=[])
        mock_create_agent.return_value = mock_agent

        result = run_agent("Test query", verbose=False)
        assert result == "No response generated."

    @patch('react_agent.create_react_agent')
    def test_run_agent_passes_model_name(self, mock_create_agent):
        """Test that model_name parameter is passed correctly."""
        mock_agent = Mock()
        mock_state = {
            "agent": {"messages": [AIMessage(content="Response")]}
        }
        mock_agent.stream = Mock(return_value=[mock_state])
        mock_create_agent.return_value = mock_agent

        run_agent("Query", model_name="gpt-4o", verbose=False)
        mock_create_agent.assert_called_once_with("gpt-4o")

    @patch('react_agent.create_react_agent')
    @patch('builtins.print')
    def test_run_agent_verbose_output(self, mock_print, mock_create_agent):
        """Test that verbose mode prints information."""
        mock_agent = Mock()
        mock_state = {
            "agent": {"messages": [AIMessage(content="Response")]}
        }
        mock_agent.stream = Mock(return_value=[mock_state])
        mock_create_agent.return_value = mock_agent

        run_agent("Test query", verbose=True)

        # Verify print was called (verbose output)
        assert mock_print.called
        # Check that query appears in output
        print_calls = [str(call) for call in mock_print.call_args_list]
        assert any("Test query" in call for call in print_calls)

    @patch('react_agent.create_react_agent')
    @patch('builtins.print')
    def test_run_agent_silent_mode(self, mock_print, mock_create_agent):
        """Test that verbose=False suppresses output."""
        mock_agent = Mock()
        mock_state = {
            "agent": {"messages": [AIMessage(content="Response")]}
        }
        mock_agent.stream = Mock(return_value=[mock_state])
        mock_create_agent.return_value = mock_agent

        run_agent("Test query", verbose=False)

        # Print should not be called in silent mode
        assert not mock_print.called

    @patch('react_agent.create_react_agent')
    def test_run_agent_extracts_final_ai_message(self, mock_create_agent):
        """Test that the final AIMessage content is extracted."""
        mock_agent = Mock()

        # Multiple states with the last one containing final response
        states = [
            {"agent": {"messages": [AIMessage(content="", tool_calls=[{"id": "1", "name": "calc", "args": {}}])]}},
            {"tools": {"messages": [ToolMessage(content="Result", tool_call_id="1")]}},
            {"agent": {"messages": [AIMessage(content="Final answer here")]}},
        ]
        mock_agent.stream = Mock(return_value=states)
        mock_create_agent.return_value = mock_agent

        result = run_agent("Query", verbose=False)
        assert result == "Final answer here"


# =============================================================================
# Edge Cases and Error Handling Tests
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error scenarios."""

    def test_calculate_very_large_numbers(self):
        """Test calculation with very large numbers."""
        result = calculate.invoke({"expression": "10 ** 100"})
        assert "Error" not in result
        assert isinstance(result, str)

    def test_calculate_very_small_numbers(self):
        """Test calculation with very small decimal numbers."""
        result = calculate.invoke({"expression": "0.0000001 * 0.0000001"})
        assert "Error" not in result

    def test_search_web_unicode_characters(self):
        """Test search with unicode characters."""
        query = "天气 температура wetter"
        result = search_web.invoke({"query": query})
        assert query in result

    def test_weather_unicode_location(self):
        """Test weather with unicode location name."""
        location = "北京"
        result = get_current_weather.invoke({"location": location})
        assert location in result

    @patch('react_agent.ChatOpenAI')
    def test_agent_with_empty_query(self, mock_openai):
        """Test agent behavior with empty query."""
        mock_llm = Mock()
        mock_response = AIMessage(content="How can I help you?")
        mock_llm.invoke = Mock(return_value=mock_response)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="")]}

        states = list(agent.stream(initial_state))
        assert len(states) >= 1

    @patch('react_agent.create_react_agent')
    def test_run_agent_handles_exception_in_stream(self, mock_create_agent):
        """Test run_agent handles exceptions gracefully."""
        mock_agent = Mock()
        mock_agent.stream = Mock(side_effect=Exception("Stream error"))
        mock_create_agent.return_value = mock_agent

        with pytest.raises(Exception) as exc_info:
            run_agent("Query", verbose=False)
        assert "Stream error" in str(exc_info.value)


# =============================================================================
# Tool Metadata Tests
# =============================================================================

class TestToolMetadata:
    """Tests for tool metadata and documentation."""

    def test_search_web_has_name(self):
        """Test that search_web tool has a name."""
        assert search_web.name == "search_web"

    def test_calculate_has_name(self):
        """Test that calculate tool has a name."""
        assert calculate.name == "calculate"

    def test_weather_has_name(self):
        """Test that get_current_weather tool has a name."""
        assert get_current_weather.name == "get_current_weather"

    def test_search_web_has_description(self):
        """Test that search_web has a description."""
        assert search_web.description is not None
        assert "search" in search_web.description.lower()

    def test_calculate_has_description(self):
        """Test that calculate has a description."""
        assert calculate.description is not None
        assert "calculation" in calculate.description.lower() or "mathematical" in calculate.description.lower()

    def test_weather_has_description(self):
        """Test that get_current_weather has a description."""
        assert get_current_weather.description is not None
        assert "weather" in get_current_weather.description.lower()


# =============================================================================
# Performance and Stress Tests
# =============================================================================

class TestPerformance:
    """Performance-related tests."""

    def test_calculate_many_operations(self):
        """Test calculate with many sequential operations."""
        # Test a complex expression that shouldn't cause issues
        expression = "1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10"
        result = calculate.invoke({"expression": expression})
        assert "55" in result

    @patch('react_agent.ChatOpenAI')
    def test_agent_creation_is_fast(self, mock_openai):
        """Test that agent creation completes quickly."""
        import time
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        start = time.time()
        for _ in range(10):
            create_react_agent()
        elapsed = time.time() - start

        # Should create 10 agents in less than 1 second
        assert elapsed < 1.0


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_llm():
    """Fixture providing a mocked LLM."""
    with patch('react_agent.ChatOpenAI') as mock:
        llm = Mock()
        llm.bind_tools = Mock(return_value=llm)
        mock.return_value = llm
        yield llm


@pytest.fixture
def simple_agent(mock_llm):
    """Fixture providing a simple agent with mocked LLM."""
    mock_llm.invoke = Mock(return_value=AIMessage(content="Test"))
    return create_react_agent()


# =============================================================================
# Parameterized Tests
# =============================================================================

class TestParameterized:
    """Parameterized tests for comprehensive coverage."""

    @pytest.mark.parametrize("expression,expected_substring", [
        ("2 + 2", "4"),
        ("10 - 3", "7"),
        ("5 * 5", "25"),
        ("100 / 4", "25"),
        ("2 ** 3", "8"),
        ("10 % 3", "1"),
    ])
    def test_calculate_various_operations(self, expression, expected_substring):
        """Test various mathematical operations."""
        result = calculate.invoke({"expression": expression})
        assert expected_substring in result

    @pytest.mark.parametrize("location", [
        "New York",
        "San Francisco, CA",
        "London, UK",
        "Tokyo",
        "Sydney, Australia",
    ])
    def test_weather_various_locations(self, location):
        """Test weather for various locations."""
        result = get_current_weather.invoke({"location": location})
        assert location in result
        assert "Weather" in result

    @pytest.mark.parametrize("query", [
        "Python programming",
        "Machine learning",
        "Web development",
        "Data science tools",
    ])
    def test_search_various_queries(self, query):
        """Test search with various queries."""
        result = search_web.invoke({"query": query})
        assert query in result
        assert "Search results" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
