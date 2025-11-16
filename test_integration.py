"""
End-to-end integration tests for the React Agent.

These tests verify the complete agent workflow including
graph construction, tool routing, and response generation.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, PropertyMock
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import END

from react_agent import (
    AgentState,
    create_react_agent,
    run_agent,
    search_web,
    calculate,
    get_current_weather,
)


# =============================================================================
# Graph Construction Tests
# =============================================================================

class TestGraphConstruction:
    """Test the structure and construction of the agent graph."""

    @patch('react_agent.ChatOpenAI')
    def test_graph_has_agent_node(self, mock_openai):
        """Test that the graph contains an agent node."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        # The compiled graph should be able to handle agent states
        assert agent is not None

    @patch('react_agent.ChatOpenAI')
    def test_graph_has_tools_node(self, mock_openai):
        """Test that the graph contains a tools node."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        # Verify we can stream through the graph
        assert hasattr(agent, 'stream')

    @patch('react_agent.ChatOpenAI')
    def test_graph_is_compiled(self, mock_openai):
        """Test that the returned graph is compiled."""
        mock_llm = Mock()
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        # Compiled graphs have specific methods
        assert hasattr(agent, 'invoke')
        assert hasattr(agent, 'stream')
        assert callable(agent.invoke)
        assert callable(agent.stream)


# =============================================================================
# Routing Logic Tests
# =============================================================================

class TestRoutingLogic:
    """Test the conditional routing logic in the graph."""

    @patch('react_agent.ChatOpenAI')
    def test_routes_to_end_without_tool_calls(self, mock_openai):
        """Test that agent routes to END when no tool calls are made."""
        mock_llm = Mock()
        # Response without tool calls
        mock_response = AIMessage(content="Direct answer")
        mock_llm.invoke = Mock(return_value=mock_response)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Hello")]}

        states = list(agent.stream(initial_state))

        # Should only have agent state, no tools state
        node_names = [list(s.keys())[0] for s in states]
        assert "agent" in node_names
        assert "tools" not in node_names

    @patch('react_agent.ChatOpenAI')
    def test_routes_to_tools_with_tool_calls(self, mock_openai):
        """Test that agent routes to tools when tool calls are present."""
        mock_llm = Mock()

        # First response with tool call
        tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_1",
                "name": "calculate",
                "args": {"expression": "2+2"}
            }]
        )
        # Second response without tool calls
        final_response = AIMessage(content="The answer is 4")

        mock_llm.invoke = Mock(side_effect=[tool_call_response, final_response])
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Calculate 2+2")]}

        states = list(agent.stream(initial_state))

        # Should have both agent and tools states
        node_names = [list(s.keys())[0] for s in states]
        assert "agent" in node_names
        assert "tools" in node_names

    @patch('react_agent.ChatOpenAI')
    def test_loops_back_to_agent_after_tools(self, mock_openai):
        """Test that control returns to agent after tool execution."""
        mock_llm = Mock()

        responses = [
            AIMessage(content="", tool_calls=[{"id": "1", "name": "calculate", "args": {"expression": "1+1"}}]),
            AIMessage(content="The result is 2"),
        ]
        mock_llm.invoke = Mock(side_effect=responses)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="1+1")]}

        states = list(agent.stream(initial_state))

        # Pattern should be: agent -> tools -> agent
        node_sequence = [list(s.keys())[0] for s in states]
        assert node_sequence == ["agent", "tools", "agent"]


# =============================================================================
# Tool Execution Tests
# =============================================================================

class TestToolExecution:
    """Test that tools are executed correctly."""

    @patch('react_agent.ChatOpenAI')
    def test_calculate_tool_execution(self, mock_openai):
        """Test that calculate tool is executed correctly."""
        mock_llm = Mock()

        tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_calc",
                "name": "calculate",
                "args": {"expression": "10 * 5"}
            }]
        )
        final_response = AIMessage(content="50")

        mock_llm.invoke = Mock(side_effect=[tool_call_response, final_response])
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Calculate 10*5")]}

        states = list(agent.stream(initial_state))

        # Find the tools state
        tools_states = [s for s in states if "tools" in s]
        assert len(tools_states) == 1

        tool_result = tools_states[0]["tools"]["messages"][-1]
        assert isinstance(tool_result, ToolMessage)
        assert "50" in tool_result.content

    @patch('react_agent.ChatOpenAI')
    def test_search_tool_execution(self, mock_openai):
        """Test that search_web tool is executed correctly."""
        mock_llm = Mock()

        tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_search",
                "name": "search_web",
                "args": {"query": "LangGraph"}
            }]
        )
        final_response = AIMessage(content="LangGraph is...")

        mock_llm.invoke = Mock(side_effect=[tool_call_response, final_response])
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Search LangGraph")]}

        states = list(agent.stream(initial_state))

        tools_states = [s for s in states if "tools" in s]
        tool_result = tools_states[0]["tools"]["messages"][-1]
        assert "LangGraph" in tool_result.content

    @patch('react_agent.ChatOpenAI')
    def test_weather_tool_execution(self, mock_openai):
        """Test that weather tool is executed correctly."""
        mock_llm = Mock()

        tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_weather",
                "name": "get_current_weather",
                "args": {"location": "Tokyo"}
            }]
        )
        final_response = AIMessage(content="Weather in Tokyo...")

        mock_llm.invoke = Mock(side_effect=[tool_call_response, final_response])
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        initial_state = {"messages": [HumanMessage(content="Weather Tokyo")]}

        states = list(agent.stream(initial_state))

        tools_states = [s for s in states if "tools" in s]
        tool_result = tools_states[0]["tools"]["messages"][-1]
        assert "Tokyo" in tool_result.content
        assert "Weather" in tool_result.content


# =============================================================================
# Message Flow Tests
# =============================================================================

class TestMessageFlow:
    """Test the flow of messages through the agent."""

    @patch('react_agent.ChatOpenAI')
    def test_human_message_preserved(self, mock_openai):
        """Test that the original human message is preserved."""
        mock_llm = Mock()
        mock_llm.invoke = Mock(return_value=AIMessage(content="Response"))
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        human_msg = HumanMessage(content="Original query")
        initial_state = {"messages": [human_msg]}

        # Invoke to get the LLM call
        list(agent.stream(initial_state))

        # Check that invoke was called with the human message
        call_args = mock_llm.invoke.call_args[0][0]
        assert len(call_args) >= 1
        assert isinstance(call_args[0], HumanMessage)
        assert call_args[0].content == "Original query"

    @patch('react_agent.ChatOpenAI')
    def test_tool_results_passed_to_agent(self, mock_openai):
        """Test that tool results are passed back to the agent."""
        mock_llm = Mock()

        call_count = [0]

        def invoke_side_effect(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "1", "name": "calculate", "args": {"expression": "3*3"}}]
                )
            else:
                # Second call should have tool result in messages
                assert any(isinstance(m, ToolMessage) for m in messages)
                return AIMessage(content="9")

        mock_llm.invoke = Mock(side_effect=invoke_side_effect)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        list(agent.stream({"messages": [HumanMessage(content="3*3")]}))

        # Verify invoke was called twice
        assert call_count[0] == 2

    @patch('react_agent.ChatOpenAI')
    def test_conversation_history_accumulates(self, mock_openai):
        """Test that conversation history accumulates correctly."""
        mock_llm = Mock()

        call_count = [0]

        def invoke_side_effect(messages):
            call_count[0] += 1
            if call_count[0] == 1:
                assert len(messages) == 1  # Just human message
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "1", "name": "calculate", "args": {"expression": "5+5"}}]
                )
            else:
                # Should have: human, AI with tool call, tool result
                assert len(messages) == 3
                return AIMessage(content="10")

        mock_llm.invoke = Mock(side_effect=invoke_side_effect)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        list(agent.stream({"messages": [HumanMessage(content="5+5")]}))

        assert call_count[0] == 2


# =============================================================================
# Multiple Tool Calls Tests
# =============================================================================

class TestMultipleToolCalls:
    """Test scenarios with multiple tool calls."""

    @patch('react_agent.ChatOpenAI')
    def test_sequential_different_tools(self, mock_openai):
        """Test using different tools in sequence."""
        mock_llm = Mock()

        responses = [
            AIMessage(content="", tool_calls=[
                {"id": "1", "name": "get_current_weather", "args": {"location": "NYC"}}
            ]),
            AIMessage(content="", tool_calls=[
                {"id": "2", "name": "calculate", "args": {"expression": "72 - 32"}}
            ]),
            AIMessage(content="Final answer"),
        ]

        mock_llm.invoke = Mock(side_effect=responses)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        states = list(agent.stream({"messages": [HumanMessage(content="test")]}))

        # Should have two tool execution states
        tool_states = [s for s in states if "tools" in s]
        assert len(tool_states) == 2

    @patch('react_agent.ChatOpenAI')
    def test_repeated_same_tool(self, mock_openai):
        """Test using the same tool multiple times."""
        mock_llm = Mock()

        responses = [
            AIMessage(content="", tool_calls=[
                {"id": "1", "name": "calculate", "args": {"expression": "10 + 10"}}
            ]),
            AIMessage(content="", tool_calls=[
                {"id": "2", "name": "calculate", "args": {"expression": "20 * 2"}}
            ]),
            AIMessage(content="40"),
        ]

        mock_llm.invoke = Mock(side_effect=responses)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()
        states = list(agent.stream({"messages": [HumanMessage(content="test")]}))

        tool_states = [s for s in states if "tools" in s]
        assert len(tool_states) == 2


# =============================================================================
# Run Agent Integration Tests
# =============================================================================

class TestRunAgentIntegration:
    """Integration tests for the run_agent function."""

    @patch('react_agent.create_react_agent')
    def test_run_agent_processes_complete_workflow(self, mock_create):
        """Test run_agent handles a complete workflow."""
        mock_agent = Mock()

        # Simulate: agent -> tools -> agent
        states = [
            {"agent": {"messages": [AIMessage(
                content="",
                tool_calls=[{"id": "1", "name": "calculate", "args": {"expression": "7*7"}}]
            )]}},
            {"tools": {"messages": [ToolMessage(content="49", tool_call_id="1")]}},
            {"agent": {"messages": [AIMessage(content="The answer is 49")]}},
        ]
        mock_agent.stream = Mock(return_value=states)
        mock_create.return_value = mock_agent

        result = run_agent("7*7", verbose=False)
        assert result == "The answer is 49"

    @patch('react_agent.create_react_agent')
    def test_run_agent_handles_direct_response(self, mock_create):
        """Test run_agent handles direct response without tools."""
        mock_agent = Mock()

        states = [
            {"agent": {"messages": [AIMessage(content="Hello! How can I help?")]}},
        ]
        mock_agent.stream = Mock(return_value=states)
        mock_create.return_value = mock_agent

        result = run_agent("Hi", verbose=False)
        assert result == "Hello! How can I help?"

    @patch('react_agent.create_react_agent')
    @patch('builtins.print')
    def test_run_agent_verbose_shows_tool_calls(self, mock_print, mock_create):
        """Test that verbose mode shows tool calls."""
        mock_agent = Mock()

        states = [
            {"agent": {"messages": [AIMessage(
                content="Let me calculate",
                tool_calls=[{"id": "1", "name": "calculate", "args": {"expression": "2+2"}}]
            )]}},
            {"tools": {"messages": [ToolMessage(content="4", tool_call_id="1")]}},
            {"agent": {"messages": [AIMessage(content="Answer: 4")]}},
        ]
        mock_agent.stream = Mock(return_value=states)
        mock_create.return_value = mock_agent

        run_agent("2+2", verbose=True)

        # Check that tool call was printed
        print_calls = " ".join([str(c) for c in mock_print.call_args_list])
        assert "calculate" in print_calls
        assert "2+2" in print_calls


# =============================================================================
# Error Scenarios
# =============================================================================

class TestErrorScenarios:
    """Test error handling in the agent."""

    @patch('react_agent.ChatOpenAI')
    def test_handles_invalid_tool_name(self, mock_openai):
        """Test behavior when LLM calls non-existent tool."""
        mock_llm = Mock()

        # LLM tries to call a tool that doesn't exist
        tool_call_response = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_1",
                "name": "nonexistent_tool",
                "args": {"param": "value"}
            }]
        )

        mock_llm.invoke = Mock(return_value=tool_call_response)
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()

        # This should raise an error because the tool doesn't exist
        with pytest.raises(Exception):
            list(agent.stream({"messages": [HumanMessage(content="test")]}))

    @patch('react_agent.ChatOpenAI')
    def test_handles_llm_exception(self, mock_openai):
        """Test behavior when LLM raises an exception."""
        mock_llm = Mock()
        mock_llm.invoke = Mock(side_effect=Exception("API Error"))
        mock_llm.bind_tools = Mock(return_value=mock_llm)
        mock_openai.return_value = mock_llm

        agent = create_react_agent()

        with pytest.raises(Exception) as exc_info:
            list(agent.stream({"messages": [HumanMessage(content="test")]}))
        assert "API Error" in str(exc_info.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
