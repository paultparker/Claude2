"""
React Agent using LangGraph and OpenAI

This module implements a ReAct (Reasoning and Acting) agent pattern
using LangGraph for orchestration and OpenAI as the LLM provider.
"""

import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Load environment variables
load_dotenv()


# Define the agent state
class AgentState(TypedDict):
    """State for the React agent."""
    messages: Annotated[list, add_messages]


# Define tools for the agent
@tool
def search_web(query: str) -> str:
    """Search the web for information.

    Args:
        query: The search query string.

    Returns:
        Search results as a string.
    """
    # Simulated web search - in production, integrate with a real search API
    return f"Search results for '{query}': Found relevant information about {query}. Key findings include recent developments and important facts."


@tool
def calculate(expression: str) -> str:
    """Perform mathematical calculations.

    Args:
        expression: A mathematical expression to evaluate (e.g., '2 + 2', '10 * 5').

    Returns:
        The result of the calculation.
    """
    try:
        # Use eval with restricted globals for safety
        allowed_names = {"__builtins__": {}}
        result = eval(expression, allowed_names, {})
        return f"The result of {expression} is {result}"
    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"


@tool
def get_current_weather(location: str) -> str:
    """Get the current weather for a location.

    Args:
        location: The city or location to get weather for.

    Returns:
        Weather information as a string.
    """
    # Simulated weather API - in production, integrate with a real weather service
    return f"Weather in {location}: Sunny, 72°F (22°C), with light winds from the west."


def create_react_agent(model_name: str = "gpt-4o-mini") -> StateGraph:
    """
    Create a ReAct agent using LangGraph.

    Args:
        model_name: The OpenAI model to use (default: gpt-4o-mini).

    Returns:
        A compiled LangGraph StateGraph representing the agent.
    """
    # Initialize the LLM with tools
    tools = [search_web, calculate, get_current_weather]
    llm = ChatOpenAI(model=model_name, temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    # Define the agent node
    def agent_node(state: AgentState) -> dict:
        """The agent reasoning node."""
        messages = state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    # Define the conditional edge function
    def should_continue(state: AgentState) -> str:
        """Determine if the agent should continue or end."""
        messages = state["messages"]
        last_message = messages[-1]

        # If the last message has tool calls, route to tools
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        # Otherwise, end the conversation
        return END

    # Build the graph
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))

    # Add edges
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, ["tools", END])
    graph.add_edge("tools", "agent")

    # Compile the graph
    return graph.compile()


def run_agent(query: str, model_name: str = "gpt-4o-mini", verbose: bool = True) -> str:
    """
    Run the React agent with a user query.

    Args:
        query: The user's question or task.
        model_name: The OpenAI model to use.
        verbose: Whether to print intermediate steps.

    Returns:
        The final response from the agent.
    """
    agent = create_react_agent(model_name)

    # Initialize with the user message
    initial_state = {"messages": [HumanMessage(content=query)]}

    if verbose:
        print(f"\n{'='*60}")
        print(f"User Query: {query}")
        print(f"{'='*60}\n")

    # Run the agent
    final_state = None
    for step, state in enumerate(agent.stream(initial_state)):
        final_state = state

        if verbose:
            for node_name, node_state in state.items():
                print(f"Step {step + 1} - Node: {node_name}")

                if "messages" in node_state:
                    for msg in node_state["messages"]:
                        if isinstance(msg, AIMessage):
                            if msg.content:
                                print(f"  Agent thinking: {msg.content}")
                            if hasattr(msg, "tool_calls") and msg.tool_calls:
                                for tool_call in msg.tool_calls:
                                    print(f"  Tool call: {tool_call['name']}({tool_call['args']})")
                        elif isinstance(msg, ToolMessage):
                            print(f"  Tool result: {msg.content}")
                print()

    # Extract the final response
    if final_state:
        for node_state in final_state.values():
            if "messages" in node_state:
                last_msg = node_state["messages"][-1]
                if isinstance(last_msg, AIMessage) and last_msg.content:
                    return last_msg.content

    return "No response generated."


def main():
    """Main function to demonstrate the React agent."""
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set.")
        print("Please create a .env file with your API key or set the environment variable.")
        return

    # Example queries to demonstrate the agent
    example_queries = [
        "What's the weather like in San Francisco?",
        "Calculate 15 * 7 + 23",
        "Search for information about LangGraph and tell me what it is.",
    ]

    print("React Agent Demo using LangGraph and OpenAI")
    print("=" * 60)

    for query in example_queries:
        result = run_agent(query)
        print(f"Final Answer: {result}")
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
