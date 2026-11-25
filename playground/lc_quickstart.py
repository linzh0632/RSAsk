
import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.messages import AnyMessage, ToolMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from typing import Literal
from typing_extensions import Annotated, TypedDict
import operator

load_dotenv()

model = init_chat_model(
    model="deepseek-flash",
    model_provider="deepseek",
    api_key=os.environ.get("OPENAI_API_KEY"),
    api_base=os.environ.get("OPENAI_BASE_URL"),
    extra_body={"thinking":{"type":"disabled"}})

#define the tools
@tool
def add(a: int, b: int) -> int:
    """Add two numbers together.
    
    Args:
        a (int): The first number.
        b (int): The second number.
    Returns:
        int: The sum of the two numbers."""
    return a + b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together.
    
    Args:
        a (int): The first number.
        b (int): The second number.
    Returns:
        int: The product of the two numbers."""
    return a * b

@tool
def divide(a: int, b: int) -> float:
    """Divide two numbers.
    
    Args:
        a (int): The numerator.
        b (int): The denominator.
    Returns:
        float: The result of the division."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b

tools = [add, multiply, divide]
# tools_by_name = {tool.name: tool for tool in tools}

# model_with_tools = model.bind_tools(tools)

class MessageState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int 


# define model node
# def llm_call(state:dict):
#     '''llm decides whether to call a tool or not, and if so, which tool to call.'''
#     return {
#         "messages": [
#             model_with_tools.invoke(state["messages"])
#         ],
#         "llm_calls":state.get('llm_calls', 0) + 1
#     }

#define tool node
# def tool_node(state:dict):
#     '''performs the tool call and returns the result to the llm'''
#     result = []
#     for tool_call in state["messages"][-1].tool_calls:
#         tool_func = tools_by_name[tool_call["name"]]
#         observation = tool_func.invoke(tool_call["args"])
#         result.append(ToolMessage(
#             content=observation,
#             tool_call_id=tool_call["id"],))
#     return {
#         "messages": result,
#     }

# def should_continue(state:MessageState) -> Literal["tool_node", END]:
#     '''decides whether to continue the loop or not'''
#     last_message = state["messages"][-1]

#     if last_message.tool_calls:
#         return "tool_node"
#     else:
#         return END

tool_node = ToolNode(tools)

# #build workflow
# agent_builder = StateGraph(MessageState)

# #add nodes
# agent_builder.add_node("llm_call", llm_call)
# agent_builder.add_node("tool_node", tool_node)

# #add edges to connect nodes
# agent_builder.add_edge(START, "llm_call")
# agent_builder.add_conditional_edges("llm_call", tools_condition, {"tools": "tool_node", END: END})
# agent_builder.add_edge("tool_node", "llm_call")

# #compile the workflow
# agent = agent_builder.compile()
agent = create_agent(
    model=model,
    tools=tools,)

print(f"agent: {agent.get_graph().draw_mermaid()}")

messages = [HumanMessage(content="What is 2 + 3 * 4 and 555 * 888?")]

messages = agent.invoke({"messages": messages})

for message in messages["messages"]:
    message.pretty_print()