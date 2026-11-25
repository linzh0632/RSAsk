import os
import operator
from dotenv import load_dotenv
from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from typing_extensions import Annotated
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from toy_tools import get_sum, get_area

load_dotenv()
SYSTEM_PROMPT = SystemMessage(
    "Use the tools for every sum and area. Never compute them yourself."
)


tools = [get_sum, get_area]
tools_by_name = {tool.name: tool for tool in tools}


# class MessageState(MessageState):
#     messages: Annotated[list[AnyMessage], operator.add]
#     llm_calls: int


class State(MessagesState):
    llm_calls: Annotated[int, operator.add]


def should_continue(state: dict):
    """decide whether to continue the loop or not."""
    last_message = state["messages"][-1]
    if not getattr(last_message, "tool_calls", None):
        return END
    else:
        return "tool_node"


def tool_node(state: dict):
    """tool node executes the tool calls and returns the results to the llm."""
    messages = state["messages"]
    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", None)
    results = []
    if tool_calls is None:
        return {"messages": []}
    for tool_call in tool_calls:
        tool_function = tools_by_name[tool_call["name"]]
        tool_result = tool_function.invoke(tool_call["args"])
        results.append(
            ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])
        )
    return {
        "messages": results,
    }


def build_graph(thinking: bool = False):
    """build and compile the graph; every call gets its own in-memory checkpointer."""

    model = init_chat_model(
        model="deepseek:deepseek-flash",
        api_key=os.environ.get("OPENAI_API_KEY"),
        api_base=os.environ.get("OPENAI_BASE_URL"),
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
    )

    model_with_tools = model.bind_tools(tools)

    def llm_call(state: dict):
        """llm decides whether to call a tool or not, and if so, which tool to call."""
        response = model_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
        return { "messages": [response], "llm_calls": 1 }
   
    graph = (
        StateGraph(State)
        .add_node("llm_call", llm_call)
        .add_node("tool_node", tool_node)
        .add_edge(START, "llm_call")
        .add_conditional_edges(
            "llm_call", should_continue, {"tool_node": "tool_node", END: END}
        )
        .add_edge("tool_node", "llm_call")
        .compile(checkpointer=InMemorySaver())
    )
    return graph


if __name__ == "__main__":
    graph = build_graph()
    print(graph.get_graph().draw_mermaid())

    message = [
        {"role": "user", "content": "框 [0,0,10,20] 和 [5,5,15,15] 的总面积是多少？"}
    ]
    result = graph.invoke(
        {"messages": message},
        config={
            "recursion_limit": 10,
            "configurable": {"thread_id": "my_test_thread_1"},
        },
    )
    print(result["messages"][-1].content)
    result11 = graph.invoke(
        {"messages": [{"role": "user", "content": "那第一个框呢？"}]},
        config={
            "recursion_limit": 10,
            "configurable": {"thread_id": "my_test_thread_1"},
        },
    )
    print(result11["messages"][-1].content)
    print(f"llm_calls: {result['llm_calls']}, {result11['llm_calls']}")

    # for chuck in graph.stream({"messages": message, "llm_calls": 0},config={"recursion_limit": 4,"configurable":{"thread_id":"my_test_thread_1"}},stream_mode="updates"):
    #     print(chuck)
