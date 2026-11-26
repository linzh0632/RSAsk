import uuid
import dotenv
import openai
import time
from argparse import ArgumentParser
from langchain.messages import HumanMessage
from graph_loop import build_graph
from langgraph.errors import GraphRecursionError

dotenv.load_dotenv()

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    args = parser.parse_args()

    graph = build_graph(thinking=args.thinking)

    thread_id = str(uuid.uuid4())
    while True:

        try:
            user_input = input(
                "Enter your question (or type '/new' to start a new thread, '/quit' to exit): "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting the program.")
            break

        if not user_input:
            print("Please enter a valid question.")
            continue
        elif user_input.lower() == "/quit":
            print("Exiting the program.")
            break
        elif user_input.lower() == "/new":
            thread_id = str(uuid.uuid4())
            print(f"Starting a new thread with id: {thread_id}")
            continue

        try:
            inputs = {
                "messages": [HumanMessage(user_input)],
            }
            # count consume time and tokens for input messages
            start_time = time.perf_counter()
            input_tokens = 0
            output_tokens = 0
            total_tokens = 0
            missing_usage = 0

            aichunk = graph.stream(
                inputs,
                config={
                    "recursion_limit": 10,
                    "configurable": {"thread_id": thread_id},
                },
                stream_mode="updates",
                version="v2",
            )
            for chunk in aichunk:
                print(f"Received chunk: {chunk}")
                for node_name, state in chunk["data"].items():
                    if node_name == "llm_call":
                        aimsg = state["messages"][-1]
                        print(f"LLM message: {aimsg}")
                        reasoning_content = aimsg.additional_kwargs.get(
                            "reasoning_content"
                        )
                        if reasoning_content:
                            print(f"Reasoning content: {reasoning_content}")
                        usage = getattr(aimsg, "usage_metadata", None)
                        if usage:
                            input_tokens += usage.get("input_tokens", 0)
                            output_tokens += usage.get("output_tokens", 0)
                            total_tokens += usage.get("total_tokens", 0)
                        else:
                            missing_usage += 1
                        if getattr(aimsg, "tool_calls", None):
                            for tc in aimsg.tool_calls:
                                print(
                                    f"Tool call: {tc['name']} with arguments: {tc['args']}"
                                )
                        elif aimsg.content:
                            print(f"Final response: {aimsg.content}")
                    elif node_name == "tool_node":
                        for t_msg in state["messages"]:
                            print(f"Tool result: {t_msg.content}")
            elapsed_time = time.perf_counter() - start_time
            print(
                f"Elapsed time: {elapsed_time:.2f} seconds, Input tokens: {input_tokens}, Output tokens: {output_tokens}, Total tokens: {total_tokens}, Missing usage count: {missing_usage}"
            )

        except GraphRecursionError as e:
            print(f"Execute step limit reached: {e}")
            continue

        except openai.OpenAIError as e:
            print(f"\n [API error] Inference request error: {e}")
            if isinstance(e, openai.AuthenticationError):
                print("Authentication error: Please check your API key.")
            elif isinstance(e, openai.RateLimitError):
                print("Rate limit error: Request too frequent, please try again later.")
            continue

        # print(f"Response: {aimessage['messages'][-1].content}")
