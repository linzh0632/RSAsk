import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

tools=[
    {
        "type":"function",
        "function":{
            "name":"add",
            "description":"Add two numbers.",
            "parameters":{
                "type":"object",
                "properties":{
                    "a":{"type":"number"},
                    "b":{"type":"number"}
                },
                "required":["a","b"]
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"bbox_area",
            "description":"Input a series of bounding boxes, such as [x_min, y_min, x_max, y_max], and return the total area. The total area is the sum of the areas of each bounding box, without considering overlapping areas.",
            "parameters":{
                "type":"object",
                "properties":{
                    "bboxes":{
                        "type":"array",
                        "items":{
                            "type":"array",
                            "items":{"type":"number"},
                            "minItems":4,
                            "maxItems":4
                        }
                    }
                },
                "required":["bboxes"]
            }
        }
    }
]

def get_sum(a, b):
    return a + b

def get_area(bboxes):
    total_area = 0
    for bbox in bboxes:
        x_min, y_min, x_max, y_max = bbox
        area = (x_max - x_min) * (y_max - y_min)
        total_area += area
    return total_area

TOOL_CALL_MAP = {
    "add": get_sum,
    "bbox_area": get_area
    }

## Example of a tool loop that uses the OpenAI API to generate responses based on user input.框 [0,0,10,20] 和 [5,5,15,15] 的总面积是多少？
messages = [
    {"role": "user", "content": "框 [0,0,10,20] 和 [5,5,15,15] 的总面积是多少？"},
]

def send_request(messages):
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,
        tools=tools,
        reasoning_effort="high",
        extra_body={"thinking":{"type":"enabled"}}
    )
    return response

# response = send_request(messages)


def run_turn(messages):
    turn_loop=1
    while True:
        response = send_request(messages)
        messages.append(response.choices[0].message)
        # messages.append({"role": "assistant", "content": response.choices[0].message.content, "tool_calls": response.choices[0].message.tool_calls})
        reasoning_content = getattr(response.choices[0].message, "reasoning_content", None)
        print(f"{reasoning_content=}")
        content = response.choices[0].message.content
        tool_calls = response.choices[0].message.tool_calls
        print(f"{content}\n{tool_calls=}")
        if tool_calls is None:
            break
        for tool in tool_calls:
            tool_function = TOOL_CALL_MAP[tool.function.name]
            tool_result = tool_function(**json.loads(tool.function.arguments))  #模型返回tool.function.arguments参数为json格式字符串，必须先用 json.loads 把字符串转成字典，才能用 ** 语法（解包）把参数传给函数
            print(f"Tool {tool.function.name} called with arguments {tool.function.arguments}, result: {tool_result}")
            messages.append({"role": "tool", "tool_call_id":tool.id,"content": str(tool_result)})
        turn_loop+=1
        if turn_loop>10:
            print("Max turn loop reached, exiting.")
            return messages
    print()

run_turn(messages)