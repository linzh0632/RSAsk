"""Week 3, step 4: call the tools against the real SAM 3 service, before the agent uses them.

Needs the SSH tunnel and the SAM 3 service on the server (week 2, step 5). Run from the
project root, for example:
    python -m playground.try_tools data/sam3_test/images/00008.jpg 飞机
    python -m playground.try_tools data/sam3_test/images/00006.jpg 船 --gsd 0.5
    python -m playground.try_tools data/sam3_test/images/00008.jpg 飞机 --ask 这是什么类型的场景？
--ask calls DeepSeek once; without it no API call is made.
"""

import argparse
import asyncio
import json
from pathlib import Path

from mcp.shared.memory import create_connected_server_and_client_session

from tools.server import build_server, real_deps


async def main(image: Path, category: str, gsd: float | None, question: str | None):
    async with real_deps() as deps:
        image_id = deps.store.add_image(image.read_bytes(), image.suffix)
        server = build_server(deps)
        async with create_connected_server_and_client_session(server) as client:
            detected = await call(
                client, "detect_objects", image_id=image_id, category=category
            )
            if detected is not None:
                result_id = detected["result_id"]
                await call(client, "box_geometry", result_id=result_id, gsd=gsd)
                await call(client, "draw_overlay", result_id=result_id)
            if question:
                await call(client, "ask_image", image_id=image_id, question=question)


async def call(client, name: str, **arguments) -> dict | None:
    """Call one tool and print what the model would read; return the structured result."""
    arguments = {key: value for key, value in arguments.items() if value is not None}
    result = await client.call_tool(name, arguments)
    status = "ERROR" if result.isError else "ok"
    print(f"--- {name} {json.dumps(arguments, ensure_ascii=False)}: {status}")
    print(result.content[0].text)
    return None if result.isError else result.structuredContent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Call the tools on one image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("category", help="a Chinese or English category, such as 飞机")
    parser.add_argument("--gsd", type=float, help="meters per pixel, for box_geometry")
    parser.add_argument("--ask", metavar="QUESTION", help="also ask the vision model")
    args = parser.parse_args()
    asyncio.run(main(args.image, args.category, args.gsd, args.ask))
