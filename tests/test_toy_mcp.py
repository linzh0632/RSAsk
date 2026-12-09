import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from playground.toy_mcp import mcp


@pytest.mark.anyio
async def test_lists_tools_with_descriptions():
    async with create_connected_server_and_client_session(mcp) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert tools["get_area"].description.startswith("Add up")
    assert tools["get_area"].inputSchema["properties"]["boxes"]["minItems"] == 1


@pytest.mark.anyio
async def test_get_area():
    async with create_connected_server_and_client_session(mcp) as client:
        result = await client.call_tool(
            "get_area", {"boxes": [[0, 0, 10, 20], [5, 5, 15, 15]]}
        )
    assert not result.isError
    assert result.structuredContent == {"count": 2, "total_area": 300.0}


@pytest.mark.anyio
async def test_bad_box_is_a_tool_error():
    async with create_connected_server_and_client_session(mcp) as client:
        result = await client.call_tool("get_area", {"boxes": [[10, 0, 0, 20]]})
    assert result.isError
    assert "box 0" in result.content[0].text


@pytest.mark.anyio
async def test_wrong_type_is_a_tool_error():
    async with create_connected_server_and_client_session(mcp) as client:
        result = await client.call_tool("get_area", {"boxes": "not a list"})
    assert result.isError
