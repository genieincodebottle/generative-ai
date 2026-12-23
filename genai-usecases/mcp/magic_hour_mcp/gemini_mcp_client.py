"""
Streamlit UI for a Gemini agent that makes images and video through Magic
Hour's remote MCP server.

Like floo_mcp there is no local server: Magic Hour hosts it at
https://mcp.magichour.ai/ (Streamable HTTP, Bearer key). The difference is
that some of these tools cost money, so this client runs the tool loop itself
instead of handing Gemini the whole MCP session. Gemini only sees the
read-only tools until the user ticks "Allow generation".
"""
import os
import asyncio
import base64
import streamlit as st
from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from google import genai
from google.genai import types

load_dotenv()

MAGIC_HOUR_MCP_URL = "https://mcp.magichour.ai/?profile=core"
MAX_ROUNDS = 10
SYSTEM_INSTRUCTION = (
    "You create images, video and audio with the Magic Hour tools. A generation "
    "tool returns a project id; call the matching wait tool with that id to get "
    "the download URL. If a wait times out, wait again with the same id and never "
    "start the generation again. Give the user the download URL unchanged. If the "
    "tool you need is not available, ask the user to tick 'Allow generation'."
)


def build_mcp_client():
    """Build a FastMCP client for Magic Hour's remote server, with Bearer auth."""
    transport = StreamableHttpTransport(
        url=MAGIC_HOUR_MCP_URL,
        headers={"Authorization": f"Bearer {os.environ['MAGIC_HOUR_API_KEY']}"},
    )
    return Client(transport)


def is_read_only(tool):
    """The server marks tools that change nothing with the readOnlyHint annotation."""
    return bool(tool.annotations and tool.annotations.readOnlyHint)


async def perform_task(task, model_name, allow_generation, mcp_client, gemini_client):
    """Let Gemini call Magic Hour tools until it has an answer."""
    images = []
    async with mcp_client:
        tools = [
            tool for tool in await mcp_client.list_tools()
            if allow_generation or is_read_only(tool)
        ]
        allowed = {tool.name for tool in tools}
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=tool.inputSchema,
                )
                for tool in tools
            ])],
        )
        contents = [types.Content(role="user", parts=[types.Part(text=task)])]

        for _ in range(MAX_ROUNDS):
            response = await gemini_client.aio.models.generate_content(
                model=model_name, contents=contents, config=config
            )
            if not response.function_calls:
                return response.text, images

            contents.append(response.candidates[0].content)
            results = []
            for call in response.function_calls:
                if call.name in allowed:
                    result = await mcp_client.call_tool(
                        call.name, call.args or {}, raise_on_error=False
                    )
                    text = "\n".join(c.text for c in result.content if c.type == "text")
                    images += [
                        base64.b64decode(c.data) for c in result.content if c.type == "image"
                    ]
                    output = {"error": text} if result.is_error else {"result": text}
                else:
                    output = {"error": f"{call.name} is not available"}
                results.append(types.Part(function_response=types.FunctionResponse(
                    id=call.id, name=call.name, response=output
                )))
            contents.append(types.Content(role="user", parts=results))

    return f"Stopped after {MAX_ROUNDS} rounds without a final answer.", images


async def run(task, model_name, allow_generation):
    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return await perform_task(
        task, model_name, allow_generation, build_mcp_client(), gemini_client
    )


def main():
    st.set_page_config(page_title="Gemini MCP Client - Magic Hour", layout="wide")
    st.title("Gemini + Magic Hour MCP")

    missing = [k for k in ("MAGIC_HOUR_API_KEY", "GEMINI_API_KEY") if not os.getenv(k)]
    with st.sidebar:
        st.header("Configuration")
        st.text_input("MCP server URL", value=MAGIC_HOUR_MCP_URL, disabled=True)
        model_name = st.selectbox(
            "Gemini model",
            ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"],
        )
        allow_generation = st.checkbox(
            "Allow generation",
            help="Off: Gemini only sees read-only tools. On: it can also run tools that spend Magic Hour credits.",
        )
    for key in missing:
        st.error(f"{key} environment variable not set")

    task = st.text_input(
        "What should the agent make?",
        placeholder="e.g., A square product photo of a ceramic mug in morning light",
    )
    if st.button("Run", type="primary", disabled=bool(missing)) and task:
        with st.spinner("Working. Images usually take seconds, video can take minutes..."):
            try:
                answer, images = asyncio.run(run(task, model_name, allow_generation))
            except Exception as e:
                st.error(f"Task failed: {e}")
                return
        st.markdown(answer)
        for image in images:
            st.image(image)


if __name__ == "__main__":
    main()
