"""
Streamlit UI for a Gemini agent that makes pictures and video through
MartLLM's remote MCP server, under a dollar cap the model cannot raise.

magic_hour_mcp hides the paid tools until the user allows them. This client
goes one step further for a server that prices its own requests:

- the user sets a budget per request, and the client writes it into every paid
  call's max_cost itself, whatever Gemini sent, so the server refuses anything
  above it before spending
- before a paid call runs, the client prices the same arguments with the free
  quote tool on MartLLM's keyless server and refuses it locally when it does
  not fit, handing Gemini the price so it can pick a cheaper model or ask
- a paid call gets an idempotency key made from its arguments, so a repeated
  call never starts or pays for a second video
"""
import os
import json
import asyncio
import hashlib
import streamlit as st
from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from google import genai
from google.genai import types

load_dotenv()

MARTLLM_MCP_URL = "https://api.martllm.com/mcp"
MARTLLM_PUBLIC_MCP_URL = "https://api.martllm.com/mcp/public"  # free, no key
# A short allowlist keeps Gemini's tool list small; the server has many more.
READ_TOOLS = {"balance", "list_models", "get_model", "quote", "get_job", "wait_job"}
PAID_TOOLS = {"generate_image", "start_video"}
MAX_ROUNDS = 10
SYSTEM_INSTRUCTION = (
    "You make pictures and short videos with the MartLLM tools. Use list_models "
    "and get_model to pick a model, and quote to price a request. start_video "
    "returns a job: call wait_job with its id until it is done, and never start "
    "the same video again. If a call is refused because it is over the budget, "
    "say what it would cost, or pick a cheaper model and say so. Give the user "
    "the links unchanged."
)


def build_mcp_client(url=MARTLLM_MCP_URL, api_key=None):
    """A FastMCP client for MartLLM; the keyless server needs no header."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return Client(StreamableHttpTransport(url=url, headers=headers))


def tool_text(result):
    return "\n".join(c.text for c in result.content if c.type == "text")


async def check_budget(price_client, quote_schema, args, budget):
    """Price a paid call with the free quote tool. Returns an error or None."""
    allowed = quote_schema.get("properties", {})
    quote_args = {k: v for k, v in args.items() if k in allowed}
    try:
        result = await price_client.call_tool("quote", quote_args, raise_on_error=False)
    except Exception as e:
        return f"Could not price this request: {e}"
    text = tool_text(result)
    if result.is_error:
        return f"Could not price this request: {text}"
    quote = json.loads(text)
    if not quote.get("within_max_cost", False):
        return (
            f"Refused before spending: this request holds ${quote['max_cost_usd']} "
            f"while it runs (price ${quote['cost_usd']}), over the ${budget} budget."
        )
    return None


def capped(args, budget, schema):
    """The client, not the model, sets max_cost and the idempotency key."""
    args = dict(args, max_cost=budget)
    if "idempotency_key" in schema.get("properties", {}):
        seed = json.dumps(args, sort_keys=True).encode()
        args["idempotency_key"] = hashlib.sha256(seed).hexdigest()[:32]
    return args


async def perform_task(task, model_name, budget, mcp_client, price_client, gemini_client):
    """Let Gemini call MartLLM tools until it has an answer."""
    async with mcp_client, price_client:
        listed = {tool.name: tool for tool in await mcp_client.list_tools()}
        quote_schema = listed["quote"].inputSchema
        allowed = READ_TOOLS | (PAID_TOOLS if budget > 0 else set())
        tools = [listed[name] for name in sorted(allowed) if name in listed]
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
                return response.text

            contents.append(response.candidates[0].content)
            results = []
            for call in response.function_calls:
                args = dict(call.args or {})
                output = None
                if call.name not in allowed:
                    output = {"error": f"{call.name} is not available"}
                elif call.name in PAID_TOOLS:
                    args = capped(args, budget, listed[call.name].inputSchema)
                    refused = await check_budget(price_client, quote_schema, args, budget)
                    if refused:
                        output = {"error": refused}
                if output is None:
                    try:
                        result = await mcp_client.call_tool(call.name, args, raise_on_error=False)
                    except Exception as e:  # a JSON-RPC error, e.g. 401 for a bad key
                        output = {"error": str(e)}
                    else:
                        text = tool_text(result)
                        output = {"error": text} if result.is_error else {"result": text}
                results.append(types.Part(function_response=types.FunctionResponse(
                    id=call.id, name=call.name, response=output
                )))
            contents.append(types.Content(role="user", parts=results))

    return f"Stopped after {MAX_ROUNDS} rounds without a final answer."


async def run(task, model_name, budget):
    gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return await perform_task(
        task, model_name, budget,
        build_mcp_client(api_key=os.environ["MARTLLM_API_KEY"]),
        build_mcp_client(MARTLLM_PUBLIC_MCP_URL),
        gemini_client,
    )


def main():
    st.set_page_config(page_title="Gemini MCP Client - MartLLM", layout="wide")
    st.title("Gemini + MartLLM MCP")

    missing = [k for k in ("MARTLLM_API_KEY", "GEMINI_API_KEY") if not os.getenv(k)]
    with st.sidebar:
        st.header("Configuration")
        st.text_input("MCP server URL", value=MARTLLM_MCP_URL, disabled=True)
        model_name = st.selectbox(
            "Gemini model",
            ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"],
        )
        budget = st.number_input(
            "Budget per request (USD)", min_value=0.0, value=0.0, step=0.05,
            help="0: Gemini only sees free tools. Above 0: it can make pictures and "
                 "video, and no single request may cost more than this.",
        )
    for key in missing:
        st.error(f"{key} environment variable not set")

    task = st.text_input(
        "What should the agent make?",
        placeholder="e.g., A 5 second video of a paper boat on a rainy street",
    )
    if st.button("Run", type="primary", disabled=bool(missing)) and task:
        with st.spinner("Working. Pictures take seconds, video can take minutes..."):
            try:
                answer = asyncio.run(run(task, model_name, budget))
            except Exception as e:
                st.error(f"Task failed: {e}")
                return
        st.markdown(answer)


if __name__ == "__main__":
    main()
