"""
Streamlit UI for an MCP client wired to Floo's remote MCP server.

Unlike web_search_mcp there is no local server to start: Floo hosts the
server at https://api.getfloo.com/mcp (Streamable HTTP). This client only
owns the conversation - it passes Floo's tool definitions to Gemini, Gemini
decides which tool to call, and the client routes the call to Floo.

Auth is a Bearer header carrying your Floo API key (FLOO_KEY). OAuth is
also supported by the server for interactive clients; see the README.
"""
import os
import logging
import asyncio
import streamlit as st
from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from google import genai


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

FLOO_MCP_URL = os.getenv("FLOO_MCP_URL", "https://api.getfloo.com/mcp")

# Page configuration
st.set_page_config(
    page_title="Gemini MCP Client - Floo",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'mcp_client' not in st.session_state:
    st.session_state.mcp_client = None
if 'gemini_client' not in st.session_state:
    st.session_state.gemini_client = None

def build_mcp_client():
    """Build a FastMCP client for Floo's remote server, with Bearer auth."""
    floo_key = os.getenv("FLOO_KEY")
    if not floo_key:
        return None
    transport = StreamableHttpTransport(
        url=FLOO_MCP_URL,
        headers={"Authorization": f"Bearer {floo_key}"},
    )
    return Client(transport)

async def initialize_clients():
    """Initialize MCP and Gemini clients"""
    try:
        mcp_client = build_mcp_client()
        if mcp_client is None:
            st.error("FLOO_KEY environment variable not set")
            return None, None

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            st.error("GEMINI_API_KEY environment variable not set")
            return None, None

        gemini_client = genai.Client(api_key=api_key)

        return mcp_client, gemini_client

    except Exception as e:
        st.error(f"Error initializing clients: {str(e)}")
        return None, None

async def perform_task(task, model_name, temperature, mcp_client, gemini_client):
    """Run a task using Floo's MCP tools and Gemini"""
    try:
        async with mcp_client:
            # Test MCP connection
            tools = await mcp_client.list_tools()
            st.sidebar.success(f"Connected to Floo MCP server ({len(tools)} tools available)")

            # Generate response with Gemini
            response = await gemini_client.aio.models.generate_content(
                model=model_name,
                contents=(
                    f"{task}. Use the Floo MCP server tools to do the work: "
                    "Floo builds and runs production web apps, with hosting, "
                    "Postgres, auth, scheduled jobs and storage."
                ),
                config=genai.types.GenerateContentConfig(
                    temperature=temperature,
                    tools=[mcp_client.session],
                ),
            )
            return response.text

    except Exception as e:
        raise Exception(f"Task failed: {str(e)}")

def main():
    # Header
    st.markdown('<h2> MCP Client</h2>', unsafe_allow_html=True)
    st.markdown('(Google\'s Gemini API with FastMCP Integration, pointed at Floo\'s remote MCP server)', unsafe_allow_html=True)
    st.markdown("---")

    # Sidebar for configuration and status
    with st.sidebar:
        st.header("Configuration")

        # Server status
        mcp_url = st.text_input("MCP Server URL", value=FLOO_MCP_URL, disabled=True)

        # API Key status
        floo_key = os.getenv("FLOO_KEY")
        if floo_key:
            st.markdown('<p class="status-success"> Floo API Key: Configured</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="status-error"> Floo API Key: Not Set</p>', unsafe_allow_html=True)
            st.error("Please set FLOO_KEY environment variable")

        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            st.markdown('<p class="status-success"> Gemini API Key: Configured</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="status-error"> Gemini API Key: Not Set</p>', unsafe_allow_html=True)
            st.error("Please set GEMINI_API_KEY environment variable")

        # Model settings
        model_name = st.selectbox(
            "Gemini Model",
            ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"],
            index=0
        )

        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.1)

        st.markdown("---")

    # Main task interface

    task = st.text_input(
        "What should the agent build or run on Floo?",
        placeholder="e.g., Create a small web app with a Postgres database and deploy it",
        help="Describe an app or operations task; Gemini decides which Floo tools to call"
    )
    run_button = st.button("Run", type="primary", use_container_width=True)


    # Quick task suggestions
    st.subheader("Quick Task Suggestions")
    suggestions = [
        "List my Floo apps and their deploy status",
        "Create a Postgres database for a new project",
        "Show the recent logs for my app",
    ]

    cols = st.columns(len(suggestions))
    for i, suggestion in enumerate(suggestions):
        with cols[i]:
            if st.button(suggestion, key=f"suggestion_{i}", use_container_width=True):
                task = suggestion
                run_button = True

    # Process task
    if run_button and task:
        if not floo_key or not api_key:
            st.error("Please set your FLOO_KEY and GEMINI_API_KEY environment variables first")
            return

        with st.spinner("Initializing clients and running the task..."):
            try:
                # Initialize clients
                mcp_client, gemini_client = asyncio.run(initialize_clients())

                if mcp_client and gemini_client:
                    # Perform task
                    result = asyncio.run(perform_task(task, model_name, temperature, mcp_client, gemini_client))

                    # Display results
                    st.subheader(f"Results for: {task}")
                    st.markdown(result)
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Success message
                    st.success("Task completed successfully!")

            except Exception as e:
                st.error(f"Error: {str(e)}")
                logger.error(f"Task error: {e}")

    elif run_button and not task:
        st.warning("Please enter a task")


if __name__ == "__main__":
    main()
