# Gemini MCP client with Magic Hour's remote MCP server

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastMCP](https://img.shields.io/badge/FastMCP-2.11+-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45+-FF4B4B)

**A Streamlit client that lets Gemini make images, video and audio through
Magic Hour's hosted MCP server, and only spends credits when you allow it.**

---

## 1. What this shows

[`floo_mcp`](../floo_mcp/) points a client at a remote server and hands Gemini
the whole MCP session. This example keeps the remote server and adds two things
you need once tools cost money or take minutes:

| | `floo_mcp` | `magic_hour_mcp` (this project) |
|---|---|---|
| Who runs the tool loop | the Gemini SDK (`tools=[session]`) | this client, about 30 lines |
| Which tools Gemini sees | all of them | read-only ones until you tick **Allow generation** |
| How that is decided | n/a | the server's `readOnlyHint` tool annotation |
| Long jobs | n/a | start, get a project id, then wait on that id |

[Magic Hour](https://magichour.ai) generates and edits images, video and audio.
Its [MCP server](https://docs.magichour.ai/integration/model-context-protocol)
is at `https://mcp.magichour.ai/` (Streamable HTTP). `?profile=core` lists a
smaller set of common tools; remove it to list every tool.

## 2. Run it

### Install

```bash
git clone https://github.com/genieincodebottle/generative-ai.git
cd generative-ai/genai-usecases/mcp/magic_hour_mcp

pip install uv
uv venv
source .venv/bin/activate      # Linux / macOS
# .venv\Scripts\activate       # Windows PowerShell or cmd

uv pip install -r requirements.txt
```

### Keys

Create a `.env` file in this directory:

```bash
# https://magichour.ai/developer
MAGIC_HOUR_API_KEY=your-magic-hour-api-key

# Free key: https://aistudio.google.com/app/apikey
GEMINI_API_KEY=your-gemini-api-key
```

### Start the client

```bash
streamlit run gemini_mcp_client.py
```

Open http://localhost:8501. Start with "How many credits do I have?", which
works with generation off. Then tick **Allow generation** and ask for an image.

## 3. How it works

1. `list_tools()` returns each tool with its annotations. The client keeps the
   ones marked `readOnlyHint`, or all of them if you ticked the box.
2. Each MCP tool becomes a Gemini `FunctionDeclaration`. The MCP input schema
   goes in as is, through `parameters_json_schema`.
3. When Gemini asks for a tool, the client checks the name against the allowed
   list again, calls the server, and sends the result back.
4. `generate_image` returns a project id at once. Gemini passes it to
   `wait_for_image_project`, which returns the download URL.

## 4. If something goes wrong

| symptom | cause | fix |
|---|---|---|
| `... environment variable not set` | no key in `.env` | add both keys as above |
| Gemini says authentication is required | wrong Magic Hour key | check the key. The server lists its tools either way, so only a tool call shows this |
| Gemini asks you to allow generation | the box is not ticked | tick **Allow generation** |
| A video takes minutes | expected | wait. If it stops, ask again with the same project id |

## 5. Limitations

- **Generation spends Magic Hour credits.** The checkbox is one switch for the
  whole task. For unattended use, confirm each call instead.
- **Annotations are the server's own claim.** That is fine for a server you
  trust. For one you do not, keep your own list of allowed tools.
- **Not run end to end with real keys.** The connection, the tool filter and the
  loop were run against the live server with a placeholder Magic Hour key and
  scripted model replies.
