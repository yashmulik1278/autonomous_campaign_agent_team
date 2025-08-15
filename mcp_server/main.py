# mcp_server/main.py

from fastapi import FastAPI, HTTPException
from .models import SearchRequest, WriteFileRequest
from . import tools

# Initialize the FastAPI application
app = FastAPI(
    title="Autonomous Campaign Team - MCP Tool Server",
    description="A server that exposes external tools via a Model Context Protocol (MCP).",
    version="1.0.0"
)

@app.get("/", tags=["Status"])
async def health_check():
    """Health check endpoint to ensure the server is running."""
    return {"status": "ok", "message": "MCP Tool Server is running."}

@app.post("/mcp/tools/web_search", tags=["Tools"])
async def mcp_web_search(request: SearchRequest):
    """
    MCP endpoint for the web_search tool.
    Takes a search query and returns comprehensive search results.
    """
    try:
        result = tools.web_search(request.query)
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/mcp/tools/write_file", tags=["Tools"])
async def mcp_write_file(request: WriteFileRequest):
    """
    MCP endpoint for the write_file tool.
    Takes a filename and content, and writes it to a local file.
    """
    try:
        result = tools.write_file(request.filename, request.content)
        return {"result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))