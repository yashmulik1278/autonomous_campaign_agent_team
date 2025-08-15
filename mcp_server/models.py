# mcp_server/models.py

from pydantic import BaseModel

class SearchRequest(BaseModel):
    """Request model for the web_search tool."""
    query: str

class WriteFileRequest(BaseModel):
    """Request model for the write_file tool."""
    filename: str
    content: str