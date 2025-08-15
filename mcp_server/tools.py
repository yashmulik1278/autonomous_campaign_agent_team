# mcp_server/tools.py

import os
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables from .env file
load_dotenv()

# Ensure the output directory exists
os.makedirs("output", exist_ok=True)

# Initialize the Tavily client
try:
    tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
except KeyError:
    print("🚨 TAVILY_API_KEY not found in environment variables. Please set it in your .env file.")
    tavily_client = None

def web_search(query: str) -> str:
    """
    Performs a web search using the Tavily client.

    Args:
        query: The search query string.

    Returns:
        A concatenated string of search results or an error message.
    """
    if not tavily_client:
        return "Error: Tavily client is not initialized. Check API key."
    try:
        print(f"-> Tool: Performing web search for '{query}'...")
        # The `search` method returns a dictionary of results.
        # We'll focus on the 'results' which is a list of articles.
        results = tavily_client.search(query, search_depth="advanced")
        # Concatenate the content of the search results for the LLM
        return "\n".join([item["content"] for item in results["results"]])
    except Exception as e:
        return f"Error during web search: {e}"

def write_file(filename: str, content: str) -> str:
    """
    Writes content to a file in the 'output' directory.

    Args:
        filename: The name of the file to write.
        content: The content to write to the file.

    Returns:
        A success or error message string.
    """
    try:
        # Sanitize filename to prevent directory traversal
        safe_filename = os.path.basename(filename)
        filepath = os.path.join("output", safe_filename)
        
        print(f"-> Tool: Writing file to '{filepath}'...")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote content to {filepath}"
    except Exception as e:
        return f"Error writing file: {e}"