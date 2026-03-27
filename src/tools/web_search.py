from langchain.tools import Tool
from tavily import TavilyClient
import os

def search_web(query: str) -> str:
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "[search_error] No TAVILY_API_KEY configured."
    try:
        client = TavilyClient(api_key)
        response = client.search(query=query, num_results=5)
    except Exception as e:
        return f"[search_error] {type(e).__name__}: {e}"

    if response.get("answer"):
        return response["answer"]
    results = response.get("results") or []
    return results[0]["content"] if results else "No relevant information found."

def create_web_search_tool():
    return Tool.from_function(
        func=search_web,
        name="WebSearch",
        description="Searches the web for missing context or general information."
    )
