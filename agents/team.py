# agents/team.py

import os
import json
import operator
import requests
from typing import TypedDict, Annotated, List, Dict

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Initialize the Gemini 1.5 Pro model
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.7)

class GraphState(TypedDict):
    topic: str
    research_data: Dict
    strategy: str
    content_drafts: Dict
    review: Dict
    revision_count: Annotated[int, operator.add]

class MCPToolClient:
    """A client to interact with the MCP Tool Server."""
    def __init__(self, base_url: str = "http://127.0.0.1:8001"):
        self.base_url = base_url

    def _make_request(self, endpoint: str, data: dict) -> dict:
        """Helper to make POST requests to the server."""
        url = f"{self.base_url}{endpoint}"
        try:
            response = requests.post(url, json=data)
            response.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)
            return response.json()
        except requests.exceptions.RequestException as e:
            return {"error": f"Failed to connect to MCP server: {e}"}

    def web_search(self, query: str) -> str:
        """Calls the web_search tool on the MCP server."""
        response = self._make_request("/mcp/tools/web_search", {"query": query})
        return response.get("result", response.get("error", "Unknown error"))
    
    def write_file(self, filename: str, content: str) -> str:
        """Calls the write_file tool on the MCP server."""
        response = self._make_request("/mcp/tools/write_file", {"filename": filename, "content": content})
        return response.get("result", response.get("error", "Unknown error"))

# Instantiate the client for our agents to use
mcp_client = MCPToolClient()

# --- DEFINE THE EXPECTED JSON STRUCTURE ---
class ResearchReport(BaseModel):
    """Pydantic model for a structured research report."""
    research_summary: str = Field(description="A detailed, multi-paragraph summary of the research findings.")
    sources: list[str] = Field(description="A list of the top 5 most relevant URLs used for the analysis.")

class ContentDrafts(BaseModel):
    """Pydantic model for structured content drafts."""
    blog_post: str = Field(description="The full text for a comprehensive blog post, approximately 500 words.")
    linkedin_post: str = Field(description="The text for a professional LinkedIn post, approximately 150 words.")
    twitter_post: str = Field(description="The text for a casual Twitter post, under 280 characters.")

# --- AGENT NODE FUNCTIONS ---

def research_analyst_agent(state: GraphState) -> dict:
    """
    Researches the given topic using the web_search tool.
    """
    print("--- AGENT: Research Analyst ---")
    topic = state['topic']
    
    search_results = mcp_client.web_search(query=f"Comprehensive market research on {topic}")
    
    # Instantiate the parser with our Pydantic model
    parser = JsonOutputParser(pydantic_object=ResearchReport)
    
    prompt = ChatPromptTemplate.from_template(
        """You are a world-class research analyst. Your goal is to synthesize the provided search data into a structured report.
        
        SEARCH DATA:
        ---
        {search_results}
        ---
        
        Please format your response as a single, valid JSON object that adheres to the following schema:
        {format_instructions}
        """,
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    chain = prompt | llm | parser
    
    try:
        response_json = chain.invoke({"topic": topic, "search_results": search_results})
        return {"research_data": response_json}
    except Exception as e:
        print(f"Error in Research Analyst: {e}")
        return {"research_data": {"research_summary": "Error: Failed to get valid research data from the LLM.", "sources": []}}


def strategy_analyst_agent(state: GraphState) -> dict:
    """
    Analyzes research and creates a marketing strategy.
    """
    print("--- AGENT: Strategy Analyst ---")
    research_data = state['research_data']

    # --- HARDENING & SAFETY CHECK ---
    # Before using the data, check if the expected key exists.
    # If not, provide a default value to avoid a crash.
    research_summary = research_data.get('research_summary', 'No research summary was provided.')

    prompt = ChatPromptTemplate.from_template(
        """You are a senior marketing strategist. Your job is to analyze the following research data and produce a clear, actionable marketing plan.
        
        Research Data:
        {research_summary}

        If the research data indicates an error or is missing, acknowledge the problem and create a high-level, hypothetical strategy for the original topic: "The Rise of Vertical Farming in Urban Centers".
        
        Based on the data (or lack thereof), create a marketing strategy document in Markdown format. The document must include:
        1.  **Target Audience**: A detailed description of the ideal customer.
        2.  **Key Messaging Pillars**: 3-5 core messages to communicate.
        3.  **SWOT Analysis**: Strengths, Weaknesses, Opportunities, and Threats."""
    )
    
    chain = prompt | llm | StrOutputParser()
    strategy_doc = chain.invoke({"research_summary": research_summary})
    
    return {"strategy": strategy_doc}


def content_creator_agent(state: GraphState) -> dict:
    """
    Generates content based on the marketing strategy. Handles revisions.
    """
    print("--- AGENT: Content Creator ---")
    strategy = state['strategy']
    
    # Instantiate the parser with our new Pydantic model
    parser = JsonOutputParser(pydantic_object=ContentDrafts)
    
    # Check for feedback from the reviewer for revisions
    if state.get('review') and state['review'].get('decision') == 'FAIL':
        print("   (Revising content based on feedback...)")
        feedback = state['review']['feedback']
        revision_instruction = f"""
        **IMPORTANT: This is a revision.** You must address the following feedback from the reviewer:
        ---
        {feedback}
        ---
        Please generate a new version of the content that corrects these issues, following the original strategy.
        """
    else:
        revision_instruction = ""

    prompt = ChatPromptTemplate.from_template(
        """You are a creative and versatile copywriter. Your task is to generate engaging content based on the provided marketing strategy.
        Adhere strictly to the key messages and target audience outlined in the strategy.
        
        {revision_instruction}
        
        MARKETING STRATEGY:
        ---
        {strategy}
        ---
        
        Please format your response as a single, valid JSON object that adheres to the following schema:
        {format_instructions}
        """,
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    chain = prompt | llm | parser
    
    try:
        response_json = chain.invoke({"strategy": strategy, "revision_instruction": revision_instruction})
        return {"content_drafts": response_json, "revision_count": 1}
    except Exception as e:
        print(f"Error in Content Creator Agent: {e}")
        return {"content_drafts": {"error": "Could not generate content drafts."}, "revision_count": 1}


def reviewer_qa_agent(state: GraphState) -> dict:
    """
    Reviews content against the strategy and provides a PASS/FAIL decision.
    """
    print("--- AGENT: Reviewer & QA ---")
    strategy = state['strategy']
    content_drafts = state['content_drafts']
    
    prompt = ChatPromptTemplate.from_template(
        """You are a meticulous editor and QA specialist. Your task is to review the generated content against the provided marketing strategy.
        Check for alignment, tone, clarity, and factual consistency.
        
        Marketing Strategy:
        ---
        {strategy}
        ---
        
        Content Drafts:
        ---
        Blog Post: {blog_post}
        LinkedIn Post: {linkedin_post}
        Twitter Post: {twitter_post}
        ---
        
        Your output MUST be a single word, "PASS" or "FAIL", followed by a short, constructive critique on a new line.
        If the content is good, the critique can be a simple "Looks good."
        
        Example 1:
        PASS
        The content aligns perfectly with the key messaging and target audience.
        
        Example 2:
        FAIL
        The blog post's tone is too casual and does not match the professional target audience identified in the strategy.
        """
    )
    
    chain = prompt | llm | StrOutputParser()
    review_text = chain.invoke({
        "strategy": strategy,
        "blog_post": content_drafts.get("blog_post", ""),
        "linkedin_post": content_drafts.get("linkedin_post", ""),
        "twitter_post": content_drafts.get("twitter_post", ""),
    })
    
    try:
        lines = review_text.strip().split('\n')
        decision = lines[0].upper()
        feedback = "\n".join(lines[1:]).strip()
        return {"review": {"decision": decision, "feedback": feedback}}
    except (IndexError, AttributeError):
        return {"review": {"decision": "FAIL", "feedback": "Error parsing review output."}}