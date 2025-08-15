# graph_orchestrator.py

import uuid
from langgraph.graph import StateGraph, END

# Import the state, agents, and client from our team file
from agents.team import (
    GraphState,
    research_analyst_agent,
    strategy_analyst_agent,
    content_creator_agent,
    reviewer_qa_agent,
    mcp_client  # We need the client to write the final file
)

# --- DEFINE GRAPH EDGES ---

def check_review(state: GraphState) -> str:
    """
    Conditional edge: Determines the next step after a review.
    
    - If the review is 'PASS', the workflow ends.
    - If the review is 'FAIL' and revisions are within limit, it goes back to content creation.
    - If the revision limit is exceeded, the workflow ends to prevent infinite loops.
    """
    print("--- CONDITIONAL EDGE: Checking Review ---")
    review_decision = state['review'].get('decision', 'FAIL')
    revision_count = state['revision_count']
    
    # Maximum number of revisions allowed
    MAX_REVISIONS = 2

    if review_decision == 'PASS':
        print("   - DECISION: PASS. Finishing workflow.")
        return "finish"
    elif revision_count >= MAX_REVISIONS:
        print(f"   - DECISION: FAIL, but revision limit ({MAX_REVISIONS}) reached. Finishing workflow.")
        return "finish"
    else:
        print("   - DECISION: FAIL. Returning to content creator for revision.")
        return "create_content"

# --- BUILD THE GRAPH ---

# 1. Initialize the graph with our state object
workflow = StateGraph(GraphState)

# 2. Add the agent nodes
workflow.add_node("research", research_analyst_agent)
workflow.add_node("strategize", strategy_analyst_agent)
workflow.add_node("create_content", content_creator_agent)
workflow.add_node("review_content", reviewer_qa_agent)

# 3. Define the connections between the nodes

# The workflow starts at the research node
workflow.set_entry_point("research")

# Sequential connections
workflow.add_edge("research", "strategize")
workflow.add_edge("strategize", "create_content")
workflow.add_edge("create_content", "review_content")

# The critical conditional edge for the review loop
workflow.add_conditional_edges(
    "review_content",
    check_review,
    {
        "finish": END,
        "create_content": "create_content"
    }
)

# 4. Compile the graph into a runnable application
app = workflow.compile()

# --- RUN THE WORKFLOW ---

if __name__ == "__main__":
    print("🚀 Starting Autonomous Market Research & Content Campaign Team...")
    
    topic = "The Rise of Vertical Farming in Urban Centers"
    initial_input = {
        "topic": topic,
        "revision_count": 0,
    }

    print(f"   - Topic: '{topic}'")
    print("-" * 50)
    
    run_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": run_id}}

    # Use .invoke() to run the graph from start to finish and get the final state.
    # This replaces the entire for loop.
    final_state = app.invoke(initial_input, config=config)

    print("-" * 50)
    print("✅ Workflow Finished!")

    # --- COMPILE AND SAVE FINAL REPORT ---
    # Now, final_state is the complete state dictionary and will contain the 'topic' key.
    if final_state:
        print("   - Compiling final report...")
        
        final_report = f"# Marketing Campaign Report: {final_state['topic']}\n\n"
        
        final_report += "## 1. Research Summary\n\n"
        final_report += final_state['research_data'].get('research_summary', 'N/A') + "\n\n"
        
        final_report += "## 2. Marketing Strategy\n\n"
        final_report += final_state['strategy'] + "\n\n"
        
        final_report += "## 3. Final Content Drafts\n\n"
        final_report += "### Blog Post\n"
        final_report += final_state['content_drafts'].get('blog_post', 'N/A') + "\n\n"
        final_report += "### LinkedIn Post\n"
        final_report += final_state['content_drafts'].get('linkedin_post', 'N/A') + "\n\n"
        final_report += "### Twitter Post\n"
        final_report += final_state['content_drafts'].get('twitter_post', 'N/A') + "\n\n"
        
        save_status = mcp_client.write_file("campaign_report.md", final_report)
        print(f"   - {save_status}")