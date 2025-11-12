#!/usr/bin/env python3
"""LangChain Agent for retrieving patient data and structuring doctor notes"""

import os
import asyncio
from langchain_ibm import ChatWatsonx
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

from mcp_client1 import get_mcp_tools_sync

load_dotenv()

# Get MCP tools
mcp_tools = get_mcp_tools_sync()
print(f"Loaded {len(mcp_tools)} tools from MCP server")

# Create Watsonx LLM
llm = ChatWatsonx(
    model_id="ibm/granite-3-8b-instruct",
    url=os.getenv("WATSONX_URL"),
    apikey=os.getenv("WATSONX_APIKEY"),
    project_id=os.getenv("WATSONX_PROJECT_ID"),
    params={
        "decoding_method": "greedy",
        "temperature": 0,
        "max_new_tokens": 2000
    }
)

# Create agent with MCP tools
agent_executor = create_agent(llm, mcp_tools)

# Test with sample doctor notes
async def main():
    patient_name = "John Smith"
    raw_notes = """Patient came in with persistent headache for 3 days. 
    Reports stress at work and not sleeping well. 
    BP 140/90, HR 78. Head looks normal on exam. 
    No fever. Gave ibuprofen and advised rest. 
    Come back if it gets worse. Might be tension headache."""
    
    user_query = f"""
    Patient name: {patient_name}
    
    Raw doctor notes:
    {raw_notes}
    
    Please:
    1. Retrieve patient data for {patient_name}
    2. Use that data and the raw notes to structure a professional SOAP format doctor note
    Make sure to note any allergies and chronic conditions in the assessment/plan."""
    
    print(f"Patient: {patient_name}\n")
    print(f"Raw Notes:\n{raw_notes}\n")
    print("Processing...\n")
    
    response = await agent_executor.ainvoke({"messages": [HumanMessage(content=user_query)]})
    
    # Extract the final response message
    final_message = response['messages'][-1].content
    print(f"Structured Output:\n{final_message}")

if __name__ == "__main__":
    asyncio.run(main())