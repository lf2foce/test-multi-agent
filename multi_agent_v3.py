# -*- coding: utf-8 -*-
"""
FastAPI Multi-Agent Research System v3 - Bare Minimal
Based on Google AI documentation: https://ai.google.dev/gemini-api/docs/llama-index
Flow: ResearchAgent → WriteAgent → ReviewAgent with Streaming Support
"""

import asyncio
import uuid
import json
from typing import Dict, List, Any
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# LlamaIndex imports
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import (
    AgentWorkflow,
    FunctionAgent,
    AgentInput,
    AgentOutput,
    AgentStream,
    ToolCall,
    ToolCallResult
)
from google.genai import types

load_dotenv()

# FastAPI app setup
app = FastAPI(title="Multi-Agent Research System v3")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
async def read_index():
    return FileResponse('multi_agent_v3.html')

# Pydantic models
class ChatMessage(BaseModel):
    message: str

# Initialize LLM with Google Search tool
google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

llm_with_search = GoogleGenAI(
    model="gemini-2.0-flash",
    generation_config=types.GenerateContentConfig(tools=[google_search_tool]),
    temperature=0.1
)

llm = GoogleGenAI(
    model="gemini-2.5-pro",
    temperature=0.1,
    streaming=True
)

# Tool functions from Google AI documentation
async def search_web(ctx: Context, query: str) -> str:
    """Useful for searching the web about a specific query or topic"""
    response = await llm_with_search.acomplete(f"""Please research given this query or topic,
    and return the result\n<query_or_topic>{query}</query_or_topic>""")
    return str(response)

async def record_notes(ctx: Context, notes: str, notes_title: str) -> str:
    """Useful for recording notes on a given topic."""
    current_state = await ctx.store.get("state", {})
    if "research_notes" not in current_state:
        current_state["research_notes"] = {}
    current_state["research_notes"][notes_title] = notes
    await ctx.store.set("state", current_state)
    return "Notes recorded."

async def write_report(ctx: Context, report_content: str) -> str:
    """Useful for writing a report on a given topic."""
    current_state = await ctx.store.get("state", {})
    current_state["report_content"] = report_content
    await ctx.store.set("state", current_state)
    return "Report written."

async def review_report(ctx: Context, review: str) -> str:
    """Useful for reviewing a report and providing feedback."""
    current_state = await ctx.store.get("state", {})
    current_state["review"] = review
    await ctx.store.set("state", current_state)
    return "Report reviewed."

async def approve_final_report(ctx: Context, final_summary: str) -> str:
    """Useful for approving the final report and completing the workflow."""
    current_state = await ctx.store.get("state", {})
    current_state["final_summary"] = final_summary
    current_state["workflow_completed"] = True
    await ctx.store.set("state", current_state)
    return f"Final report approved and completed. Summary: {final_summary}"

def create_multi_agent_workflow() -> AgentWorkflow:
    """Create AgentWorkflow according to Google AI documentation"""
    
    # Research Agent
    research_agent = FunctionAgent(
        name="ResearchAgent",
        description="Useful for searching the web about a specific topic and recording notes about the topic.",
        system_prompt=(
            "You are a ResearchAgent that can search the web about a specific topic and record notes about the topic. "
            "Always explain your thought process before taking action. "
            "When you have finished recording notes and are satisfied, you should hand off control to WriteAgent to write a report about this topic."
        ),
        llm=llm,
        tools=[search_web, record_notes],
        can_handoff_to=["WriteAgent"],
    )
    
    # Write Agent
    write_agent = FunctionAgent(
        name="WriteAgent",
        description="Useful for writing a report based on research notes.",
        system_prompt=(
            "You are a WriteAgent that writes reports based on research notes. "
            "Always explain your thought process before writing the report. "
            "Use the research notes to create a comprehensive report. "
            "When the report has been written, hand off control to ReviewAgent for review."
        ),
        llm=llm,
        tools=[write_report],
        can_handoff_to=["ReviewAgent", "ResearchAgent"],
    )
    
    # Review Agent
    review_agent = FunctionAgent(
        name="ReviewAgent",
        description="Useful for reviewing a report and providing feedback.",
        system_prompt=(
            "You are a ReviewAgent that reviews reports and provides feedback. "
            "Check the accuracy and completeness of the content. "
            "If the report needs improvement, provide specific feedback using review_report tool and hand back to WriteAgent. "
            "If the report meets quality standards and is approved, use approve_final_report tool with a summary to complete the workflow. "
            "Do NOT hand off to any other agent when using approve_final_report - this completes the task."
        ),
        llm=llm,
        tools=[review_report, approve_final_report],
        can_handoff_to=["WriteAgent"],
    )
    
    # Create AgentWorkflow
    workflow = AgentWorkflow(
        agents=[research_agent, write_agent, review_agent],
        root_agent="ResearchAgent",
        initial_state={
            "research_notes": {},
            "report_content": "Not written yet.",
            "review": "Review required.",
        }
    )
    
    return workflow

# Streaming endpoint
@app.post("/api/chat/stream")
async def chat_stream_endpoint(message: ChatMessage):
    """Streaming endpoint with real-time updates"""
    
    async def generate_stream():
        try:
            # Create workflow
            workflow = create_multi_agent_workflow()
            
            # Start workflow
            handler = workflow.run(user_msg=message.message, max_iterations=40)
            
            # Stream events as they come
            async for event in handler.stream_events():
                event_data = {"type": "unknown", "data": {}}
                
                if isinstance(event, AgentInput):
                    event_data = {
                        "type": "agent_input",
                        "data": {
                            "agent": event.current_agent_name,
                            "message": str(event.input)
                        }
                    }
                    
                elif isinstance(event, AgentStream):
                    # Remove "assistant:" prefix from delta
                    delta = event.delta
                    if delta and delta.startswith("assistant:"):
                        delta = delta.replace("assistant:", "").strip()
                    
                    event_data = {
                        "type": "agent_stream",
                        "data": {
                            "agent": getattr(event, 'current_agent_name', 'Unknown'),
                            "delta": delta
                        }
                    }
                    
                elif isinstance(event, ToolCall):
                    event_data = {
                        "type": "tool_call",
                        "data": {
                            "tool_name": event.tool_name,
                            "arguments": str(event.tool_kwargs)
                        }
                    }
                    
                elif isinstance(event, ToolCallResult):
                    event_data = {
                        "type": "tool_result",
                        "data": {
                            "tool_name": event.tool_name,
                            "result": str(event.tool_output)
                        }
                    }
                    
                elif isinstance(event, AgentOutput):
                    # Remove "assistant:" prefix from response
                    response = str(event.response)
                    if response.startswith("assistant:"):
                        response = response.replace("assistant:", "").strip()
                    
                    event_data = {
                        "type": "agent_output",
                        "data": {
                            "agent": event.current_agent_name,
                            "response": response
                        }
                    }
                
                # Send event as SSE
                yield f"data: {json.dumps(event_data)}\n\n"
            
            # Get final result
            result = await handler
            
            # Get final state
            final_state = await handler.ctx.store.get("state", {})
            
            # Debug: Print final state
            print(f"DEBUG: Final state: {final_state}")
            
            # Send final result
            # Remove "assistant:" prefix from final result
            final_response = str(result)
            if final_response.startswith("assistant:"):
                final_response = final_response.replace("assistant:", "").strip()
            
            # If workflow is completed, use the full report content as the main response
            if final_state.get("workflow_completed", False):
                main_response = final_state.get("report_content", final_response)
                final_summary = final_state.get("final_summary", "")
                if final_summary:
                    main_response = f"{final_summary}\n\n--- FULL REPORT ---\n\n{main_response}"
            else:
                main_response = final_response
            
            final_data = {
                "type": "final_result",
                "data": {
                    "response": main_response,
                    "report_content": final_state.get("report_content", ""),
                    "research_notes": final_state.get("research_notes", {}),
                    "review": final_state.get("review", ""),
                    "workflow_completed": final_state.get("workflow_completed", False),
                    "final_summary": final_state.get("final_summary", "")
                }
            }
            
            # Debug: Print final data being sent
            print(f"DEBUG: Final data being sent: {final_data}")
            
            yield f"data: {json.dumps(final_data)}\n\n"
            
        except Exception as e:
            error_data = {
                "type": "error",
                "data": {"error": str(e)}
            }
            yield f"data: {json.dumps(error_data)}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )

# Removed regular chat endpoint - only streaming now

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Multi-Agent Research System v3...")
    print("📖 Based on Google AI documentation: https://ai.google.dev/gemini-api/docs/llama-index")
    uvicorn.run(app, host="0.0.0.0", port=8004)