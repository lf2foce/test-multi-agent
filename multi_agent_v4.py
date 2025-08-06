# -*- coding: utf-8 -*-
"""
FastAPI Multi-Agent Research System v4 - Based on Google AI Documentation
Based on: https://ai.google.dev/gemini-api/docs/llama-index?hl=vi&authuser=1
Flow: ResearchAgent → WriteAgent → ReviewAgent with SSE Streaming
"""

import asyncio
import json
from typing import Dict, List, Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
import os

# LlamaIndex imports theo hướng dẫn Google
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
app = FastAPI(title="Multi-Agent Research System v4")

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
    return FileResponse('multi_agent_v4.html')

# Pydantic models
class ChatMessage(BaseModel):
    message: str

# Thiết lập Gemini 2.5 Pro theo hướng dẫn Google
llm = GoogleGenAI(model="gemini-2.5-pro")

# Công cụ Google Search theo hướng dẫn
google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

llm_with_search = GoogleGenAI(
    model="gemini-2.5-pro",
    generation_config=types.GenerateContentConfig(tools=[google_search_tool])
)

# Các công cụ theo hướng dẫn Google AI Documentation
async def search_web(ctx: Context, query: str) -> str:
    """Useful for searching the web about a specific query or topic"""
    response = await llm_with_search.acomplete(f"""Please research given this query or topic,
    and return the result\n<query_or_topic>{query}</query_or_topic>""")
    return str(response)

async def record_notes(ctx: Context, notes: str, notes_title: str) -> str:
    """Useful for recording notes on a given topic."""
    current_state = await ctx.store.get("state")
    if "research_notes" not in current_state:
        current_state["research_notes"] = {}
    current_state["research_notes"][notes_title] = notes
    await ctx.store.set("state", current_state)
    return "Notes recorded."

async def write_report(ctx: Context, report_content: str) -> str:
    """Useful for writing a report on a given topic."""
    current_state = await ctx.store.get("state")
    current_state["report_content"] = report_content
    await ctx.store.set("state", current_state)
    return "Report written."

async def review_report(ctx: Context, review: str) -> str:
    """Useful for reviewing a report and providing feedback."""
    current_state = await ctx.store.get("state")
    current_state["review"] = review
    await ctx.store.set("state", current_state)
    return "Report reviewed."

# Tạo hệ thống đa tác nhân theo hướng dẫn Google
def create_multi_agent_workflow() -> AgentWorkflow:
    """Tạo AgentWorkflow theo hướng dẫn Google AI Documentation"""
    
    # ResearchAgent - tìm kiếm thông tin trên web
    research_agent = FunctionAgent(
        name="ResearchAgent",
        description="Tìm kiếm thông tin trên web về chủ đề đã cho.",
        system_prompt=(
            "Bạn là ResearchAgent tìm kiếm thông tin trên web về chủ đề đã cho. "
            "Sử dụng công cụ search_web để tìm kiếm thông tin và record_notes để lưu trữ thông tin nghiên cứu. "
            "Khi đã hoàn thành nghiên cứu và ghi chú, hãy chuyển giao cho WriteAgent để viết báo cáo."
        ),
        llm=llm,
        tools=[search_web, record_notes],
        can_handoff_to=["WriteAgent"],
    )
    
    # WriteAgent - viết báo cáo
    write_agent = FunctionAgent(
        name="WriteAgent",
        description="Viết báo cáo bằng thông tin mà ResearchAgent tìm thấy.",
        system_prompt=(
            "Bạn là WriteAgent viết báo cáo bằng thông tin mà ResearchAgent tìm thấy. "
            "Sử dụng thông tin nghiên cứu để tạo báo cáo toàn diện. "
            "Khi báo cáo đã được viết, hãy chuyển giao cho ReviewAgent để xem xét."
        ),
        llm=llm,
        tools=[write_report],
        can_handoff_to=["ReviewAgent"],
    )
    
    # ReviewAgent - xem xét báo cáo
    review_agent = FunctionAgent(
        name="ReviewAgent",
        description="Xem xét báo cáo và đưa ra ý kiến phản hồi.",
        system_prompt=(
            "Bạn là ReviewAgent xem xét báo cáo và đưa ra ý kiến phản hồi. "
            "Kiểm tra tính chính xác và đầy đủ của nội dung. "
            "Nếu báo cáo cần cải thiện, hãy đưa ra phản hồi cụ thể và chuyển lại cho WriteAgent. "
            "Chỉ phê duyệt báo cáo khi đạt tiêu chuẩn chất lượng."
        ),
        llm=llm,
        tools=[review_report],
        can_handoff_to=["WriteAgent"],
    )
    
    # Tạo AgentWorkflow
    workflow = AgentWorkflow(
        agents=[research_agent, write_agent, review_agent],
        root_agent="ResearchAgent",
        initial_state={
            "research_notes": {},
            "report_content": "Chưa được viết.",
            "review": "Cần xem xét.",
        }
    )
    
    return workflow

# SSE Streaming endpoint
@app.post("/api/chat/stream")
async def chat_stream_endpoint(message: ChatMessage):
    """SSE Streaming endpoint với cập nhật thời gian thực"""
    
    async def generate_stream():
        try:
            # Tạo workflow
            workflow = create_multi_agent_workflow()
            
            # Bắt đầu workflow
            handler = workflow.run(user_msg=message.message, max_iterations=30)
            
            # Stream events theo thời gian thực
            async for event in handler.stream_events():
                event_data = None
                
                if isinstance(event, AgentStream):
                    # Chỉ stream nếu có delta content
                    if event.delta and event.delta.strip():
                        event_data = {
                            "type": "agent_stream",
                            "data": {
                                "agent": getattr(event, 'current_agent_name', 'Unknown'),
                                "delta": event.delta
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
                    # Chỉ gửi agent output nếu không có streaming
                    event_data = {
                        "type": "agent_output",
                        "data": {
                            "agent": event.current_agent_name,
                            "response": str(event.response)
                        }
                    }
                
                # Chỉ gửi event nếu có data
                if event_data:
                    yield f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
            
            # Lấy kết quả cuối cùng
            result = await handler
            
            # Lấy trạng thái cuối cùng
            final_state = await handler.ctx.store.get("state", {})
            
            # Gửi kết quả cuối cùng
            final_data = {
                "type": "final_result",
                "data": {
                    "response": str(result),
                    "report_content": final_state.get("report_content", ""),
                    "research_notes": final_state.get("research_notes", {}),
                    "review": final_state.get("review", "")
                }
            }
            
            yield f"data: {json.dumps(final_data, ensure_ascii=False)}\n\n"
            
        except Exception as e:
            error_data = {
                "type": "error",
                "data": {"error": str(e)}
            }
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Multi-Agent Research System v4...")
    print("📖 Based on Google AI documentation: https://ai.google.dev/gemini-api/docs/llama-index")
    uvicorn.run(app, host="0.0.0.0", port=8004)