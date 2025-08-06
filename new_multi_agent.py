# -*- coding: utf-8 -*-
"""
FastAPI Multi-Agent Research System với LlamaIndex AgentWorkflow
Dựa trên tài liệu Google AI: https://ai.google.dev/gemini-api/docs/llama-index
Luồng: ResearchAgent → WriteAgent → ReviewAgent với Streaming Support
"""

import asyncio
import uuid
import json
from typing import Dict, List, Any, AsyncGenerator
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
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
app = FastAPI(title="Multi-Agent Research System with LlamaIndex")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatMessage(BaseModel):
    message: str

class WorkflowStep(BaseModel):
    step: int
    agent: str
    action: str
    content: str
    timestamp: str

# Global storage
chat_sessions: Dict[str, Dict] = {}
workflow_steps: Dict[str, List[WorkflowStep]] = {}

# Initialize LLM với Google Search tool
google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

llm_with_search = GoogleGenAI(
    model="gemini-2.0-flash",
    generation_config=types.GenerateContentConfig(tools=[google_search_tool]),
    temperature=0.1
)

llm = GoogleGenAI(
    model="gemini-2.0-flash",
    temperature=0.1,
    streaming=True
)

# Helper function để log workflow steps
def log_workflow_step(session_id: str, agent: str, action: str, content: str):
    """Log workflow step với emoji và timestamp"""
    if session_id not in workflow_steps:
        workflow_steps[session_id] = []
    
    emoji_map = {
        "ResearchAgent": "🔍",
        "WriteAgent": "✍️", 
        "ReviewAgent": "📝",
        "System": "⚙️"
    }
    
    # Tự động tính step number
    step_number = len(workflow_steps[session_id]) + 1
    
    step_data = WorkflowStep(
        step=step_number,
        agent=f"{emoji_map.get(agent, '🤖')} {agent}",
        action=action,
        content=content[:200] + "..." if len(content) > 200 else content,
        timestamp=datetime.now().isoformat()
    )
    
    workflow_steps[session_id].append(step_data)
    print(f"📝 Step {step_number}: {agent} - {action}: {content[:100]}...")

# Tool functions theo Google AI documentation
async def search_web(ctx: Context, query: str) -> str:
    """Hữu ích để tìm kiếm trên web về một truy vấn hoặc chủ đề cụ thể"""
    print(f"🔍 Searching web for: {query}")
    
    try:
        response = await llm_with_search.acomplete(
            f"""Research the following query using Google Search and provide detailed information with CLEAN, REAL website URLs.
            
            CRITICAL REQUIREMENTS FOR URLs:
            1. EXTRACT the original website domain from search results (e.g., investopedia.com, bankrate.com, wikipedia.org)
            2. NEVER use vertexaisearch.cloud.google.com or any redirect URLs
            3. NEVER include long query parameters or tracking codes
            4. Use clean, short URLs like: https://investopedia.com, https://bankrate.com, https://wikipedia.org
            5. If you find a redirect URL, extract the actual domain name and create a clean URL
            
            FORMATTING REQUIREMENTS:
            1. For each fact, add the clean URL directly after the statement: https://domain.com
            2. Keep URLs SHORT and CLEAN - just domain + main path if needed
            3. DO NOT use brackets [ ] around URLs in the main content
            4. At the end, create "**Nguồn tham khảo:**" section with:
               - Website name (not full URL)
               - Clean, short URL
            
            Example format:
            "Artificial intelligence is advancing rapidly https://techcrunch.com. Recent studies show 40% growth https://mit.edu."
            
            **Nguồn tham khảo:**
            - TechCrunch - https://techcrunch.com
            - MIT Research - https://mit.edu
            
            Query to research: {query}
            
            IMPORTANT: 
            - Only use REAL website URLs from actual news sites, organizations, and authoritative sources
            - NEVER use vertexaisearch.cloud.google.com or similar redirect URLs
            - Extract the original source URL from search results
            - If you cannot find real URLs, clearly state the information source without fake URLs"""
        )
        
        # Log to workflow steps
        session_id = await ctx.store.get("session_id", "unknown")
        log_workflow_step(
            session_id, 
            "ResearchAgent", 
            "Web Search", 
            f"Query: {query}"
        )
        
        return str(response)
        
    except Exception as e:
        error_msg = f"Search failed: {str(e)}"
        print(f"❌ {error_msg}")
        return error_msg

async def record_notes(ctx: Context, notes: str, notes_title: str) -> str:
    """Hữu ích để ghi chú về một chủ đề cụ thể"""
    print(f"📝 Recording notes: {notes_title} ({len(notes)} characters)")
    
    # Stream the note-taking process
    await ctx.stream_token(f"\n📝 **Đang ghi chú: {notes_title}**\n\n")
    await ctx.stream_token(f"**Nội dung ghi chú:**\n{notes}\n\n")
    
    current_state = await ctx.store.get("state", {})
    if "research_notes" not in current_state:
        current_state["research_notes"] = {}
    current_state["research_notes"][notes_title] = notes
    await ctx.store.set("state", current_state)
    
    # Log to workflow steps
    session_id = await ctx.store.get("session_id", "unknown")
    log_workflow_step(
        session_id, 
        "ResearchAgent", 
        "Record Notes", 
        f"{notes_title}: {notes[:100]}..."
    )
    
    await ctx.stream_token("✅ Ghi chú đã được lưu thành công.\n\n")
    
    return "Notes recorded."

async def write_report(ctx: Context, report_content: str) -> str:
    """Hữu ích để viết báo cáo về một chủ đề cụ thể."""
    print(f"✍️ Writing report ({len(report_content)} characters)")
    
    current_state = await ctx.store.get("state", {})
    current_state["report_content"] = report_content
    await ctx.store.set("state", current_state)
    
    # Log to workflow steps
    session_id = await ctx.store.get("session_id", "unknown")
    log_workflow_step(
        session_id, 
        "WriteAgent", 
        "Write Report", 
        f"Report completed ({len(report_content)} chars)"
    )
    
    return "Report written."

async def review_report(ctx: Context, review: str) -> str:
    """Hữu ích để xem xét báo cáo và cung cấp phản hồi."""
    print(f"📋 Reviewing report")
    
    current_state = await ctx.store.get("state", {})
    current_state["review"] = review
    await ctx.store.set("state", current_state)
    
    # Log to workflow steps
    session_id = await ctx.store.get("session_id", "unknown")
    log_workflow_step(
        session_id, 
        "ReviewAgent", 
        "Review Report", 
        review[:100] + "..." if len(review) > 100 else review
    )
    
    return "Report reviewed."

def create_multi_agent_workflow(session_id: str) -> AgentWorkflow:
    """Tạo AgentWorkflow theo Google AI documentation"""
    
    # Research Agent - theo documentation
    research_agent = FunctionAgent(
        name="ResearchAgent",
        description="Hữu ích để tìm kiếm thông tin trên web về một chủ đề cụ thể và ghi chú về chủ đề đó.",
        system_prompt=(
            "Bạn là ResearchAgent có thể tìm kiếm thông tin trên web về một chủ đề cụ thể và ghi chú về chủ đề đó. "
            "\n\nQUAN TRỌNG: Khi tìm kiếm web, bạn PHẢI:"
            "1. Đảm bảo thu thập URL THỰC TẾ từ các trang web gốc (không phải redirect URLs)"
            "2. TRÁNH sử dụng vertexaisearch.cloud.google.com hoặc các URL redirect tương tự"
            "3. Chỉ sử dụng URL từ các trang web thật như: cnn.com, bbc.com, wikipedia.org, vnexpress.net, etc."
            "4. Bao gồm link nguồn cụ thể cho mọi thông tin quan trọng"
            "5. Không sử dụng text chung chung như '(Nguồn: Ghi chú nghiên cứu)'"
            "6. Yêu cầu AI trích xuất URL gốc từ kết quả tìm kiếm"
            "\nHãy luôn giải thích quá trình suy nghĩ của bạn trước khi thực hiện hành động. "
            "Ví dụ: 'Tôi sẽ tìm kiếm thông tin về [chủ đề] để hiểu rõ hơn về...' hoặc 'Bây giờ tôi sẽ ghi chú những thông tin quan trọng về...' "
            "Khi đã ghi chú xong và bạn hài lòng, bạn nên chuyển quyền điều khiển cho WriteAgent để viết báo cáo về chủ đề này."
        ),
        llm=llm,
        tools=[search_web, record_notes],
        can_handoff_to=["WriteAgent"],
    )
    
    # Write Agent - theo documentation
    write_agent = FunctionAgent(
        name="WriteAgent",
        description="Hữu ích để viết báo cáo dựa trên ghi chú nghiên cứu.",
        system_prompt=(
            "Bạn là WriteAgent viết báo cáo dựa trên ghi chú nghiên cứu. "
            "Hãy luôn giải thích quá trình suy nghĩ của bạn trước khi viết báo cáo. "
            "Ví dụ: 'Dựa trên các ghi chú nghiên cứu, tôi sẽ viết một báo cáo về...' hoặc 'Tôi sẽ tổ chức thông tin theo cấu trúc...' "
            "\n\nQUAN TRỌNG: Khi viết báo cáo, bạn PHẢI:"
            "1. Sử dụng tất cả thông tin từ ghi chú nghiên cứu"
            "2. Bao gồm TẤT CẢ các nguồn tham khảo và link từ ghi chú nghiên cứu"
            "3. Thêm phần '**Nguồn tham khảo:**' ở cuối báo cáo với danh sách đầy đủ các nguồn"
            "4. Đảm bảo mỗi thông tin quan trọng đều có nguồn trích dẫn rõ ràng"
            "\nSử dụng ghi chú nghiên cứu để tạo một báo cáo toàn diện với đầy đủ nguồn tham khảo. "
            "Khi báo cáo đã được viết xong, hãy chuyển quyền điều khiển cho ReviewAgent để xem xét."
        ),
        llm=llm,
        tools=[write_report],
        can_handoff_to=["ReviewAgent", "ResearchAgent"],
    )
    
    # Review Agent - theo documentation
    review_agent = FunctionAgent(
        name="ReviewAgent",
        description="Hữu ích để xem xét báo cáo và cung cấp phản hồi.",
        system_prompt=(
            "Bạn là ReviewAgent xem xét báo cáo và cung cấp phản hồi. "
            "\nKhi xem xét báo cáo, bạn PHẢI kiểm tra:"
            "1. Tính chính xác và đầy đủ của nội dung"
            "2. Chất lượng tổng thể của báo cáo"
            "3. QUAN TRỌNG: Có đầy đủ nguồn tham khảo và trích dẫn không"
            "4. Có phần '**Nguồn tham khảo:**' với danh sách link đầy đủ không"
            "5. Các thông tin quan trọng có được trích dẫn nguồn rõ ràng không"
            "\nNếu báo cáo thiếu nguồn tham khảo hoặc trích dẫn, hãy yêu cầu WriteAgent bổ sung. "
            "Nếu báo cáo cần cải thiện về nội dung hoặc nguồn, hãy cung cấp phản hồi cụ thể và chuyển lại cho WriteAgent. "
            "Chỉ phê duyệt báo cáo khi nó đạt yêu cầu về nội dung VÀ có đầy đủ nguồn tham khảo."
        ),
        llm=llm,
        tools=[review_report],
        can_handoff_to=["WriteAgent"],
    )
    
    # Tạo AgentWorkflow theo documentation
    workflow = AgentWorkflow(
        agents=[research_agent, write_agent, review_agent],
        root_agent="ResearchAgent",
        initial_state={
            "session_id": session_id,
            "research_notes": {},
            "report_content": "Not written yet.",
            "review": "Review required.",
        }
    )
    
    return workflow

# Streaming endpoint
@app.post("/api/chat/stream")
async def chat_stream_endpoint(message: ChatMessage):
    """Streaming endpoint với real-time updates"""
    session_id = str(uuid.uuid4())
    
    async def generate_stream():
        try:
            # Create workflow
            workflow = create_multi_agent_workflow(session_id)
            
            # Initialize session storage
            workflow_steps[session_id] = []
            
            # Start workflow
            handler = workflow.run(user_msg=message.message, max_iterations=30)
            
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
                    # Loại bỏ prefix "assistant:" từ delta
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
                    # Loại bỏ prefix "assistant:" từ response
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
            
            # Send final result
            # Loại bỏ prefix "assistant:" từ final result
            final_response = str(result)
            if final_response.startswith("assistant:"):
                final_response = final_response.replace("assistant:", "").strip()
            
            final_data = {
                "type": "final_result",
                "data": {
                    "session_id": session_id,
                    "response": final_response,
                    "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
                    "report_content": final_state.get("report_content", ""),
                    "research_notes": final_state.get("research_notes", {}),
                    "review": final_state.get("review", "")
                }
            }
            
            yield f"data: {json.dumps(final_data)}\n\n"
            
            # Store session
            chat_sessions[session_id] = {
                "messages": [message.message, final_response],
                "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
                "report_content": final_state.get("report_content", ""),
                "research_notes": final_state.get("research_notes", {}),
                "review": final_state.get("review", ""),
                "created_at": datetime.now().isoformat()
            }
            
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

# Regular chat endpoint
@app.post("/api/chat")
async def chat_endpoint(message: ChatMessage):
    """Endpoint chat thông thường không có streaming"""
    session_id = str(uuid.uuid4())
    
    try:
        # Create workflow
        workflow = create_multi_agent_workflow(session_id)
        
        # Initialize session storage
        workflow_steps[session_id] = []
        
        # Log start
        log_workflow_step(session_id, 1, "System", "Start", f"User message: {message.message}")
        
        # Run workflow
        print(f"🚀 Starting workflow for: {message.message}")
        result = await workflow.run(user_msg=message.message, max_iterations=50)
        result_text = str(result) if result else "Không có phản hồi được tạo"
        
        # Get final state
        final_state = await workflow._ctx.store.get("state", {})
        
        # Log completion
        log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "System", "Complete", result_text[:200])
        
        # Store session
        chat_sessions[session_id] = {
            "messages": [message.message, result_text],
            "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
            "report_content": final_state.get("report_content", ""),
            "research_notes": final_state.get("research_notes", {}),
            "review": final_state.get("review", ""),
            "created_at": datetime.now().isoformat()
        }
        
        return {
            "session_id": session_id,
            "response": result_text,
            "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
            "report_content": final_state.get("report_content", ""),
            "research_notes": final_state.get("research_notes", {}),
            "review": final_state.get("review", "")
        }
        
    except Exception as e:
        log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "System", "Error", str(e))
        raise HTTPException(status_code=500, detail=str(e))

# Session management endpoints
@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Lấy thông tin phiên"""
    if session_id not in chat_sessions:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên")
    
    return {
        "session_id": session_id,
        "session_info": chat_sessions[session_id],
        "workflow_steps": workflow_steps.get(session_id, [])
    }

@app.get("/api/sessions")
async def list_sessions():
    """Liệt kê tất cả các phiên"""
    return list(chat_sessions.keys())

# Main page
@app.get("/")
async def get_index():
    """Phục vụ trang HTML"""
    return FileResponse("new_multi_agent.html")

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Multi-Agent Research System...")
    print("📖 Based on Google AI documentation: https://ai.google.dev/gemini-api/docs/llama-index")
    uvicorn.run(app, host="0.0.0.0", port=8002)