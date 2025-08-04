# -*- coding: utf-8 -*-
"""
FastAPI Chat App với Multi-agent Workflow - LlamaIndex AgentWorkflow 2025
Luồng: ResearchAgent → WriteAgent → ReviewAgent với Streaming Support
"""

import asyncio
import uuid
import json
from typing import Dict, List, Any, AsyncGenerator
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google.genai import types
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
from llama_index.core.memory import Memory
from llama_index.core.tools import FunctionTool

load_dotenv()

# FastAPI app setup
app = FastAPI(title="Multi-Agent Chat App with Streaming")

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
session_memories: Dict[str, Memory] = {}

# Initialize LLM và tools
llm = GoogleGenAI(
    model="gemini-2.0-flash",
    temperature=0.1,
    max_tokens=4000
)

# Initialize Google Search tool (built-in với google-genai)
google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

# LLM với Google Search
llm_with_search = GoogleGenAI(
    model="gemini-2.0-flash",
    generation_config=types.GenerateContentConfig(tools=[google_search_tool])
)

# Helper function để log workflow steps
def log_workflow_step(session_id: str, step: int, agent: str, action: str, content: str):
    if session_id not in workflow_steps:
        workflow_steps[session_id] = []
    
    # Emoji mapping cho agents
    emoji_map = {
        "ResearchAgent": "🔍",
        "WriteAgent": "✍️", 
        "ReviewAgent": "📝",
        "System": "⚙️"
    }
    
    step_data = WorkflowStep(
        step=step,
        agent=f"{emoji_map.get(agent, '🤖')} {agent}",
        action=action,
        content=content[:200] + "..." if len(content) > 200 else content,
        timestamp=datetime.now().isoformat()
    )
    
    workflow_steps[session_id].append(step_data)
    print(f"📝 Step {step}: {agent} - {action}: {content[:100]}...")

# 1. Định nghĩa async tools với Context support
async def search_web(ctx: Context, query: str) -> str:
    """Useful for searching the web about a specific query or topic"""
    try:
        print(f"🔍 Searching for: {query}")
        # Use Gemini với Google Search built-in
        response = await llm_with_search.acomplete(
            f"""Please research given this query or topic, and return the result
            <query_or_topic>{query}</query_or_topic>"""
        )
        result = str(response)
        
        # Log to workflow steps
        session_id = await ctx.store.get("session_id", "default")
        log_workflow_step(session_id, 1, "ResearchAgent", "Web Search", f"Searched: {query}")
        
        return result
    except Exception as e:
        return f"Error searching: {str(e)}"

async def record_notes(ctx: Context, notes: str) -> str:
    """Tool ghi chú research findings"""
    print(f"📝 Recording notes: {notes[:100]}...")
    
    # Get current state
    state = await ctx.store.get("state", {})
    if "research_notes" not in state:
        state["research_notes"] = {}
    
    # Add notes with timestamp
    timestamp = datetime.now().strftime("%H:%M:%S")
    state["research_notes"][f"Note_{timestamp}"] = notes
    await ctx.store.set("state", state)
    
    # Log to workflow steps
    session_id = await ctx.store.get("session_id", "unknown")
    log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "ResearchAgent", "Record Notes", notes)
    
    return "Notes recorded successfully."

async def write_report(ctx: Context, report: str) -> str:
    """Tool viết báo cáo từ research notes"""
    print(f"✍️ Writing report ({len(report)} characters)")
    
    # Get current state
    state = await ctx.store.get("state", {})
    state["report_content"] = report
    await ctx.store.set("state", state)
    
    # Log to workflow steps
    session_id = await ctx.store.get("session_id", "unknown")
    log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "WriteAgent", "Write Report", f"Report completed ({len(report)} chars)")
    
    return "Report written and saved successfully."

async def review_report(ctx: Context, feedback: str) -> str:
    """Tool đánh giá báo cáo"""
    print(f"📋 Reviewing report")
    
    # Get current state
    state = await ctx.store.get("state", {})
    state["review_content"] = feedback
    await ctx.store.set("state", state)
    
    # Log to workflow steps
    session_id = await ctx.store.get("session_id", "unknown")
    log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "ReviewAgent", "Review Report", feedback)
    
    return f"Review completed: {feedback}"

# 2. Tạo AgentWorkflow với LlamaIndex 2025 best practices
def create_multi_agent_workflow(session_id: str) -> AgentWorkflow:
    """Tạo AgentWorkflow với 3 agents theo LlamaIndex 2025 patterns"""
    
    # Lấy hoặc tạo memory buffer cho session
    if session_id not in session_memories:
        session_memories[session_id] = Memory.from_defaults(session_id=session_id, token_limit=3000)
    memory = session_memories[session_id]
    
    # Research Agent
    research_agent = FunctionAgent(
        name="ResearchAgent",
        description="Chuyên gia nghiên cứu - Tìm kiếm thông tin trên web và ghi chú chi tiết",
        system_prompt=(
            "🔍 Bạn là ResearchAgent - Chuyên gia nghiên cứu:\n"
            "- NHIỆM VỤ: Tìm kiếm thông tin chi tiết trên web về chủ đề được yêu cầu\n"
            "- CÔNG CỤ: search_web (tìm kiếm), record_notes (ghi chú)\n"
            "- QUY TRÌNH: \n"
            "  1. Sử dụng search_web để tìm kiếm thông tin\n"
            "  2. Phân tích và tổng hợp thông tin\n"
            "  3. Sử dụng record_notes để lưu trữ kết quả nghiên cứu\n"
            "  4. Khi đã thu thập đủ thông tin, chuyển giao cho WriteAgent\n"
            "- LƯU Ý: Luôn ghi rõ nguồn và thông tin chi tiết. Chuyển giao bằng cách nói 'Tôi đã hoàn thành nghiên cứu, chuyển cho WriteAgent để viết báo cáo.'"
        ),
        llm=llm,
        tools=[search_web, record_notes],
        can_handoff_to=["WriteAgent"]
    )
    
    # Write Agent
    write_agent = FunctionAgent(
        name="WriteAgent",
        description="Chuyên gia viết lách - Tạo báo cáo Markdown từ dữ liệu nghiên cứu",
        system_prompt=(
            "✍️ Bạn là WriteAgent - Chuyên gia viết lách:\n"
            "- NHIỆM VỤ: Viết báo cáo chuyên nghiệp dựa trên research_notes\n"
            "- CÔNG CỤ: write_report (tạo báo cáo)\n"
            "- QUY TRÌNH:\n"
            "  1. Đọc và phân tích research_notes từ ResearchAgent\n"
            "  2. Tổ chức thông tin theo cấu trúc logic\n"
            "  3. Viết báo cáo định dạng Markdown với tiêu đề, nội dung chi tiết\n"
           
            "4. Once the report is written, you should get feedback at least once from the ReviewAgent."
            "- ĐỊNH DẠNG: Sử dụng Markdown với ## Tiêu đề, **in đậm**, *in nghiêng*\n"
            "- QUAN TRỌNG: Sau khi gọi write_report, BẮT BUỘC phải nói: 'Handoff to ReviewAgent' để chuyển giao"
        ),
        llm=llm,
        tools=[write_report],
        can_handoff_to=["ReviewAgent", "ResearchAgent"]
    )
    
    # Review Agent
    review_agent = FunctionAgent(
        name="ReviewAgent",
        description="Chuyên gia đánh giá - Kiểm tra chất lượng và đưa ra phản hồi",
        system_prompt=(
            "📝 Bạn là ReviewAgent - Chuyên gia đánh giá chất lượng:\n"
            "- NHIỆM VỤ: Đánh giá báo cáo từ WriteAgent và đưa ra phản hồi\n"
            "- CÔNG CỤ: review_report (ghi nhận đánh giá)\n"
            "- TIÊU CHÍ ĐÁNH GIÁ:\n"
            "  1. Tính chính xác của thông tin\n"
            "  2. Cấu trúc và tổ chức nội dung\n"
            "  3. Độ đầy đủ và chi tiết\n"
            "  4. Định dạng Markdown\n"
            "- QUY TRÌNH:\n"
            "  1. Đọc và phân tích báo cáo\n"
            "  2. Đánh giá theo tiêu chí\n"
            "  3. Sử dụng review_report để ghi nhận kết quả\n"
            "  4. Nếu cần sửa: chuyển về WriteAgent với gợi ý cụ thể\n"
            "  5. Nếu đạt yêu cầu: chấp thuận và kết thúc\n"
            "- LƯU Ý: Đưa ra phản hồi cụ thể và xây dựng"
        ),
        llm=llm,
        tools=[review_report],
        can_handoff_to=["WriteAgent"]
    )
    
    # Tạo AgentWorkflow với initial state
    workflow = AgentWorkflow(
        agents=[research_agent, write_agent, review_agent],
        root_agent="ResearchAgent",
        initial_state={
            "session_id": session_id,
            "research_notes": {},
            "report_content": "",
            "review_content": "",
        }
    )
    
    return workflow

# 3. Streaming endpoint với AgentWorkflow events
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
            
            # Get memory for this session
            memory = session_memories.get(session_id)
            
            # Start workflow with memory
            handler = workflow.run(user_msg=message.message, memory=memory)
            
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
                    event_data = {
                        "type": "agent_output",
                        "data": {
                            "agent": event.current_agent_name,
                            "response": str(event.response)
                        }
                    }
                
                # Send event as SSE
                yield f"data: {json.dumps(event_data)}\n\n"
            
            # Get final result
            result = await handler
            
            # Get final state
            final_state = await handler.ctx.store.get("state", {})
            
            # Send final result
            final_data = {
                "type": "final_result",
                "data": {
                    "session_id": session_id,
                    "response": str(result),
                    "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
                    "report_content": final_state.get("report_content", ""),
                    "research_notes": final_state.get("research_notes", {}),
                    "review_content": final_state.get("review_content", "")
                }
            }
            
            yield f"data: {json.dumps(final_data)}\n\n"
            
            # Store session
            chat_sessions[session_id] = {
                "messages": [message.message, str(result)],
                "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
                "report_content": final_state.get("report_content", ""),
                "research_notes": final_state.get("research_notes", {}),
                "review_content": final_state.get("review_content", ""),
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

# 4. Regular chat endpoint (non-streaming)
@app.post("/api/chat")
async def chat_endpoint(message: ChatMessage):
    """Regular chat endpoint without streaming"""
    session_id = str(uuid.uuid4())
    
    try:
        # Create workflow
        workflow = create_multi_agent_workflow(session_id)
        
        # Initialize session storage
        workflow_steps[session_id] = []
        
        # Log start
        log_workflow_step(session_id, 1, "System", "Start", f"User message: {message.message}")
        
        # Get memory for this session
        memory = session_memories.get(session_id)
        
        # Run workflow with memory
        print(f"🚀 Starting workflow for: {message.message}")
        result = await workflow.run(user_msg=message.message, memory=memory)
        result_text = str(result) if result else "No response generated"
        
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
            "review_content": final_state.get("review_content", ""),
            "created_at": datetime.now().isoformat()
        }
        
        return {
            "session_id": session_id,
            "response": result_text,
            "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
            "report_content": final_state.get("report_content", ""),
            "research_notes": final_state.get("research_notes", {}),
            "review_content": final_state.get("review_content", "")
        }
        
    except Exception as e:
        log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "System", "Error", str(e))
        raise HTTPException(status_code=500, detail=str(e))

# 5. Session continuation endpoint
@app.post("/api/chat/{session_id}")
async def continue_chat(session_id: str, message: ChatMessage):
    """Continue existing chat session với memory được duy trì"""
    if session_id not in chat_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    try:
        # Sử dụng lại workflow với memory đã có
        workflow = create_multi_agent_workflow(session_id)
        
        # Log continuation
        log_workflow_step(session_id, len(workflow_steps.get(session_id, [])) + 1, "System", "Continue", f"User message: {message.message}")
        
        # Get memory for this session
        memory = session_memories.get(session_id)
        
        # Run workflow with memory
        result = await workflow.run(user_msg=message.message, memory=memory)
        result_text = str(result) if result else "No response generated"
        
        # Get final state
        final_state = await workflow._ctx.get("state", {})
        
        # Update session
        chat_sessions[session_id]["messages"].extend([message.message, result_text])
        chat_sessions[session_id]["workflow_steps"] = [step.dict() for step in workflow_steps.get(session_id, [])]
        chat_sessions[session_id]["report_content"] = final_state.get("report_content", "")
        chat_sessions[session_id]["research_notes"] = final_state.get("research_notes", {})
        chat_sessions[session_id]["review_content"] = final_state.get("review_content", "")
        chat_sessions[session_id]["updated_at"] = datetime.now().isoformat()
        
        return {
            "session_id": session_id,
            "response": result_text,
            "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])],
            "chat_history": chat_sessions[session_id]["messages"],
            "report_content": final_state.get("report_content", ""),
            "research_notes": final_state.get("research_notes", {}),
            "review_content": final_state.get("review_content", ""),
            "memory_messages": len(session_memories[session_id].get_all()) if session_id in session_memories else 0
        }
        
    except Exception as e:
        print(f"❌ Error in workflow continuation: {e}")
        return {
            "session_id": session_id,
            "error": str(e),
            "workflow_steps": [step.dict() for step in workflow_steps.get(session_id, [])]
        }

# 6. Session management endpoints
@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session information với memory status"""
    if session_id not in chat_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_id,
        "session_info": chat_sessions[session_id],
        "workflow_steps": workflow_steps.get(session_id, []),
        "memory_messages": len(session_memories[session_id].get_all()) if session_id in session_memories else 0,
        "has_memory": session_id in session_memories
    }

@app.get("/api/sessions")
async def list_sessions():
    """List all sessions"""
    return list(chat_sessions.keys())

# 7. Static files and main page
@app.get("/")
async def read_root():
    """Serve main HTML page"""
    import os
    try:
        # Get absolute path to HTML file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        html_path = os.path.join(current_dir, "test_multi_agent.html")
        
        with open(html_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>HTML file not found. Please create test_multi_agent_v4.html</h1>")

# 8. Main function for testing
async def main():
    """Test function để chạy workflow trực tiếp"""
    print("🚀 Testing Multi-Agent Workflow with LlamaIndex AgentWorkflow 2025")
    
    # Create test workflow
    session_id = "test_session"
    workflow = create_multi_agent_workflow(session_id)
    workflow_steps[session_id] = []
    
    # Test message
    test_message = "Viết báo cáo về xu hướng AI 2024"
    print(f"\n📝 Test message: {test_message}")
    
    try:
        # Get memory for test session
        memory = session_memories.get(session_id)
        
        # Run with streaming
        handler = workflow.run(user_msg=test_message, memory=memory)
        
        print("\n🔄 Streaming events:")
        async for event in handler.stream_events():
            if isinstance(event, AgentStream):
                print(f"📡 Stream: {event.delta}", end="", flush=True)
            elif isinstance(event, ToolCall):
                print(f"\n🔧 Tool Call: {event.tool_name}")
            elif isinstance(event, ToolCallResult):
                print(f"✅ Tool Result: {str(event.tool_output)[:100]}...")
        
        # Get final result
        result = await handler
        print(f"\n\n🎯 Final Result: {result}")
        
        # Get final state
        final_state = await handler.ctx.store.get("state", {})
        print(f"\n📊 Final State:")
        print(f"- Research Notes: {len(final_state.get('research_notes', {}))} items")
        print(f"- Report Content: {len(final_state.get('report_content', ''))} chars")
        print(f"- Review Content: {len(final_state.get('review_content', ''))} chars")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    # Run FastAPI server
    import uvicorn
    print("🚀 Starting FastAPI server at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
    
    # Or run test workflow
    # asyncio.run(main())
