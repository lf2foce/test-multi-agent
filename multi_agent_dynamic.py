import os
import asyncio
import json
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Request, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Text, Boolean, Integer, JSON
from sqlalchemy.orm import sessionmaker, Session, DeclarativeBase
from sqlalchemy.orm import Mapped, mapped_column
from google import genai
from google.genai import types
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core import Settings, VectorStoreIndex, Document
from google.genai.types import EmbedContentConfig
from sqlalchemy import make_url
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow
from llama_index.core.memory import Memory
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="Dynamic Multi-Agent RAG Application")

# Global memory storage for sessions
session_memories: Dict[str, Memory] = {}

# SQLAlchemy setup
class Base(DeclarativeBase):
    pass

engine = create_engine(os.getenv("DATABASE_URL", ""))
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Database Models
class DocSpace(Base):
    __tablename__ = "doc_spaces"
    
    doc_space_id: Mapped[str] = mapped_column(String, primary_key=True)
    user_id: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=True)
    agent_config: Mapped[dict] = mapped_column(JSON, nullable=True)  # JSONB column for agent configuration

# Request models
class ChatRequest(BaseModel):
    message: str
    doc_space_id: str
    session_id: Optional[str] = "default_session"

# Dependency to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Configure embedding model
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    embed_batch_size=10,
    embedding_config=EmbedContentConfig(output_dimensionality=1536),
)

# Configure LLM
llm_gemini = GoogleGenAI(model="gemini-2.0-flash", temperature=0.3)
Settings.llm = llm_gemini

# Setup database connection for vector store
db_url = make_url(os.getenv("DATABASE_URL", ""))

# Initialize PGVectorStore
vector_store = PGVectorStore.from_params(
    database=db_url.database,
    host=db_url.host,
    port=db_url.port or 5432,
    user=db_url.username,
    password=db_url.password,
    table_name="llamaindex_standard",
    embed_dim=1536,
    hnsw_kwargs={
        "hnsw_m": 16,
        "hnsw_ef_construction": 64,
        "hnsw_ef_search": 40,
        "hnsw_dist_method": "vector_cosine_ops",
    },
    perform_setup=True,
)

# Create index
index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

# Agent factory functions
def create_knowledge_agent(doc_space_id: str, config: Dict[str, Any], agent_config: Dict[str, Any]) -> FunctionAgent:
    """Create knowledge agent with can_handoff_to capabilities"""
    
    def query_knowledge(q: str) -> str:
        """Query knowledge base for specific doc space"""
        query_engine = index.as_query_engine(
            similarity_top_k=3,
            filters=MetadataFilters(
                filters=[
                    MetadataFilter(
                        key="doc_space_id",
                        value=doc_space_id,
                        operator=FilterOperator.EQ
                    )
                ]
            ),
        )
        response = query_engine.query(q)
        return str(response)
    
    # Create tools
    qa_tool = FunctionTool.from_defaults(
        fn=query_knowledge, 
        name="query_knowledge", 
        description="Truy vấn cơ sở kiến thức về sản phẩm và thông tin"
    )
    tools = [qa_tool]
    
    # Build can_handoff_to list and enabled agents description based on what's actually enabled
    can_handoff_to = []
    enabled_agents_desc = []
    handoff_instructions = []
    
    # Check each agent type and add to handoff list if enabled
    if agent_config.get("order_agent", {}).get("enabled", False):
        can_handoff_to.append("OrderAgent")
        enabled_agents_desc.append("OrderAgent (xử lý đơn hàng)")
        handoff_instructions.append("- Đơn hàng, mua bán, thanh toán → chuyển đến OrderAgent")
    
    if agent_config.get("support_agent", {}).get("enabled", False):
        can_handoff_to.append("SupportAgent")
        enabled_agents_desc.append("SupportAgent (hỗ trợ khách hàng)")
        handoff_instructions.append("- Khiếu nại, hỗ trợ, vấn đề → chuyển đến SupportAgent")
    
    # Create flexible system prompt based on enabled agents
    base_prompt = "Bạn là KnowledgeAgent - trợ lý AI thông minh chuyên về truy vấn kiến thức và điều phối."
    
    if enabled_agents_desc:
        base_prompt += f" Bạn có thể chuyển hướng đến: {', '.join(enabled_agents_desc)}."
        base_prompt += "\n\nKhi nào nên chuyển hướng:"
        base_prompt += "\n" + "\n".join(handoff_instructions)
        base_prompt += "\n- Các câu hỏi khác → sử dụng query_knowledge"
    else:
        base_prompt += " Sử dụng query_knowledge để trả lời các câu hỏi."
    
    # Always use the dynamic base prompt to ensure it reflects current agent status
    # Ignore any hard-coded system_prompt from config to maintain flexibility
    final_system_prompt = base_prompt
    
    return FunctionAgent(
        name="KnowledgeAgent",
        description=config.get("description", "Trợ lý thông minh cho việc truy vấn kiến thức và điều phối"),
        tools=tools,
        can_handoff_to=can_handoff_to,
        verbose=True,
        system_prompt=final_system_prompt
    )

def create_order_agent(doc_space_id: str, agent_config: Dict[str, Any]) -> FunctionAgent:
    """Create order processing agent"""
    
    def process_order(order_details: str) -> str:
        """Process order information"""
        return f"Đã xử lý đơn hàng: {order_details}. Đơn hàng sẽ được xử lý trong 24h."
    
    def check_order_status(order_id: str) -> str:
        """Check order status"""
        return f"Trạng thái đơn hàng {order_id}: Đang xử lý"
    
    def collect_order_info(customer_info: str) -> str:
        """Collect additional order information from customer"""
        return f"Đã ghi nhận thông tin: {customer_info}. Bạn có thể cung cấp thêm thông tin khác không?"
    
    order_tool = FunctionTool.from_defaults(fn=process_order)
    status_tool = FunctionTool.from_defaults(fn=check_order_status)
    collect_tool = FunctionTool.from_defaults(fn=collect_order_info)
    
    # Use configuration from agent_config
    order_config = agent_config.get("order_agent", {})
    
    # Enhanced system prompt for better interaction
    default_prompt = """Bạn là OrderAgent - chuyên viên xử lý đơn hàng chuyên nghiệp. 
    Khi nhận được yêu cầu đặt hàng, hãy:
    1. Hỏi thông tin cần thiết như: tên sản phẩm, số lượng, địa chỉ giao hàng, số điện thoại
    2. Xác nhận lại thông tin với khách hàng
    3. Chỉ xử lý đơn hàng khi đã có đủ thông tin
    4. Luôn thân thiện và hỗ trợ khách hàng tốt nhất
    
    Bạn có thể chuyển hướng về KnowledgeAgent nếu cần thông tin sản phẩm."""
    
    return FunctionAgent(
        name="OrderAgent",
        description=order_config.get("description", "Chuyên gia xử lý đơn hàng và giao dịch"),
        tools=[order_tool, status_tool, collect_tool],
        can_handoff_to=["KnowledgeAgent"],
        verbose=True,
        system_prompt=order_config.get("system_prompt", default_prompt)
    )

def create_support_agent(doc_space_id: str, agent_config: Dict[str, Any]) -> FunctionAgent:
    """Create customer support agent"""
    
    def handle_complaint(complaint: str) -> str:
        """Handle customer complaint"""
        return f"Đã ghi nhận khiếu nại: {complaint}. Chúng tôi sẽ xử lý trong 2-3 ngày làm việc."
    
    def provide_support(issue: str) -> str:
        """Provide customer support"""
        return f"Hỗ trợ cho vấn đề: {issue}. Vui lòng liên hệ hotline 1900-xxxx để được hỗ trợ trực tiếp."
    
    def gather_issue_details(issue_info: str) -> str:
        """Gather more details about the customer issue"""
        return f"Đã ghi nhận: {issue_info}. Bạn có thể mô tả thêm chi tiết về vấn đề để tôi hỗ trợ tốt hơn không?"
    
    def escalate_to_human(issue_description: str) -> str:
        """Escalate complex issues to human support"""
        return f"Đã chuyển vấn đề '{issue_description}' lên bộ phận hỗ trợ cấp cao. Chúng tôi sẽ liên hệ với bạn trong 2-4 giờ."
    
    def log_support_ticket(ticket_info: str) -> str:
        """Log support ticket for tracking"""
        import uuid
        ticket_id = str(uuid.uuid4())[:8]
        return f"Đã tạo ticket hỗ trợ #{ticket_id} cho: {ticket_info}"
    
    complaint_tool = FunctionTool.from_defaults(fn=handle_complaint)
    support_tool = FunctionTool.from_defaults(fn=provide_support)
    gather_tool = FunctionTool.from_defaults(fn=gather_issue_details)
    escalate_tool = FunctionTool.from_defaults(fn=escalate_to_human)
    ticket_tool = FunctionTool.from_defaults(fn=log_support_ticket)
    
    # Use configuration from agent_config
    support_config = agent_config.get("support_agent", {})
    
    # Enhanced system prompt for better customer support
    default_prompt = """Bạn là SupportAgent - chuyên viên hỗ trợ khách hàng chuyên nghiệp và thân thiện.
    Khi nhận được vấn đề từ khách hàng, hãy:
    1. Lắng nghe và thấu hiểu vấn đề của khách hàng
    2. Hỏi thêm chi tiết nếu cần để hiểu rõ vấn đề
    3. Đưa ra giải pháp cụ thể và hữu ích
    4. Nếu không thể giải quyết, hãy chuyển lên cấp cao
    5. Luôn giữ thái độ tích cực và hỗ trợ tận tình
    
    Bạn có thể chuyển hướng về KnowledgeAgent nếu cần thông tin sản phẩm."""
    
    return FunctionAgent(
        name="SupportAgent",
        description=support_config.get("description", "Chuyên viên hỗ trợ khách hàng"),
        tools=[complaint_tool, support_tool, gather_tool, escalate_tool, ticket_tool],
        can_handoff_to=["KnowledgeAgent"],
        verbose=True,
        system_prompt=support_config.get("system_prompt", default_prompt)
    )

# Agent factory registry
AGENT_FACTORIES = {
    "knowledge_agent": lambda doc_space_id, config, agent_config: create_knowledge_agent(doc_space_id, config, agent_config),
    "order_agent": lambda doc_space_id, agent_config: create_order_agent(doc_space_id, agent_config),
    "support_agent": lambda doc_space_id, agent_config: create_support_agent(doc_space_id, agent_config),
}

def load_agents_from_config(doc_space_id: str, agent_config: Dict[str, Any]) -> List[FunctionAgent]:
    """Load and create agents based on configuration"""
    agents = []
    
    # Always create knowledge_agent first if enabled (it should be the root agent)
    if agent_config.get("knowledge_agent", {}).get("enabled", False):
        knowledge_config = agent_config.get("knowledge_agent", {})
        knowledge_agent = create_knowledge_agent(doc_space_id, knowledge_config, agent_config)
        agents.append(knowledge_agent)
    
    # Then create other agents
    for agent_type, config in agent_config.items():
        if config.get("enabled", False) and agent_type != "knowledge_agent":
            if agent_type in AGENT_FACTORIES:
                agent = AGENT_FACTORIES[agent_type](doc_space_id, agent_config)
                agents.append(agent)
    
    return agents

# Remove the create_handoff_tools function as it's no longer needed with can_handoff_to



# Cache for agent workflows
workflow_cache = {}

def get_agent_workflow(doc_space_id: str, db: Session) -> AgentWorkflow:
    """Get or create agent workflow for doc space"""
    cache_key = doc_space_id
    
    if cache_key in workflow_cache:
        return workflow_cache[cache_key]
    
    # Load doc space configuration
    doc_space = db.query(DocSpace).filter(DocSpace.doc_space_id == doc_space_id).first()
    if not doc_space or not doc_space.agent_config:
        raise ValueError(f"Doc space {doc_space_id} not found or no agent config")
    
    # Load agents from configuration
    agents = load_agents_from_config(doc_space_id, doc_space.agent_config)
    
    if not agents:
        raise ValueError(f"No enabled agents found for doc space {doc_space_id}")
    
    # Create agent workflow with swarm pattern
    workflow = AgentWorkflow(
        agents=agents,
        root_agent=agents[0].name,  # Use first agent name as root
        verbose=True
    )
    
    # Cache the workflow
    workflow_cache[cache_key] = workflow
    
    return workflow

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the chat interface"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dynamic Multi-Agent RAG Chat</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }
            .main-container { display: flex; gap: 20px; }
            .chat-section { flex: 2; }
            .agent-section { flex: 1; border: 1px solid #ddd; padding: 15px; border-radius: 8px; }
            .chat-container { border: 1px solid #ddd; height: 400px; overflow-y: scroll; padding: 10px; margin-bottom: 10px; border-radius: 8px; }
            .input-container { display: flex; gap: 10px; margin-bottom: 10px; }
            input[type="text"] { flex: 1; padding: 10px; border: 1px solid #ddd; border-radius: 4px; }
            button { padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
            .send-btn { background-color: #007bff; color: white; }
            .send-btn:hover { background-color: #0056b3; }
            .message { margin-bottom: 10px; padding: 8px; border-radius: 4px; }
            .user { background-color: #e3f2fd; }
            .assistant { background-color: #f3e5f5; }
            .agent-item { margin-bottom: 15px; padding: 10px; border: 1px solid #eee; border-radius: 6px; }
            .agent-header { display: flex; justify-content: between; align-items: center; margin-bottom: 8px; }
            .agent-name { font-weight: bold; color: #333; }
            .agent-status { font-size: 12px; padding: 2px 6px; border-radius: 3px; }
            .status-enabled { background-color: #d4edda; color: #155724; }
            .status-disabled { background-color: #f8d7da; color: #721c24; }
            .status-locked { background-color: #fff3cd; color: #856404; }
            .toggle-switch { position: relative; display: inline-block; width: 50px; height: 24px; }
            .toggle-switch input { opacity: 0; width: 0; height: 0; }
            .slider { position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0; background-color: #ccc; transition: .4s; border-radius: 24px; }
            .slider:before { position: absolute; content: ""; height: 18px; width: 18px; left: 3px; bottom: 3px; background-color: white; transition: .4s; border-radius: 50%; }
            input:checked + .slider { background-color: #2196F3; }
            input:checked + .slider:before { transform: translateX(26px); }
            input:disabled + .slider { background-color: #999; cursor: not-allowed; }
            .agent-description { font-size: 12px; color: #666; margin-top: 5px; }
            .refresh-btn { background-color: #28a745; color: white; margin-bottom: 10px; }
            .refresh-btn:hover { background-color: #218838; }
            .system { background-color: #fff3cd; border-left: 4px solid #ffc107; }
        </style>
    </head>
    <body>
        <h1>Dynamic Multi-Agent RAG Chat</h1>
        <div class="input-container">
            <input type="text" id="docSpaceId" placeholder="Doc Space ID" value="docspace_4ad232fb0bb1">
            <input type="text" id="sessionId" placeholder="Session ID" value="default_session">
        </div>
        
        <div class="main-container">
            <div class="chat-section">
                <div class="chat-container" id="chatContainer"></div>
                <div class="input-container">
                    <input type="text" id="messageInput" placeholder="Nhập tin nhắn...">
                    <button class="send-btn" onclick="sendMessage()">Gửi</button>
                    <button onclick="viewMemory()" style="background-color: #17a2b8; color: white; margin-left: 5px;">Xem Lịch Sử</button>
                    <button onclick="clearMemory()" style="background-color: #dc3545; color: white; margin-left: 5px;">Xóa Lịch Sử</button>
                </div>
            </div>
            
            <div class="agent-section">
                <h3>Quản lý Agent</h3>
                <button class="refresh-btn" onclick="loadAgentConfig()">Tải lại cấu hình</button>
                <div id="agentList"></div>
            </div>
        </div>
        
        <script>
            let currentAgentConfig = {};
            
            async function loadAgentConfig() {
                const docSpaceId = document.getElementById('docSpaceId').value;
                if (!docSpaceId) return;
                
                try {
                    const response = await fetch(`/doc-spaces/${docSpaceId}/agents`);
                    const data = await response.json();
                    currentAgentConfig = data.agent_config || {};
                    renderAgentList();
                } catch (error) {
                    console.error('Lỗi khi tải cấu hình agent:', error);
                }
            }
            
            function renderAgentList() {
                const agentList = document.getElementById('agentList');
                const agents = {
                    'knowledge_agent': 'Knowledge Agent',
                    'order_agent': 'Order Agent', 
                    'support_agent': 'Support Agent'
                };
                
                let html = '';
                for (const [agentType, agentName] of Object.entries(agents)) {
                    const config = currentAgentConfig[agentType] || { enabled: false, locked: false, description: '' };
                    const isLocked = config.locked;
                    const isEnabled = config.enabled;
                    
                    let statusClass = 'status-disabled';
                    let statusText = 'Tắt';
                    if (isLocked) {
                        statusClass = 'status-locked';
                        statusText = 'Khóa';
                    } else if (isEnabled) {
                        statusClass = 'status-enabled';
                        statusText = 'Bật';
                    }
                    
                    html += `
                        <div class="agent-item">
                            <div class="agent-header">
                                <div>
                                    <div class="agent-name">${agentName}</div>
                                    <span class="agent-status ${statusClass}">${statusText}</span>
                                </div>
                                <label class="toggle-switch">
                                    <input type="checkbox" ${isEnabled ? 'checked' : ''} ${isLocked ? 'disabled' : ''} 
                                           onchange="toggleAgent('${agentType}', this.checked)">
                                    <span class="slider"></span>
                                </label>
                            </div>
                            <div class="agent-description">${config.description || 'Không có mô tả'}</div>
                        </div>
                    `;
                }
                agentList.innerHTML = html;
            }
            
            async function toggleAgent(agentType, enabled) {
                const docSpaceId = document.getElementById('docSpaceId').value;
                if (!docSpaceId) return;
                
                // Update local config
                if (!currentAgentConfig[agentType]) {
                    currentAgentConfig[agentType] = {};
                }
                currentAgentConfig[agentType].enabled = enabled;
                
                try {
                    const response = await fetch(`/doc-spaces/${docSpaceId}/agents`, {
                        method: 'PUT',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(currentAgentConfig)
                    });
                    
                    if (response.ok) {
                        renderAgentList();
                        console.log(`${agentType} đã được ${enabled ? 'bật' : 'tắt'}`);
                    } else {
                        console.error('Lỗi khi cập nhật agent config');
                        // Revert the change
                        currentAgentConfig[agentType].enabled = !enabled;
                        renderAgentList();
                    }
                } catch (error) {
                    console.error('Lỗi khi cập nhật agent:', error);
                    // Revert the change
                    currentAgentConfig[agentType].enabled = !enabled;
                    renderAgentList();
                }
            }
            
            async function sendMessage() {
                const messageInput = document.getElementById('messageInput');
                const docSpaceId = document.getElementById('docSpaceId').value;
                const sessionId = document.getElementById('sessionId').value;
                const chatContainer = document.getElementById('chatContainer');
                
                const message = messageInput.value.trim();
                if (!message) return;
                
                // Add user message to chat
                chatContainer.innerHTML += `<div class="message user"><strong>Bạn:</strong> ${message}</div>`;
                messageInput.value = '';
                
                try {
                    const response = await fetch('/chat', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ 
                            message: message, 
                            doc_space_id: docSpaceId,
                            session_id: sessionId 
                        })
                    });
                    
                    const data = await response.json();
                    
                    if (data.response) {
                        chatContainer.innerHTML += `<div class="message assistant"><strong>AI:</strong> ${data.response}</div>`;
                    } else {
                        chatContainer.innerHTML += `<div class="message assistant"><strong>Lỗi:</strong> ${data.error}</div>`;
                    }
                } catch (error) {
                    chatContainer.innerHTML += `<div class="message assistant"><strong>Lỗi:</strong> ${error.message}</div>`;
                }
                
                chatContainer.scrollTop = chatContainer.scrollHeight;
            }
            
            document.getElementById('messageInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    sendMessage();
                }
            });
            
            // View memory function
            async function viewMemory() {
                const docSpaceId = document.getElementById('docSpaceId').value;
                const sessionId = document.getElementById('sessionId').value;
                
                if (!docSpaceId || !sessionId) {
                    alert('Vui lòng nhập Doc Space ID và Session ID');
                    return;
                }
                
                try {
                    const response = await fetch(`/doc-spaces/${docSpaceId}/sessions/${sessionId}/memory`);
                    const data = await response.json();
                    
                    const chatContainer = document.getElementById('chatContainer');
                    chatContainer.innerHTML += `
                        <div class="message system">
                            <strong>📋 Lịch Sử Conversation:</strong><br>
                            Session: ${data.session_key}<br>
                            Số tin nhắn: ${data.message_count}<br>
                            ${data.messages.length > 0 ? 
                                '<details><summary>Chi tiết tin nhắn:</summary><pre>' + 
                                data.messages.join('\\n\\n---\\n\\n') + 
                                '</pre></details>' : 
                                'Chưa có tin nhắn nào.'
                            }
                        </div>
                    `;
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                } catch (error) {
                    console.error('Error viewing memory:', error);
                    alert('Lỗi khi xem lịch sử: ' + error.message);
                }
            }
            
            // Clear memory function
            async function clearMemory() {
                const docSpaceId = document.getElementById('docSpaceId').value;
                const sessionId = document.getElementById('sessionId').value;
                
                if (!docSpaceId || !sessionId) {
                    alert('Vui lòng nhập Doc Space ID và Session ID');
                    return;
                }
                
                if (!confirm('Bạn có chắc chắn muốn xóa lịch sử conversation này?')) {
                    return;
                }
                
                try {
                    const response = await fetch(`/doc-spaces/${docSpaceId}/sessions/${sessionId}/memory`, {
                        method: 'DELETE'
                    });
                    const data = await response.json();
                    
                    const chatContainer = document.getElementById('chatContainer');
                    chatContainer.innerHTML += `
                        <div class="message system">
                            <strong>🗑️ ${data.message}</strong>
                        </div>
                    `;
                    chatContainer.scrollTop = chatContainer.scrollHeight;
                } catch (error) {
                    console.error('Error clearing memory:', error);
                    alert('Lỗi khi xóa lịch sử: ' + error.message);
                }
            }
            
            // Load agent config on page load
            window.onload = function() {
                loadAgentConfig();
            };
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/chat")
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """Handle chat requests with dynamic agent configuration"""
    try:
        # Get or create memory for the session
        session_key = f"{request.doc_space_id}_{request.session_id}"
        if session_key not in session_memories:
            session_memories[session_key] = Memory.from_defaults(
                session_id=session_key, 
                token_limit=30000  # Increased token limit for better memory
            )
        memory = session_memories[session_key]
        
        # Get agent workflow for the doc space (without memory)
        workflow = get_agent_workflow(request.doc_space_id, db)
        
        # Use agent workflow to process the message
        response = await workflow.run(user_msg=request.message, memory=memory)
        
        return JSONResponse(content={"response": str(response)})
        
    except Exception as e:
        return JSONResponse(
            content={"error": f"Đã xảy ra lỗi: {str(e)}"},
            status_code=500
        )

@app.get("/doc-spaces/{doc_space_id}/agents")
async def get_agent_config(doc_space_id: str, db: Session = Depends(get_db)):
    """Get agent configuration for a doc space"""
    doc_space = db.query(DocSpace).filter(DocSpace.doc_space_id == doc_space_id).first()
    if not doc_space:
        return JSONResponse(content={"error": "Doc space not found"}, status_code=404)
    
    return JSONResponse(content={
        "doc_space_id": doc_space_id,
        "agent_config": doc_space.agent_config or {}
    })

@app.put("/doc-spaces/{doc_space_id}/agents")
async def update_agent_config(doc_space_id: str, agent_config: Dict[str, Any], db: Session = Depends(get_db)):
    """Update agent configuration for a doc space"""
    doc_space = db.query(DocSpace).filter(DocSpace.doc_space_id == doc_space_id).first()
    if not doc_space:
        return JSONResponse(content={"error": "Doc space not found"}, status_code=404)
    
    # Update agent configuration
    doc_space.agent_config = agent_config
    db.commit()
    
    # Clear workflow cache for this doc space
    if doc_space_id in workflow_cache:
        del workflow_cache[doc_space_id]
    
    return JSONResponse(content={
        "message": "Agent configuration updated successfully",
        "doc_space_id": doc_space_id,
        "agent_config": agent_config
    })

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.get("/doc-spaces/{doc_space_id}/sessions/{session_id}/memory")
async def get_session_memory(doc_space_id: str, session_id: str):
    """Get memory information for a session"""
    session_key = f"{doc_space_id}_{session_id}"
    if session_key in session_memories:
        memory = session_memories[session_key]
        messages = memory.get_all()
        return JSONResponse(content={
            "session_key": session_key,
            "message_count": len(messages),
            "messages": [str(msg) for msg in messages]
        })
    else:
        return JSONResponse(content={
            "session_key": session_key,
            "message_count": 0,
            "messages": []
        })

@app.delete("/doc-spaces/{doc_space_id}/sessions/{session_id}/memory")
async def clear_session_memory(doc_space_id: str, session_id: str):
    """Clear memory for a session"""
    session_key = f"{doc_space_id}_{session_id}"
    if session_key in session_memories:
        del session_memories[session_key]
        return JSONResponse(content={"message": f"Memory cleared for session {session_key}"})
    else:
        return JSONResponse(content={"message": f"No memory found for session {session_key}"})

@app.get("/sessions")
async def list_active_sessions():
    """List all active sessions with memory"""
    sessions = []
    for session_key, memory in session_memories.items():
        messages = memory.get_all()
        sessions.append({
            "session_key": session_key,
            "message_count": len(messages)
        })
    return JSONResponse(content={"active_sessions": sessions})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8006)