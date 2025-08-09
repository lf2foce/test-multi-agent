import os
import asyncio
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Request, Depends
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, String, Text, Boolean, Integer, JSON
from sqlalchemy.orm import sessionmaker, Session, DeclarativeBase
from sqlalchemy.orm import Mapped, mapped_column
from google import genai
from google.genai import types
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.core import Settings, VectorStoreIndex, Document, SummaryIndex
from google.genai.types import EmbedContentConfig
from sqlalchemy import make_url
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow
from llama_index.core.memory import Memory
from llama_index.core.agent.workflow import (
                AgentInput,
                AgentOutput, 
                ToolCall,
                ToolCallResult,
                AgentStream
            )
from llama_index.core.workflow import StopEvent, Context, JsonSerializer
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="Dynamic Multi-Agent RAG Application")

# Global memory storage for sessions
session_memories: Dict[str, Memory] = {}

# Global context storage for sessions (for state sharing between agents)
session_contexts: Dict[str, Context] = {}

# Helper function to convert DATABASE_URL for asyncpg
def convert_url_for_asyncpg(url: str) -> str:
    """Convert PostgreSQL URL for asyncpg compatibility"""
    if not url:
        return url
    
    # Apply all transformations in one chain
    return (url.replace("postgresql://", "postgresql+asyncpg://")
              .replace("&channel_binding=require", "")
              .replace("sslmode=require", "ssl=require")
              .replace("sslmode=prefer", "ssl=prefer")
              .replace("sslmode=disable", "ssl=disable"))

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
    """Create knowledge agent with enhanced handoff capabilities and context preservation"""
    
    def query_knowledge(q: str) -> str:
        """Original query knowledge function for backup"""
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
    
    async def query_knowledge_with_context(ctx: Context, q: str) -> str:
        """Query knowledge base for specific doc space with enhanced context management and duplicate prevention"""
        # Get current state from context
        current_state = await ctx.store.get("state", {})
        
        # Print conversation context for debugging
        print(f"\n📋 Current conversation context:")
        if "conversation_context" in current_state:
            print(f"   Last query: {current_state['conversation_context'].get('last_query', 'None')}")
            print(f"   From cache: {current_state['conversation_context'].get('from_cache', False)}")
            print(f"   Response summary: {current_state['conversation_context'].get('last_response_summary', 'None')[:100]}...")
        else:
            print("   No conversation context found")
        
        if "query_history" in current_state:
            print(f"   Query history count: {len(current_state['query_history'])}")
        else:
            print("   No query history found")
        print("")
        
        # Check if similar query exists in history to avoid duplicate queries
        if "query_history" in current_state:
            for past_query in current_state["query_history"][-5:]:  # Check last 5 queries
                # Simple similarity check - can be enhanced with semantic similarity
                if q.lower().strip() == past_query["query"].lower().strip():
                    print(f"🔄 Reusing cached response for query: {q}")
                    # Update conversation context with cached info
                    current_state["conversation_context"] = {
                        "last_query": q,
                        "last_response_summary": past_query["response"][:200] + "..." if len(past_query["response"]) > 200 else past_query["response"],
                        "from_cache": True
                    }
                    await ctx.store.set("state", current_state)
                    return past_query["response"]
        
        print(f"🔍 Querying knowledge base for: {q}")
        
        # Create query engine with enhanced context
        query_engine = index.as_query_engine(
            similarity_top_k=5,  # Increased for better context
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
        
        # Query with context-aware prompt
        context_info = ""
        if "conversation_context" in current_state and not current_state["conversation_context"].get("from_cache", False):
            context_info = f"\nContext từ cuộc hội thoại trước: {current_state['conversation_context']}"
        
        enhanced_query = f"Câu hỏi: {q}{context_info}"
        response = query_engine.query(enhanced_query)
        
        # Store query and response in context for future reference
        if "query_history" not in current_state:
            current_state["query_history"] = []
        
        current_state["query_history"].append({
            "query": q,
            "response": str(response),
            "timestamp": str(datetime.now())
        })
        
        # Keep only last 10 queries to prevent memory bloat
        if len(current_state["query_history"]) > 10:
            current_state["query_history"] = current_state["query_history"][-10:]
        
        # Update conversation context with key information
        current_state["conversation_context"] = {
            "last_query": q,
            "last_response_summary": str(response)[:200] + "..." if len(str(response)) > 200 else str(response),
            "from_cache": False
        }
        
        await ctx.store.set("state", current_state)
        return str(response)
    
    async def summarize_documents(ctx: Context, topic: str = "") -> str:
        """Summarize documents in the knowledge base for a specific topic or general summary"""
        print(f"📄 Summarizing documents for topic: {topic or 'general'}")
        
        try:
            # First, retrieve relevant documents using vector index
            retriever = index.as_retriever(
                similarity_top_k=10,  # Get more documents for comprehensive summary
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
            
            # Retrieve documents based on topic or get general documents
            if topic:
                nodes = retriever.retrieve(topic)
            else:
                # For general summary, use a broad query
                nodes = retriever.retrieve("tổng quan thông tin sản phẩm dịch vụ")
            
            if not nodes:
                return "Không tìm thấy tài liệu nào để tóm tắt."
            
            print(f"🔍 Retrieved {len(nodes)} documents for summarization")
            
            # Extract Node objects from NodeWithScore objects
            # retriever.retrieve() returns NodeWithScore objects, but SummaryIndex needs Node objects
            node_objects = [node_with_score.node for node_with_score in nodes]
            
            # Build summary index from extracted nodes - THIS IS THE BEST PRACTICE
            # SummaryIndex is specifically designed for summarization tasks
            # It stores nodes sequentially and processes them comprehensively
            summary_index = SummaryIndex(node_objects)
            
            # Create summary query engine with tree_summarize mode
            # tree_summarize works hierarchically: summarizes chunks, then combines summaries
            summary_query_engine = summary_index.as_query_engine(
                response_mode="tree_summarize",
                llm=llm_gemini,
                use_async=True  # Enable async for better performance
            )
            
            # Create query based on topic
            if topic:
                query = f"Hãy tóm tắt thông tin về chủ đề '{topic}'. Bao gồm các điểm chính, thông tin quan trọng và kết luận ngắn gọn. Trả lời bằng tiếng Việt."
            else:
                query = "Hãy tóm tắt tổng quan thông tin từ tài liệu. Bao gồm các chủ đề chính, thông tin quan trọng nhất và tổng quan về nội dung. Trả lời bằng tiếng Việt."
            
            print(f"🔍 Executing summary query with SummaryIndex + tree_summarize")
            
            # Execute query with tree_summarize on SummaryIndex
            summary_response = summary_query_engine.query(query)
            
            if not summary_response or not str(summary_response).strip():
                return "Không thể tạo tóm tắt từ tài liệu hiện có."
            
            # Store summary in context for future reference
            current_state = await ctx.store.get("state", {})
            if "summaries" not in current_state:
                current_state["summaries"] = []
            
            current_state["summaries"].append({
                "topic": topic or "general",
                "summary": str(summary_response),
                "timestamp": str(datetime.now())
            })
            
            # Keep only last 5 summaries
            if len(current_state["summaries"]) > 5:
                current_state["summaries"] = current_state["summaries"][-5:]
            
            await ctx.store.set("state", current_state)
            
            print(f"✅ Summary generated successfully for topic: {topic or 'general'}")
            return f"📄 Tóm tắt về '{topic or 'tổng quan'}':\n\n{str(summary_response)}"
            
        except Exception as e:
            print(f"❌ Error in summarize_documents: {str(e)}")
            return f"Lỗi khi tạo tóm tắt: {str(e)}. Vui lòng thử lại."
    
    # Create tools
    qa_tool = FunctionTool.from_defaults(
        fn=query_knowledge_with_context, 
        name="query_knowledge", 
        description="Truy vấn cơ sở kiến thức về sản phẩm và thông tin. Sử dụng khi cần thông tin chi tiết về sản phẩm, dịch vụ hoặc chính sách."
    )
    
    summary_tool = FunctionTool.from_defaults(
        fn=summarize_documents,
        name="summarize_documents",
        description="Tóm tắt tài liệu trong cơ sở kiến thức. Có thể tóm tắt theo chủ đề cụ thể hoặc tóm tắt tổng quan. Sử dụng khi khách hàng muốn có cái nhìn tổng quan về thông tin."
    )
    
    tools = [qa_tool, summary_tool]
    
    # Build can_handoff_to list and enabled agents description based on what's actually enabled
    can_handoff_to = []
    enabled_agents_desc = []
    handoff_instructions = []
    
    # Check each agent type and add to handoff list if enabled
    if agent_config.get("order_agent", {}).get("enabled", False):
        can_handoff_to.append("OrderAgent")
        enabled_agents_desc.append("OrderAgent (xử lý đơn hàng)")
        handoff_instructions.append("- Yêu cầu đặt hàng, mua sản phẩm, thanh toán, kiểm tra đơn hàng → chuyển đến OrderAgent")
    
    if agent_config.get("support_agent", {}).get("enabled", False):
        can_handoff_to.append("SupportAgent")
        enabled_agents_desc.append("SupportAgent (hỗ trợ khách hàng)")
        handoff_instructions.append("- Khiếu nại, báo lỗi, yêu cầu hỗ trợ kỹ thuật, vấn đề với sản phẩm → chuyển đến SupportAgent")
    
    # Enhanced system prompt with better handoff logic
    base_prompt = """Bạn là KnowledgeAgent - trợ lý AI thông minh chuyên về truy vấn kiến thức và điều phối.

Vai trò chính:
1. Trả lời câu hỏi về sản phẩm, dịch vụ, chính sách bằng query_knowledge
2. Tóm tắt thông tin tài liệu bằng summarize_documents khi khách hàng cần cái nhìn tổng quan
3. Phân tích ý định người dùng để quyết định có cần chuyển hướng không
4. Chỉ chuyển hướng khi thực sự cần thiết và phù hợp

Cách sử dụng tools:
- query_knowledge: Cho câu hỏi cụ thể về sản phẩm, dịch vụ, chính sách
- summarize_documents: Khi khách hàng muốn tóm tắt, tổng quan, hoặc hiểu chung về một chủ đề
You must ALWAYS use at least one of the tools provided when answering a question; do NOT rely on prior knowledge.\

Quy tắc chuyển hướng:"""
    
    if enabled_agents_desc:
        base_prompt += f"\n\nCác agent có sẵn: {', '.join(enabled_agents_desc)}"
        base_prompt += "\n\nKhi nào cần chuyển hướng:"
        base_prompt += "\n" + "\n".join(handoff_instructions)
        base_prompt += "\n\nLưu ý quan trọng:"
        base_prompt += "\n- CHỈ chuyển hướng khi người dùng có ý định rõ ràng thực hiện hành động cụ thể"
        base_prompt += "\n- KHÔNG chuyển hướng nếu chỉ hỏi thông tin chung"
        base_prompt += "\n- Khi chuyển hướng, hãy giải thích lý do và tóm tắt ngắn gọn yêu cầu của người dùng"
    else:
        base_prompt += "\n\nSử dụng query_knowledge để trả lời mọi câu hỏi."
    
    print(base_prompt)
    return FunctionAgent(
        name="KnowledgeAgent",
        description=config.get("description", "Trợ lý thông minh cho việc truy vấn kiến thức và điều phối"),
        tools=tools,
        can_handoff_to=can_handoff_to,
        verbose=True,
        system_prompt=base_prompt,
        llm=llm_gemini
    )

def create_order_agent(doc_space_id: str, agent_config: Dict[str, Any]) -> FunctionAgent:
    """Create order processing agent with enhanced context preservation and handoff logic"""
    
    def create_order(customer_name: str, phone: str, items: str, quantity: int = 1) -> str:
        """Create a new order with validation and detailed response"""
        import random
        from datetime import datetime
        
        print(f"🔥 CREATE_ORDER FUNCTION CALLED: customer={customer_name}, phone={phone}, items={items}, quantity={quantity}", flush=True)
       
        
        # Basic validation
        if not customer_name or not phone or not items:
            print("❌ CREATE_ORDER: Missing required information")
            return "Lỗi: Thiếu thông tin bắt buộc. Cần có tên khách hàng, số điện thoại và sản phẩm."
        
        if quantity <= 0:
            print("❌ CREATE_ORDER: Invalid quantity")
            return "Lỗi: Số lượng phải lớn hơn 0."
        
        order_id = f"ORD{random.randint(10000, 99999)}"
        print(f"✅ CREATE_ORDER: Successfully created order {order_id}")
        return f"✅ Đã tạo thành công đơn hàng {order_id}\n📋 Khách hàng: {customer_name} ({phone})\n🛍️ Sản phẩm: {items} x{quantity}\n📊 Trạng thái: Đang xử lý\n⏰ Thời gian: {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    
    def check_order_status(order_id: str) -> str:
        """Check order status with detailed information"""
        print(f"🔍 CHECK_ORDER_STATUS FUNCTION CALLED: order_id={order_id}")
        if not order_id:
            print("❌ CHECK_ORDER_STATUS: Missing order ID")
            return "Lỗi: Vui lòng cung cấp mã đơn hàng."
        print(f"✅ CHECK_ORDER_STATUS: Checking status for {order_id}")
        return f"📋 Đơn hàng {order_id}: Đang xử lý - Dự kiến giao hàng trong 2-3 ngày làm việc"
    
    def collect_order_info(customer_info: str) -> str:
        """Collect additional order information from customer"""
        print(f"📝 COLLECT_ORDER_INFO FUNCTION CALLED: customer_info={customer_info}")
        return f"Đã ghi nhận thông tin: {customer_info}. Bạn có thể cung cấp thêm thông tin khác không?"
    
    # Create tools with enhanced descriptions
    create_order_tool = FunctionTool.from_defaults(
        fn=create_order,
        name="create_order",
        description="Tạo đơn hàng mới. Cần thông tin: tên khách hàng, số điện thoại, sản phẩm và số lượng. Sử dụng khi khách hàng muốn đặt mua sản phẩm."
    )
    
    status_tool = FunctionTool.from_defaults(
        fn=check_order_status,
        name="check_order_status",
        description="Kiểm tra trạng thái và thông tin chi tiết đơn hàng theo mã đơn hàng. Sử dụng khi khách hàng muốn tra cứu đơn hàng."
    )
    
    collect_tool = FunctionTool.from_defaults(
        fn=collect_order_info,
        name="collect_order_info",
        description="Thu thập thông tin bổ sung từ khách hàng cho đơn hàng."
    )
    
    # Use configuration from agent_config
    order_config = agent_config.get("order_agent", {})
    
    # Build can_handoff_to list based on enabled agents
    can_handoff_to = []
    enabled_agents_desc = []
    handoff_instructions = []
    
    # Always can handoff back to KnowledgeAgent
    if agent_config.get("knowledge_agent", {}).get("enabled", False):
        can_handoff_to.append("KnowledgeAgent")
        enabled_agents_desc.append("KnowledgeAgent (truy vấn kiến thức)")
        handoff_instructions.append("- Câu hỏi về thông tin sản phẩm, giá cả, chính sách → chuyển đến KnowledgeAgent")
    
    if agent_config.get("support_agent", {}).get("enabled", False):
        can_handoff_to.append("SupportAgent")
        enabled_agents_desc.append("SupportAgent (hỗ trợ khách hàng)")
        handoff_instructions.append("- Khiếu nại về đơn hàng, yêu cầu hỗ trợ, báo lỗi → chuyển đến SupportAgent")
    
    # Enhanced system prompt with clear responsibilities
    base_prompt = """Bạn là OrderAgent - chuyên gia xử lý đơn hàng và giao dịch.

Trách nhiệm chính:
1. Tạo đơn hàng mới khi khách hàng muốn mua sản phẩm
2. Kiểm tra trạng thái đơn hàng theo yêu cầu
3. Thu thập đầy đủ thông tin cần thiết trước khi tạo đơn
4. Chuyển hướng phù hợp khi cần thiết

Quy trình tạo đơn hàng:
- Thu thập: tên khách hàng, số điện thoại, sản phẩm, số lượng
- Xác nhận thông tin trước khi tạo
- Tạo đơn và cung cấp mã đơn hàng"""
    
    if enabled_agents_desc:
        base_prompt += f"\n\nCác agent hỗ trợ: {', '.join(enabled_agents_desc)}"
        base_prompt += "\n\nKhi nào cần chuyển hướng:"
        base_prompt += "\n" + "\n".join(handoff_instructions)
        base_prompt += "\n\nLưu ý: CHỈ chuyển hướng khi không thể xử lý bằng tools hiện có."
    
    print('order agent:', base_prompt)
    return FunctionAgent(
        name="OrderAgent",
        description=order_config.get("description", "Chuyên gia xử lý đơn hàng và giao dịch"),
        tools=[create_order_tool, status_tool, collect_tool],
        can_handoff_to=can_handoff_to,
        verbose=True,
        # system_prompt=order_config.get("system_prompt", base_prompt)
        system_prompt=base_prompt,
        llm=llm_gemini
    )

def create_support_agent(doc_space_id: str, agent_config: Dict[str, Any]) -> FunctionAgent:
    """Create customer support agent with enhanced context preservation and issue tracking"""
    
    def handle_complaint(complaint: str, customer_name: str = "", order_id: str = "") -> str:
        """Handle customer complaint with detailed tracking"""
        import random
        from datetime import datetime
        
        print(f"🎫 HANDLE_COMPLAINT FUNCTION CALLED: complaint={complaint}, customer={customer_name}, order_id={order_id}", flush=True)
       
        
        if not complaint:
            print("❌ HANDLE_COMPLAINT: Missing complaint description")
            return "Lỗi: Vui lòng mô tả chi tiết vấn đề bạn gặp phải."
            
        ticket_id = f"TICKET{random.randint(1000, 9999)}"
        complaint_info = {
            "ticket_id": ticket_id,
            "complaint": complaint,
            "customer_name": customer_name,
            "order_id": order_id,
            "status": "open",
            "created_at": datetime.now().isoformat()
        }
        
        # Store complaint (in real app, this would be a database)
        if not hasattr(handle_complaint, 'complaints_db'):
            handle_complaint.complaints_db = {}
        handle_complaint.complaints_db[ticket_id] = complaint_info
        
        print(f"✅ HANDLE_COMPLAINT: Created ticket {ticket_id}")
        response = f"🎫 Đã tiếp nhận khiếu nại với mã số: {ticket_id}\n📝 Nội dung: {complaint}"
        if customer_name:
            response += f"\n👤 Khách hàng: {customer_name}"
        if order_id:
            response += f"\n📦 Đơn hàng liên quan: {order_id}"
        response += f"\n⏰ Thời gian: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n\n✅ Chúng tôi sẽ xử lý trong 24h và liên hệ lại với bạn."
        return response
    
    def provide_support(issue: str, issue_type: str = "general") -> str:
        """Provide technical support with categorization"""
        import random
        from datetime import datetime
        
        if not issue:
            return "Lỗi: Vui lòng mô tả chi tiết vấn đề cần hỗ trợ."
            
        support_id = f"SUP{random.randint(1000, 9999)}"
        
        # Categorize common issues
        solutions = {
            "login": "Hướng dẫn đăng nhập: 1) Kiểm tra email/username 2) Reset mật khẩu nếu cần 3) Xóa cache trình duyệt",
            "payment": "Vấn đề thanh toán: 1) Kiểm tra thông tin thẻ 2) Đảm bảo có đủ số dư 3) Thử phương thức thanh toán khác",
            "delivery": "Vấn đề giao hàng: 1) Kiểm tra địa chỉ giao hàng 2) Liên hệ shipper 3) Theo dõi mã vận đơn",
            "product": "Vấn đề sản phẩm: 1) Kiểm tra hướng dẫn sử dụng 2) Liên hệ bảo hành 3) Đổi trả nếu lỗi"
        }
        
        response = f"🆔 Mã hỗ trợ: {support_id}\n📝 Vấn đề: {issue}\n📂 Loại: {issue_type}\n⏰ Thời gian: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n\n"
        
        if issue_type in solutions:
            response += f"💡 Hướng dẫn xử lý:\n{solutions[issue_type]}\n\n"
        
        response += "👨‍💻 Nếu vẫn chưa giải quyết được, đội ngũ kỹ thuật sẽ liên hệ hỗ trợ trực tiếp trong 2-4 giờ."
        return response
    
    def check_ticket_status(ticket_id: str) -> str:
        """Check complaint ticket status"""
        from datetime import datetime
        
        if not ticket_id:
            return "Lỗi: Vui lòng cung cấp mã ticket."
            
        if hasattr(handle_complaint, 'complaints_db') and ticket_id in handle_complaint.complaints_db:
            ticket = handle_complaint.complaints_db[ticket_id]
            created_time = datetime.fromisoformat(ticket['created_at']).strftime('%d/%m/%Y %H:%M')
            return f"🎫 Ticket {ticket_id}:\n📝 Nội dung: {ticket['complaint']}\n📊 Trạng thái: {ticket['status']}\n⏰ Ngày tạo: {created_time}"
        return f"❌ Không tìm thấy ticket {ticket_id}. Vui lòng kiểm tra lại mã số."
    
    def gather_issue_details(issue_info: str) -> str:
        """Gather more details about the customer issue"""
        return f"Đã ghi nhận: {issue_info}. Bạn có thể mô tả thêm chi tiết về vấn đề để tôi hỗ trợ tốt hơn không?"
    
    def escalate_to_human(issue_description: str) -> str:
        """Escalate complex issues to human support"""
        return f"Đã chuyển vấn đề '{issue_description}' lên bộ phận hỗ trợ cấp cao. Chúng tôi sẽ liên hệ với bạn trong 2-4 giờ."
    
    # Create tools with enhanced descriptions
    complaint_tool = FunctionTool.from_defaults(
        fn=handle_complaint,
        name="handle_complaint",
        description="Xử lý khiếu nại của khách hàng. Cần thông tin: mô tả khiếu nại, tên khách hàng (tùy chọn), mã đơn hàng (tùy chọn)."
    )
    
    support_tool = FunctionTool.from_defaults(
        fn=provide_support,
        name="provide_support",
        description="Cung cấp hỗ trợ kỹ thuật. Cần thông tin: mô tả vấn đề, loại vấn đề (login/payment/delivery/product/general)."
    )
    
    ticket_tool = FunctionTool.from_defaults(
        fn=check_ticket_status,
        name="check_ticket_status",
        description="Kiểm tra trạng thái ticket khiếu nại theo mã số."
    )
    
    gather_tool = FunctionTool.from_defaults(fn=gather_issue_details)
    escalate_tool = FunctionTool.from_defaults(fn=escalate_to_human)
    
    # Use configuration from agent_config
    support_config = agent_config.get("support_agent", {})
    print(support_config)
    # Build can_handoff_to list based on enabled agents
    can_handoff_to = []
    enabled_agents_desc = []
    handoff_instructions = []
    
    # Always can handoff back to KnowledgeAgent
    if agent_config.get("knowledge_agent", {}).get("enabled", False):
        can_handoff_to.append("KnowledgeAgent")
        enabled_agents_desc.append("KnowledgeAgent (truy vấn kiến thức)")
        handoff_instructions.append("- Câu hỏi về thông tin sản phẩm, chính sách, hướng dẫn → chuyển đến KnowledgeAgent")
    
    if agent_config.get("order_agent", {}).get("enabled", False):
        can_handoff_to.append("OrderAgent")
        enabled_agents_desc.append("OrderAgent (xử lý đơn hàng)")
        handoff_instructions.append("- Tạo đơn hàng mới, kiểm tra trạng thái đơn hàng → chuyển đến OrderAgent")
    
    # Enhanced system prompt with clear responsibilities
    base_prompt = """Bạn là SupportAgent - chuyên gia hỗ trợ khách hàng và xử lý khiếu nại.

Trách nhiệm chính:
1. Tiếp nhận và xử lý khiếu nại của khách hàng
2. Cung cấp hỗ trợ kỹ thuật và giải đáp thắc mắc
3. Theo dõi và cập nhật trạng thái các ticket
4. Chuyển hướng phù hợp khi cần thiết

Nguyên tắc làm việc:
- Lắng nghe và thấu hiểu vấn đề của khách hàng
- Thu thập thông tin chi tiết trước khi xử lý
- Cung cấp giải pháp cụ thể và hữu ích
- Theo dõi và đảm bảo vấn đề được giải quyết"""
    
    if enabled_agents_desc:
        base_prompt += f"\n\nCác agent hỗ trợ: {', '.join(enabled_agents_desc)}"
        base_prompt += "\n\nKhi nào cần chuyển hướng:"
        base_prompt += "\n" + "\n".join(handoff_instructions)
        base_prompt += "\n\nLưu ý: CHỈ chuyển hướng khi vấn đề nằm ngoài phạm vi hỗ trợ và khiếu nại."
    
    print(base_prompt)
    print(support_config.get("system_prompt", base_prompt))
    return FunctionAgent(
        name="SupportAgent",
        description=support_config.get("description", "Chuyên gia hỗ trợ khách hàng và xử lý khiếu nại"),
        tools=[complaint_tool, support_tool, ticket_tool, gather_tool, escalate_tool],
        can_handoff_to=can_handoff_to,
        verbose=True,
        system_prompt=support_config.get("system_prompt", base_prompt),
        llm=llm_gemini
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
    """Get or create agent workflow for doc space with optimization"""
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
    
    # Create agent workflow with swarm pattern and optimization
    # Always use KnowledgeAgent as root agent for consistency
    workflow = AgentWorkflow(
        agents=agents,
        root_agent="KnowledgeAgent",  # Always use KnowledgeAgent as root #agents[0].name
        verbose=True,
        timeout=30.0
    )
    

    
    # Cache the workflow
    workflow_cache[cache_key] = workflow
    
    return workflow

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the chat interface"""
    with open("dynamic.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.post("/chat")
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """Handle chat requests with dynamic agent configuration and context sharing"""
    try:
        # Get or create memory for the session
        session_key = f"{request.doc_space_id}_{request.session_id}"
        if session_key not in session_memories:
            try:
                session_memories[session_key] = Memory.from_defaults(
                    session_id=session_key, 
                    token_limit=40000,  # Enhanced token limit
                    chat_history_token_ratio=0.7,  # 70% for short-term memory
                    token_flush_size=3000,  # Flush size for long-term memory
                    async_database_uri=convert_url_for_asyncpg(os.getenv("DATABASE_URL", ""))  # Use PostgreSQL with asyncpg for memory storage
                )
            except Exception as e:
                print(f"Error creating async memory for session {session_key}: {e}")
                # Fallback to in-memory storage
                session_memories[session_key] = Memory.from_defaults(
                    session_id=session_key, 
                    token_limit=40000,
                    chat_history_token_ratio=0.7,
                    token_flush_size=3000
                )
        memory = session_memories[session_key]
        
        # Get agent workflow for the doc space
        workflow = get_agent_workflow(request.doc_space_id, db)
        
        # Get or create context for state sharing between agents
        context_key = f"{request.doc_space_id}_{request.session_id}"
        if context_key not in session_contexts:
            try:
                ctx = Context(workflow)
                # Initialize state for agents using ctx.store
                await ctx.store.set("state", {
                    "customer_info": {},
                    "order_details": {},
                    "conversation_context": {},
                    "handoff_data": {}
                })
                session_contexts[context_key] = ctx
            except Exception as e:
                print(f"Error creating async context for session {context_key}: {e}")
                # Fallback to basic context
                ctx = Context(workflow)
                session_contexts[context_key] = ctx
        else:
            ctx = session_contexts[context_key]
        
        # Use agent workflow to process the message with context
        response = await workflow.run(
            user_msg=request.message, 
            memory=memory,
            ctx=ctx
        )
        
        return JSONResponse(content={"response": str(response)})
        
    except Exception as e:
        return JSONResponse(
            content={"error": f"Đã xảy ra lỗi: {str(e)}"},
            status_code=500
        )

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest, db: Session = Depends(get_db)):
    """Handle streaming chat requests with context-aware multi-agent workflow"""
    
    async def generate_stream():
        try:
            # Get or create memory for the session
            session_key = f"{request.doc_space_id}_{request.session_id}"
            if session_key not in session_memories:
                try:
                    session_memories[session_key] = Memory.from_defaults(
                        session_id=session_key, 
                        token_limit=40000,  # Enhanced token limit
                        chat_history_token_ratio=0.7,  # 70% for short-term memory
                        token_flush_size=3000,  # Flush size for long-term memory
                        async_database_uri=convert_url_for_asyncpg(os.getenv("DATABASE_URL", ""))  # Use PostgreSQL with asyncpg for memory storage
                    )
                except Exception as e:
                    print(f"Error creating async memory for session {session_key}: {e}")
                    # Fallback to in-memory storage
                    session_memories[session_key] = Memory.from_defaults(
                        session_id=session_key, 
                        token_limit=40000,
                        chat_history_token_ratio=0.7,
                        token_flush_size=3000
                    )
            memory = session_memories[session_key]
            
            # Get agent workflow for the doc space
            workflow = get_agent_workflow(request.doc_space_id, db)
            
            # Get or create context for state sharing between agents (Google LlamaIndex approach)
            context_key = f"{request.doc_space_id}_{request.session_id}"
            if context_key not in session_contexts:
                try:
                    ctx = Context(workflow)
                    # Initialize state for agents using ctx.store (following Google's approach)
                    await ctx.store.set("state", {
                        "customer_info": {},
                        "orders": {},
                        "support_tickets": {},
                        "agent_notes": {},
                        "current_agent": "KnowledgeAgent",
                        "conversation_context": {}
                    })
                    session_contexts[context_key] = ctx
                except Exception as e:
                    print(f"Error creating async context for session {context_key}: {e}")
                    # Fallback to basic context
                    ctx = Context(workflow)
                    session_contexts[context_key] = ctx
            else:
                ctx = session_contexts[context_key]
            
            # Send initial processing message
            yield f"data: {json.dumps({'type': 'processing', 'data': 'Đang xử lý yêu cầu...'})}\n\n"
            
            # Run workflow with streaming and context
            handler = workflow.run(
                user_msg=request.message, 
                memory=memory,
                ctx=ctx
            )
            
            # Stream events as they come in
            current_agent = None
            has_stream_content = False
            async for event in handler.stream_events():
                if isinstance(event, AgentInput):
                    agent_name = getattr(event, 'current_agent_name', 'Unknown')
                    # Chỉ hiển thị khi agent thay đổi để tránh spam
                    if current_agent != agent_name:
                        current_agent = agent_name
                        agent_input_data = {
                            "type": "agent_start",
                            "data": f"🤖 {agent_name} đang phân tích...",
                            "agent": agent_name
                        }
                        yield f"data: {json.dumps(agent_input_data)}\n\n"
                    
                elif isinstance(event, AgentStream):
                    # Stream the actual response content
                    if event.delta and event.delta.strip():
                        has_stream_content = True
                        stream_data = {
                            "type": "stream",
                            "data": event.delta
                        }
                        yield f"data: {json.dumps(stream_data)}\n\n"
                    
                elif isinstance(event, ToolCall):
                    tool_call_data = {
                        "type": "tool_call",
                        "data": f"🔧 Sử dụng công cụ: {event.tool_name}",
                        "tool_name": event.tool_name
                    }
                    yield f"data: {json.dumps(tool_call_data)}\n\n"
                    
                # elif isinstance(event, ToolCallResult):
                #     tool_result_data = {
                #         "type": "tool_result", 
                #         "data": f"Hoàn thành công cụ: {event.tool_name}"
                #     }
                #     yield f"data: {json.dumps(tool_result_data)}\n\n"
                    
                # elif isinstance(event, AgentOutput):
                #     agent_output_data = {
                #         "type": "agent_output",
                #         "data": "Agent đã hoàn thành xử lý"
                #     }
                #     yield f"data: {json.dumps(agent_output_data)}\n\n"
                    
                # elif isinstance(event, StopEvent):
                #     stop_data = {
                #         "type": "stop_event",
                #         "data": "Workflow đã hoàn thành"
                #     }
                #     yield f"data: {json.dumps(stop_data)}\n\n"
            
            # Get the final result
            final_response = await handler
            
            # Get state to check which agent was used (following Google's approach)
            state = await ctx.store.get("state", {})
            current_agent = state.get("current_agent", "KnowledgeAgent")
            
            # Send final result - always send this to ensure response is displayed
            final_data = {
                "type": "final_response" if has_stream_content else "complete_response",
                "data": str(final_response),
                "agent": current_agent,
                "session_id": request.session_id,
                "has_streamed": has_stream_content
            }
            yield f"data: {json.dumps(final_data)}\n\n"

        except Exception as e:
            error_data = {
                "type": "error",
                "data": f"Đã xảy ra lỗi: {str(e)}"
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
    
    # Clear workflow cache for this doc space to force workflow recreation
    # but keep session_memories and session_contexts to preserve conversation history
    if doc_space_id in workflow_cache:
        del workflow_cache[doc_space_id]
    
    return JSONResponse(content={
        "message": "Agent configuration updated successfully, workflow cache cleared, memory preserved",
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