import os
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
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

app = FastAPI(title="RAG Chat Application")

# Request model
class ChatRequest(BaseModel):
    message: str

# Configure embedding model
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="gemini-embedding-001",
    embed_batch_size=10,
    embedding_config=EmbedContentConfig(output_dimensionality=1536),
)

# Configure LLM
llm_gemini = GoogleGenAI(model="gemini-2.0-flash", temperature=0.3)
Settings.llm = llm_gemini

# Setup database connection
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

# Create vector store index
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store
)

# Create query engine with filters
query_engine = index.as_query_engine(
    similarity_top_k=3,
    filters=MetadataFilters(
        filters=[
            MetadataFilter(
                key="doc_space_id",
                value='docspace_4ad232fb0bb1',
                operator=FilterOperator.EQ
            )
        ]
    ),
)

def query_knowledge(q: str) -> str:
    """Trả lời câu hỏi về các thông tin trong kho tài liệu"""
    response = query_engine.query(f"Đây là câu hỏi về các thông tin trong kho tài liệu của mình: {q}")
    return response.response

# Create function tool
qa_tool = FunctionTool.from_defaults(fn=query_knowledge)

# Create memory for chat history
chat_memory = Memory.from_defaults(session_id="default_session", token_limit=3000)

# Create knowledge agent
knowledge_agent = FunctionAgent(
    name="KnowledgeAgent",
    description="Trợ lý hữu ích cho việc lấy thông tin tài liệu",
    tools=[qa_tool],
    verbose=True,
    system_prompt="Bạn là trợ lý hữu ích của doc space chuyên trả lời về kiến thức hiện có."
)

# Create agent workflow
agent_workflow = AgentWorkflow(
    agents=[knowledge_agent],
    root_agent=knowledge_agent.name,
    initial_state={
        "research_notes": {},
        "report_content": "Not written yet.",
        "review": "Review required.",
    },
)

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the HTML chat interface"""
    with open("fast_rag.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)

@app.post("/chat")
async def chat(request: ChatRequest):
    """Handle chat requests"""
    try:
        # Use agent workflow to process the message with memory
        response = await agent_workflow.run(user_msg=request.message, memory=chat_memory)
        return JSONResponse(content={"response": str(response)})
    except Exception as e:
        return JSONResponse(
            content={"error": f"Đã xảy ra lỗi: {str(e)}"},
            status_code=500
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005)