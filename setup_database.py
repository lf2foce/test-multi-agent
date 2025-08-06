import os
import json
from sqlalchemy import create_engine, Column, String, Text, Boolean, Integer, JSON
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from sqlalchemy.orm import Mapped, mapped_column
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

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
    agent_config: Mapped[dict] = mapped_column(JSON, nullable=True)

def create_tables():
    """Create database tables"""
    Base.metadata.create_all(bind=engine)
    print("Tables created successfully!")

def insert_sample_data():
    """Insert sample doc spaces with agent configurations"""
    db = SessionLocal()
    
    try:
        # Sample agent configurations
        
        # Doc Space 1: Knowledge only (default)
        knowledge_only_config = {
            "knowledge_agent": {
                "enabled": True,
                "locked": True,
                "system_prompt": "Bạn là trợ lý hữu ích của doc space chuyên trả lời về kiến thức hiện có.",
                "description": "Agent chính để truy vấn và phân tích tài liệu"
            },
            "order_agent": {
                "enabled": False,
                "locked": False,
                "system_prompt": "Bạn là chuyên gia xử lý đơn hàng và giao dịch",
                "description": "Xử lý các yêu cầu liên quan đến đơn hàng"
            },
            "support_agent": {
                "enabled": False,
                "locked": False,
                "system_prompt": "Bạn là chuyên viên hỗ trợ khách hàng chuyên nghiệp",
                "description": "Hỗ trợ khách hàng và xử lý khiếu nại"
            }
        }
        
        # Doc Space 2: Knowledge + Order
        knowledge_order_config = {
            "knowledge_agent": {
                "enabled": True,
                "locked": True,
                "system_prompt": "Bạn là trợ lý hữu ích của doc space chuyên trả lời về kiến thức hiện có và có thể hỗ trợ về đơn hàng.",
                "description": "Agent chính để truy vấn tài liệu và điều phối"
            },
            "order_agent": {
                "enabled": True,
                "locked": False,
                "system_prompt": "Bạn là chuyên gia xử lý đơn hàng và giao dịch, hỗ trợ khách hàng mua sắm",
                "description": "Xử lý đơn hàng, thanh toán và giao dịch"
            },
            "support_agent": {
                "enabled": False,
                "locked": False,
                "system_prompt": "Bạn là chuyên viên hỗ trợ khách hàng chuyên nghiệp",
                "description": "Hỗ trợ khách hàng và xử lý khiếu nại"
            }
        }
        
        # Doc Space 3: Full multi-agent
        full_multi_agent_config = {
            "knowledge_agent": {
                "enabled": True,
                "locked": True,
                "system_prompt": "Bạn là trợ lý AI thông minh, điều phối nhiều chuyên gia để hỗ trợ khách hàng toàn diện.",
                "description": "Agent điều phối chính và truy vấn tài liệu"
            },
            "order_agent": {
                "enabled": True,
                "locked": False,
                "system_prompt": "Bạn là chuyên gia xử lý đơn hàng, thanh toán và logistics",
                "description": "Chuyên gia đơn hàng và giao dịch"
            },
            "support_agent": {
                "enabled": True,
                "locked": False,
                "system_prompt": "Bạn là chuyên viên hỗ trợ khách hàng cao cấp, xử lý mọi vấn đề phức tạp",
                "description": "Chuyên viên hỗ trợ và chăm sóc khách hàng"
            }
        }
        
        # Create sample doc spaces
        doc_spaces = [
            DocSpace(
                doc_space_id="docspace_4ad232fb0bb1",
                user_id="user_001",
                name="Knowledge Base Only",
                description="Doc space chỉ sử dụng knowledge agent",
                agent_config=knowledge_only_config
            ),
            DocSpace(
                doc_space_id="docspace_ecommerce_001",
                user_id="user_002",
                name="E-commerce Support",
                description="Doc space hỗ trợ e-commerce với knowledge và order agent",
                agent_config=knowledge_order_config
            ),
            DocSpace(
                doc_space_id="docspace_full_service",
                user_id="user_003",
                name="Full Service Support",
                description="Doc space đầy đủ với tất cả agents",
                agent_config=full_multi_agent_config
            )
        ]
        
        # Insert data
        for doc_space in doc_spaces:
            # Check if already exists
            existing = db.query(DocSpace).filter(DocSpace.doc_space_id == doc_space.doc_space_id).first()
            if not existing:
                db.add(doc_space)
                print(f"Added doc space: {doc_space.name}")
            else:
                print(f"Doc space already exists: {doc_space.name}")
        
        db.commit()
        print("Sample data inserted successfully!")
        
        # Display configurations
        print("\n=== Agent Configurations ===")
        for doc_space in doc_spaces:
            print(f"\nDoc Space: {doc_space.name} ({doc_space.doc_space_id})")
            print(f"Agent Config: {json.dumps(doc_space.agent_config, indent=2, ensure_ascii=False)}")
        
    except Exception as e:
        print(f"Error inserting sample data: {e}")
        db.rollback()
    finally:
        db.close()

def show_current_data():
    """Show current data in doc_spaces table"""
    db = SessionLocal()
    
    try:
        doc_spaces = db.query(DocSpace).all()
        print("\n=== Current Doc Spaces ===")
        for doc_space in doc_spaces:
            print(f"\nDoc Space ID: {doc_space.doc_space_id}")
            print(f"User ID: {doc_space.user_id}")
            print(f"Name: {doc_space.name}")
            print(f"Description: {doc_space.description}")
            print(f"Active: {doc_space.is_active}")
            print(f"Agent Config: {json.dumps(doc_space.agent_config, indent=2, ensure_ascii=False)}")
            print("-" * 50)
    
    except Exception as e:
        print(f"Error showing data: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    print("Setting up database for dynamic multi-agent system...")
    
    # Create tables
    create_tables()
    
    # Insert sample data
    insert_sample_data()
    
    # Show current data
    show_current_data()
    
    print("\nDatabase setup completed!")
    print("\nYou can now run the multi-agent application with:")
    print("python3 multi_agent_dynamic.py")