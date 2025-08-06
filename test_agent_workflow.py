import requests
import json
import time

def test_agent_workflow():
    """Test chi tiết workflow chuyển đổi giữa các agent"""
    
    base_url = "http://localhost:8006"
    doc_space_id = "docspace_4ad232fb0bb1"
    session_id = "workflow_test"
    
    print("=== TEST AGENT WORKFLOW ===")
    print(f"Doc Space ID: {doc_space_id}")
    print(f"Session ID: {session_id}")
    print("\n" + "="*60)
    
    # Xóa memory trước khi test
    print("\n0. Xóa session memory cũ:")
    try:
        response = requests.delete(f"{base_url}/doc-spaces/{doc_space_id}/sessions/{session_id}/memory")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            print("   ✅ Memory đã được xóa")
    except Exception as e:
        print(f"   ❌ Exception: {e}")
    
    # Test scenarios với các loại yêu cầu khác nhau
    test_scenarios = [
        {
            "name": "Yêu cầu đặt hàng rõ ràng",
            "message": "Tôi muốn đặt hàng 2 lư gốm nấp màu xanh",
            "expected_agent": "OrderAgent"
        },
        {
            "name": "Yêu cầu thông tin sản phẩm", 
            "message": "Cho tôi biết thông tin về lư gốm nấp",
            "expected_agent": "KnowledgeAgent"
        },
        {
            "name": "Yêu cầu hỗ trợ",
            "message": "Tôi cần hỗ trợ về sản phẩm",
            "expected_agent": "SupportAgent"
        },
        {
            "name": "Yêu cầu mua hàng với thông tin chi tiết",
            "message": "Tôi muốn mua lư gốm, bạn có thể tư vấn cho tôi không?",
            "expected_agent": "OrderAgent hoặc KnowledgeAgent"
        }
    ]
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\n{i}. {scenario['name']}:")
        print(f"   Message: '{scenario['message']}'")
        print(f"   Expected Agent: {scenario['expected_agent']}")
        
        try:
            # Gửi request
            response = requests.post(
                f"{base_url}/chat",
                json={
                    "message": scenario['message'],
                    "doc_space_id": doc_space_id,
                    "session_id": session_id
                },
                timeout=30
            )
            
            print(f"   Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                response_text = data.get('response', 'No response')
                print(f"   Response: {response_text}")
                
                # Kiểm tra session memory để xem agent nào được gọi
                time.sleep(1)  # Đợi một chút để memory được cập nhật
                
                memory_response = requests.get(f"{base_url}/doc-spaces/{doc_space_id}/sessions/{session_id}/memory")
                if memory_response.status_code == 200:
                    memory_data = memory_response.json()
                    messages = memory_data.get('messages', [])
                    
                    # Tìm tool message gần nhất
                    tool_messages = [msg for msg in messages if msg.startswith('tool: Agent')]
                    if tool_messages:
                        latest_tool_msg = tool_messages[-1]
                        print(f"   🤖 Agent được gọi: {latest_tool_msg}")
                        
                        # Phân tích agent nào được gọi
                        if 'OrderAgent' in latest_tool_msg:
                            print("   ✅ OrderAgent đã được gọi")
                        elif 'KnowledgeAgent' in latest_tool_msg:
                            print("   ✅ KnowledgeAgent đã được gọi")
                        elif 'SupportAgent' in latest_tool_msg:
                            print("   ✅ SupportAgent đã được gọi")
                        else:
                            print("   ⚠️  Không xác định được agent")
                    else:
                        print("   ⚠️  Không tìm thấy tool message")
                        
                    print(f"   📊 Total messages: {memory_data.get('message_count', 0)}")
                else:
                    print(f"   ❌ Không thể lấy memory: {memory_response.status_code}")
            else:
                print(f"   ❌ Lỗi: {response.text}")
                
        except Exception as e:
            print(f"   ❌ Exception: {e}")
        
        print("   " + "-"*50)
        time.sleep(2)  # Delay giữa các test
    
    # Hiển thị toàn bộ session memory cuối cùng
    print("\n" + "="*60)
    print("TOÀN BỘ SESSION MEMORY:")
    try:
        response = requests.get(f"{base_url}/doc-spaces/{doc_space_id}/sessions/{session_id}/memory")
        if response.status_code == 200:
            memory_data = response.json()
            print(json.dumps(memory_data, indent=2, ensure_ascii=False))
        else:
            print(f"❌ Không thể lấy memory: {response.status_code}")
    except Exception as e:
        print(f"❌ Exception: {e}")
    
    print("\n" + "="*60)
    print("=== KẾT THÚC TEST WORKFLOW ===")

if __name__ == "__main__":
    test_agent_workflow()