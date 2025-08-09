#!/usr/bin/env python3
"""
Comprehensive test for multi-agent dynamic system
Testing with doc_space_id: 4ad232fb0bb1
Products: Lư gốm nắp gốm, BỘ XÔNG ĐIỆN TRONG PHÒNG, BỘ XÔNG TRẦM Ô TÔ, Giá đỡ đốt nhang vòng phổ thông, BỘ XÔNG TRẦM HƯƠNG
"""

import asyncio
import aiohttp
import json
import time
from datetime import datetime
from typing import Dict, List, Any

# Test configuration
BASE_URL = "http://localhost:8006"
DOC_SPACE_ID = "docspace_4ad232fb0bb1"
SESSION_ID = "test_session_" + str(int(time.time()))

# Test queries for different scenarios
TEST_QUERIES = [
    # Câu hỏi vu vơ
    {
        "category": "General Questions",
        "queries": [
            "Xin chào, bạn có thể giúp gì cho tôi?",
            "Hôm nay thời tiết thế nào?",
            "Bạn là ai?",
            "Công ty bạn làm gì?"
        ]
    },
    # Câu hỏi về sản phẩm
    {
        "category": "Product Inquiries",
        "queries": [
            "Cho tôi biết về sản phẩm Lư gốm nắp gốm",
            "BỘ XÔNG ĐIỆN TRONG PHÒNG có những tính năng gì?",
            "Giá của BỘ XÔNG TRẦM Ô TÔ là bao nhiêu?",
            "Giá đỡ đốt nhang vòng phổ thông dùng như thế nào?",
            "BỘ XÔNG TRẦM HƯƠNG có màu gì?",
            "Sản phẩm nào bán chạy nhất?",
            "Có sản phẩm nào mới không?"
        ]
    },
    # Câu hỏi đặt hàng với đủ thông tin
    {
        "category": "Order Placement",
        "queries": [
            "Tôi muốn đặt 2 cái Lư gốm nắp gốm, tên tôi là Nguyễn Văn A, số điện thoại 0901234567",
            "Đặt hàng 1 BỘ XÔNG ĐIỆN TRONG PHÒNG cho khách hàng Trần Thị B, SĐT: 0987654321",
            "Tôi cần mua 3 Giá đỡ đốt nhang vòng phổ thông, tên: Lê Văn C, điện thoại: 0912345678"
        ]
    },
    # Test duplicate prevention
    {
        "category": "Duplicate Prevention Test",
        "queries": [
            "Cho tôi biết về sản phẩm Lư gốm nắp gốm",  # Repeat from above
            "cho tôi biết về sản phẩm lư gốm nắp gốm",   # Same but different case
            "  Cho tôi biết về sản phẩm Lư gốm nắp gốm  ", # Same with whitespace
        ]
    }
]

class MultiAgentTester:
    def __init__(self):
        self.session = None
        self.test_results = []
        self.total_tests = 0
        self.passed_tests = 0
        
    async def setup_session(self):
        """Setup aiohttp session"""
        self.session = aiohttp.ClientSession()
        
    async def cleanup_session(self):
        """Cleanup aiohttp session"""
        if self.session:
            await self.session.close()
            
    async def test_health_check(self):
        """Test if server is running"""
        print("\n🔍 Testing server health...")
        try:
            async with self.session.get(f"{BASE_URL}/health") as response:
                if response.status == 200:
                    print("✅ Server is healthy")
                    return True
                else:
                    print(f"❌ Server health check failed: {response.status}")
                    return False
        except Exception as e:
            print(f"❌ Cannot connect to server: {e}")
            return False
            
    async def test_chat_endpoint(self, query: str, category: str) -> Dict[str, Any]:
        """Test regular chat endpoint"""
        start_time = time.time()
        
        payload = {
            "message": query,
            "doc_space_id": DOC_SPACE_ID,
            "session_id": SESSION_ID
        }
        
        try:
            async with self.session.post(
                f"{BASE_URL}/chat",
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                end_time = time.time()
                response_time = end_time - start_time
                
                if response.status == 200:
                    result = await response.json()
                    
                    test_result = {
                        "category": category,
                        "query": query,
                        "endpoint": "chat",
                        "status": "success",
                        "response_time": round(response_time, 2),
                        "response_length": len(result.get("response", "")),
                        "agent_used": result.get("agent_used", "unknown"),
                        "response": result.get("response", "")[:200] + "..." if len(result.get("response", "")) > 200 else result.get("response", "")
                    }
                    
                    print(f"✅ Chat test passed - {response_time:.2f}s - Agent: {result.get('agent_used', 'unknown')}")
                    self.passed_tests += 1
                    
                else:
                    test_result = {
                        "category": category,
                        "query": query,
                        "endpoint": "chat",
                        "status": "failed",
                        "response_time": round(response_time, 2),
                        "error": f"HTTP {response.status}"
                    }
                    print(f"❌ Chat test failed - HTTP {response.status}")
                    
        except Exception as e:
            test_result = {
                "category": category,
                "query": query,
                "endpoint": "chat",
                "status": "error",
                "error": str(e)
            }
            print(f"❌ Chat test error: {e}")
            
        self.total_tests += 1
        self.test_results.append(test_result)
        return test_result
        
    async def test_stream_endpoint(self, query: str, category: str) -> Dict[str, Any]:
        """Test streaming chat endpoint with detailed logging"""
        start_time = time.time()
        
        payload = {
            "message": query,
            "doc_space_id": DOC_SPACE_ID,
            "session_id": SESSION_ID
        }
        
        print(f"\n🔄 Testing STREAM for: {query[:50]}...")
        print("📋 Stream Events Log:")
        
        try:
            async with self.session.post(
                f"{BASE_URL}/chat/stream",
                json=payload,
                headers={"Content-Type": "application/json"}
            ) as response:
                
                if response.status != 200:
                    print(f"❌ Stream failed with HTTP {response.status}")
                    return {"status": "failed", "error": f"HTTP {response.status}"}
                
                full_response = ""
                event_count = 0
                agents_used = set()
                
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    if line.startswith('data: '):
                        try:
                            data = json.loads(line[6:])
                            event_count += 1
                            
                            # Log different types of events
                            if data.get('type') == 'agent_start':
                                agent_name = data.get('agent', 'unknown')
                                agents_used.add(agent_name)
                                print(f"   🤖 Agent Started: {agent_name}")
                                
                            elif data.get('type') == 'tool_call':
                                tool_name = data.get('tool_name', 'unknown')
                                print(f"   🔧 Tool Called: {tool_name}")
                                if 'args' in data:
                                    print(f"      Args: {json.dumps(data['args'], ensure_ascii=False)[:100]}...")
                                    
                            elif data.get('type') == 'tool_result':
                                tool_name = data.get('tool_name', 'unknown')
                                print(f"   ✅ Tool Result: {tool_name}")
                                if 'result' in data:
                                    result_preview = str(data['result'])[:100] + "..." if len(str(data['result'])) > 100 else str(data['result'])
                                    print(f"      Result: {result_preview}")
                                    
                            elif data.get('type') == 'agent_step':
                                print(f"   📝 Agent Step: {data.get('step', 'unknown')}")
                                
                            elif data.get('type') == 'response':
                                response_text = data.get('response', '')
                                full_response += response_text
                                if response_text.strip():
                                    print(f"   💬 Response Chunk: {response_text[:50]}...")
                                    
                            elif data.get('type') == 'conversation_context':
                                print(f"   🧠 Context Updated: {data.get('context', {})}")
                                
                            elif data.get('type') == 'final_response':
                                final_resp = data.get('response', '')
                                agent_used = data.get('agent_used', 'unknown')
                                print(f"   🎯 Final Response from {agent_used}: {len(final_resp)} chars")
                                if not full_response:  # If no streaming chunks, use final response
                                    full_response = final_resp
                                    
                        except json.JSONDecodeError:
                            print(f"   ⚠️  Invalid JSON: {line}")
                            
                end_time = time.time()
                response_time = end_time - start_time
                
                test_result = {
                    "category": category,
                    "query": query,
                    "endpoint": "stream",
                    "status": "success",
                    "response_time": round(response_time, 2),
                    "response_length": len(full_response),
                    "event_count": event_count,
                    "agents_used": list(agents_used),
                    "response": full_response[:200] + "..." if len(full_response) > 200 else full_response
                }
                
                print(f"✅ Stream test completed - {response_time:.2f}s - {event_count} events - Agents: {list(agents_used)}")
                self.passed_tests += 1
                
        except Exception as e:
            test_result = {
                "category": category,
                "query": query,
                "endpoint": "stream",
                "status": "error",
                "error": str(e)
            }
            print(f"❌ Stream test error: {e}")
            
        self.total_tests += 1
        self.test_results.append(test_result)
        return test_result
        
    async def run_comprehensive_tests(self):
        """Run all comprehensive tests"""
        print(f"\n🚀 Starting Comprehensive Multi-Agent Tests")
        print(f"📍 Doc Space ID: {DOC_SPACE_ID}")
        print(f"🔗 Session ID: {SESSION_ID}")
        print(f"🌐 Base URL: {BASE_URL}")
        print("=" * 80)
        
        # Health check first
        if not await self.test_health_check():
            print("❌ Server is not healthy, aborting tests")
            return
            
        # Run tests for each category
        for category_data in TEST_QUERIES:
            category = category_data["category"]
            queries = category_data["queries"]
            
            print(f"\n📂 Testing Category: {category}")
            print("-" * 60)
            
            for i, query in enumerate(queries, 1):
                print(f"\n🔍 Test {i}/{len(queries)}: {query[:50]}...")
                
                # Test both endpoints
                await self.test_chat_endpoint(query, category)
                await asyncio.sleep(1)  # Small delay between tests
                
                await self.test_stream_endpoint(query, category)
                await asyncio.sleep(2)  # Longer delay for stream tests
                
        # Generate summary report
        await self.generate_report()
        
    async def generate_report(self):
        """Generate comprehensive test report"""
        print("\n" + "=" * 80)
        print("📊 COMPREHENSIVE TEST REPORT")
        print("=" * 80)
        
        print(f"\n📈 Overall Statistics:")
        print(f"   Total Tests: {self.total_tests}")
        print(f"   Passed: {self.passed_tests}")
        print(f"   Failed: {self.total_tests - self.passed_tests}")
        print(f"   Success Rate: {(self.passed_tests/self.total_tests*100):.1f}%")
        
        # Response time analysis
        response_times = [r.get('response_time', 0) for r in self.test_results if 'response_time' in r]
        if response_times:
            avg_time = sum(response_times) / len(response_times)
            max_time = max(response_times)
            min_time = min(response_times)
            
            print(f"\n⏱️  Response Time Analysis:")
            print(f"   Average: {avg_time:.2f}s")
            print(f"   Fastest: {min_time:.2f}s")
            print(f"   Slowest: {max_time:.2f}s")
            
        # Category breakdown
        categories = {}
        for result in self.test_results:
            cat = result.get('category', 'Unknown')
            if cat not in categories:
                categories[cat] = {'total': 0, 'passed': 0}
            categories[cat]['total'] += 1
            if result.get('status') == 'success':
                categories[cat]['passed'] += 1
                
        print(f"\n📋 Results by Category:")
        for cat, stats in categories.items():
            success_rate = (stats['passed'] / stats['total'] * 100) if stats['total'] > 0 else 0
            print(f"   {cat}: {stats['passed']}/{stats['total']} ({success_rate:.1f}%)")
            
        # Agent usage analysis
        agents_used = {}
        for result in self.test_results:
            if 'agents_used' in result:
                for agent in result['agents_used']:
                    agents_used[agent] = agents_used.get(agent, 0) + 1
            elif 'agent_used' in result:
                agent = result['agent_used']
                agents_used[agent] = agents_used.get(agent, 0) + 1
                
        if agents_used:
            print(f"\n🤖 Agent Usage:")
            for agent, count in sorted(agents_used.items(), key=lambda x: x[1], reverse=True):
                print(f"   {agent}: {count} times")
                
        # Save detailed results to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"test_results_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                'timestamp': timestamp,
                'doc_space_id': DOC_SPACE_ID,
                'session_id': SESSION_ID,
                'summary': {
                    'total_tests': self.total_tests,
                    'passed_tests': self.passed_tests,
                    'success_rate': (self.passed_tests/self.total_tests*100) if self.total_tests > 0 else 0,
                    'avg_response_time': sum(response_times) / len(response_times) if response_times else 0
                },
                'detailed_results': self.test_results
            }, f, ensure_ascii=False, indent=2)
            
        print(f"\n💾 Detailed results saved to: {filename}")
        print("\n🎉 Testing completed!")

async def main():
    """Main test runner"""
    tester = MultiAgentTester()
    
    try:
        await tester.setup_session()
        await tester.run_comprehensive_tests()
    finally:
        await tester.cleanup_session()

if __name__ == "__main__":
    asyncio.run(main())