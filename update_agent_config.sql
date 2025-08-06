-- SQL script to update agent_config for a specific doc space
-- Replace 'your_doc_space_id' with the actual doc_space_id you want to update

UPDATE doc_spaces 
SET agent_config = '{
    "knowledge_agent": {
        "enabled": true,
        "locked": true,
        "system_prompt": "Bạn là trợ lý hữu ích của doc space chuyên trả lời về kiến thức hiện có và có thể hỗ trợ về đơn hàng.",
        "description": "Agent chính để truy vấn tài liệu và điều phối"
    },
    "order_agent": {
        "enabled": true,
        "locked": false,
        "system_prompt": "Bạn là chuyên gia xử lý đơn hàng và giao dịch, hỗ trợ khách hàng mua sắm",
        "description": "Xử lý đơn hàng, thanh toán và giao dịch"
    },
    "support_agent": {
        "enabled": false,
        "locked": false,
        "system_prompt": "Bạn là chuyên viên hỗ trợ khách hàng chuyên nghiệp",
        "description": "Hỗ trợ khách hàng và xử lý khiếu nại"
    }
}'::jsonb
WHERE doc_space_id = 'your_doc_space_id';

-- Example usage for specific doc spaces:
-- For docspace_4ad232fb0bb1:
-- UPDATE doc_spaces 
-- SET agent_config = '{ ... }'::jsonb
-- WHERE doc_space_id = 'docspace_4ad232fb0bb1';

-- For docspace_ecommerce_001:
-- UPDATE doc_spaces 
-- SET agent_config = '{ ... }'::jsonb
-- WHERE doc_space_id = 'docspace_ecommerce_001';

-- To check current agent_config:
-- SELECT doc_space_id, name, agent_config FROM doc_spaces;

-- To update all doc spaces with this config:
-- UPDATE doc_spaces 
-- SET agent_config = '{ ... }'::jsonb;