-- PostgreSQL Schema for Nutrition Assistant
-- Requires pgvector extension: CREATE EXTENSION IF NOT EXISTS vector;

-- Foods table
CREATE TABLE IF NOT EXISTS foods (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    calories DECIMAL(10,2),
    protein DECIMAL(10,2),
    carbs DECIMAL(10,2),
    fat DECIMAL(10,2),
    fiber DECIMAL(10,2),
    sugar DECIMAL(10,2),
    sodium DECIMAL(10,2),
    category VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Food categories table
CREATE TABLE IF NOT EXISTS food_categories (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL UNIQUE,
    description TEXT
);

-- User nutritional targets
CREATE TABLE IF NOT EXISTS nutritional_targets (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL,
    target_calories DECIMAL(10,2),
    target_protein DECIMAL(10,2),
    target_carbs DECIMAL(10,2),
    target_fat DECIMAL(10,2),
    target_fiber DECIMAL(10,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- User dietary restrictions
CREATE TABLE IF NOT EXISTS user_restrictions (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL,
    restriction_type VARCHAR(50) NOT NULL, -- 'allergy', 'intolerance', 'preference'
    restriction_value VARCHAR(255) NOT NULL, -- 'peanut', 'gluten', 'vegetarian'
    severity VARCHAR(20) DEFAULT 'moderate', -- 'severe', 'moderate', 'mild'
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- User long-term memory (pgvector embedding)
CREATE TABLE IF NOT EXISTS user_long_term_memory (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL,
    memory_type VARCHAR(50) NOT NULL, -- 'preference', 'restriction', 'goal'
    content TEXT NOT NULL,
    embedding_id VARCHAR(100), -- Reference to Milvus if needed
    summary JSONB, -- LLM generated summary
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Meals and meal plans
CREATE TABLE IF NOT EXISTS meals (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL,
    meal_type VARCHAR(50), -- 'breakfast', 'lunch', 'dinner', 'snack'
    name VARCHAR(255) NOT NULL,
    food_items JSONB NOT NULL, -- [{food_id, quantity, unit}]
    total_calories DECIMAL(10,2),
    total_protein DECIMAL(10,2),
    total_carbs DECIMAL(10,2),
    total_fat DECIMAL(10,2),
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Persistent task graphs for cross-session recovery
CREATE TABLE IF NOT EXISTS task_graphs (
    graph_id VARCHAR(100) PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL,
    session_id VARCHAR(100) NOT NULL,
    root_query TEXT NOT NULL,
    status VARCHAR(30) NOT NULL,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS task_graph_tasks (
    id VARCHAR(140) PRIMARY KEY,
    graph_id VARCHAR(100) NOT NULL,
    task_id VARCHAR(100) NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    dependencies JSONB,
    tool_name VARCHAR(255),
    agent_name VARCHAR(255),
    status VARCHAR(30) NOT NULL,
    result JSONB,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for common queries
CREATE INDEX IF NOT EXISTS idx_foods_name ON foods(name);
CREATE INDEX IF NOT EXISTS idx_foods_category ON foods(category);
CREATE INDEX IF NOT EXISTS idx_nutritional_targets_user ON nutritional_targets(user_id);
CREATE INDEX IF NOT EXISTS idx_user_restrictions_user ON user_restrictions(user_id);
CREATE INDEX IF NOT EXISTS idx_user_long_term_memory_user ON user_long_term_memory(user_id);
CREATE INDEX IF NOT EXISTS idx_meals_user ON meals(user_id);
CREATE INDEX IF NOT EXISTS idx_meals_logged ON meals(logged_at);
CREATE INDEX IF NOT EXISTS idx_task_graphs_session ON task_graphs(session_id, status);
CREATE INDEX IF NOT EXISTS idx_task_graph_tasks_graph ON task_graph_tasks(graph_id);

-- Insert sample data
INSERT INTO foods (name, calories, protein, carbs, fat, fiber, sugar, sodium, category) VALUES
('Chicken Breast', 165, 31, 0, 3.6, 0, 0, 74, 'protein'),
('Brown Rice', 216, 5, 45, 1.8, 3.5, 0.7, 1, 'grain'),
('Broccoli', 55, 3.7, 11, 0.6, 5.1, 2.2, 33, 'vegetable'),
('Salmon', 208, 20, 0, 13, 0, 0, 59, 'protein'),
('Sweet Potato', 103, 2.3, 24, 0.1, 3.3, 7.4, 41, 'vegetable'),
('Almonds', 164, 6, 6, 14, 3.5, 1.2, 0, 'snack'),
('Greek Yogurt', 100, 17, 6, 0.7, 0, 4, 60, 'dairy'),
('Avocado', 160, 2, 9, 15, 7, 0.7, 7, 'fruit'),
('Egg', 155, 13, 1.1, 11, 0, 1.1, 156, 'protein'),
('Oatmeal', 158, 6, 27, 3, 4, 1, 0, 'grain')
ON CONFLICT DO NOTHING;
