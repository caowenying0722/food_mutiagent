"""Database connection utilities — supports SQLite and PostgreSQL."""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import CONFIG
from src.logging_config import get_logger

logger = get_logger("nutrition.database")

_ENGINE = None


def _build_db_url() -> str:
    if CONFIG.database.db_type == "sqlite":
        db_path = os.path.join(os.path.dirname(__file__), "..", "..", CONFIG.database.sqlite_path)
        return f"sqlite:///{os.path.abspath(db_path)}"
    return (
        f"postgresql://{CONFIG.database.user}:{CONFIG.database.password}"
        f"@{CONFIG.database.host}:{CONFIG.database.port}/{CONFIG.database.database}"
    )


def get_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE

    url = _build_db_url()
    if CONFIG.database.db_type == "sqlite":
        _ENGINE = create_engine(
            url,
            echo=False,
            connect_args={"check_same_thread": False},
            future=True,
        )
    else:
        _ENGINE = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=CONFIG.database.pool_size,
            max_overflow=CONFIG.database.max_overflow,
            future=True,
        )
    return _ENGINE


def get_session_factory():
    return sessionmaker(bind=get_engine())


@contextmanager
def get_db_session() -> Session:
    factory = get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS foods (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name VARCHAR(255) NOT NULL,
    calories REAL,
    protein REAL,
    carbs REAL,
    fat REAL,
    fiber REAL,
    sugar REAL,
    sodium REAL,
    category VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS food_categories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name VARCHAR(100) NOT NULL UNIQUE,
    description TEXT
);

CREATE TABLE IF NOT EXISTS nutritional_targets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id VARCHAR(100) NOT NULL,
    target_calories REAL,
    target_protein REAL,
    target_carbs REAL,
    target_fat REAL,
    target_fiber REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_restrictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id VARCHAR(100) NOT NULL,
    restriction_type VARCHAR(50) NOT NULL,
    restriction_value VARCHAR(255) NOT NULL,
    severity VARCHAR(20) DEFAULT 'moderate',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_long_term_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id VARCHAR(100) NOT NULL,
    memory_type VARCHAR(50) NOT NULL,
    content TEXT NOT NULL,
    summary TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS meals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id VARCHAR(100) NOT NULL,
    meal_type VARCHAR(50),
    name VARCHAR(255) NOT NULL,
    food_items TEXT NOT NULL,
    total_calories REAL,
    total_protein REAL,
    total_carbs REAL,
    total_fat REAL,
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS task_graphs (
    graph_id VARCHAR(100) PRIMARY KEY,
    user_id VARCHAR(100) NOT NULL,
    session_id VARCHAR(100) NOT NULL,
    root_query TEXT NOT NULL,
    status VARCHAR(30) NOT NULL,
    metadata TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS task_graph_tasks (
    id VARCHAR(140) PRIMARY KEY,
    graph_id VARCHAR(100) NOT NULL,
    task_id VARCHAR(100) NOT NULL,
    name TEXT NOT NULL,
    description TEXT NOT NULL,
    dependencies TEXT,
    tool_name VARCHAR(255),
    agent_name VARCHAR(255),
    status VARCHAR(30) NOT NULL,
    result TEXT,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_foods_name ON foods(name);
CREATE INDEX IF NOT EXISTS idx_foods_category ON foods(category);
CREATE INDEX IF NOT EXISTS idx_nutritional_targets_user ON nutritional_targets(user_id);
CREATE INDEX IF NOT EXISTS idx_user_restrictions_user ON user_restrictions(user_id);
CREATE INDEX IF NOT EXISTS idx_user_long_term_memory_user ON user_long_term_memory(user_id);
CREATE INDEX IF NOT EXISTS idx_meals_user ON meals(user_id);
CREATE INDEX IF NOT EXISTS idx_meals_logged ON meals(logged_at);
CREATE INDEX IF NOT EXISTS idx_task_graphs_session ON task_graphs(session_id, status);
CREATE INDEX IF NOT EXISTS idx_task_graph_tasks_graph ON task_graph_tasks(graph_id);
"""

SQLITE_VIEWS = """
CREATE VIEW IF NOT EXISTS nutrition_data AS
SELECT id AS food_id, calories, protein, carbs, fat, fiber
FROM foods;
"""

SAMPLE_FOODS = [
    ("鸡胸肉", 165, 31.0, 0.0, 3.6, 0.0, 0.0, 74, "蛋白质"),
    ("米饭", 116, 2.6, 25.9, 0.3, 0.3, 0.1, 2, "主食"),
    ("西兰花", 55, 3.7, 11.0, 0.6, 5.1, 2.2, 33, "蔬菜"),
    ("三文鱼", 208, 20.0, 0.0, 13.0, 0.0, 0.0, 59, "蛋白质"),
    ("红薯", 103, 2.3, 24.0, 0.1, 3.3, 7.4, 41, "蔬菜"),
    ("杏仁", 164, 6.0, 6.0, 14.0, 3.5, 1.2, 0, "零食"),
    ("希腊酸奶", 100, 17.0, 6.0, 0.7, 0.0, 4.0, 60, "乳制品"),
    ("牛油果", 160, 2.0, 9.0, 15.0, 7.0, 0.7, 7, "水果"),
    ("鸡蛋", 155, 13.0, 1.1, 11.0, 0.0, 1.1, 156, "蛋白质"),
    ("燕麦", 158, 6.0, 27.0, 3.0, 4.0, 1.0, 0, "主食"),
    ("豆腐", 76, 8.0, 1.9, 4.8, 0.3, 0.7, 7, "蛋白质"),
    ("牛奶", 61, 3.2, 4.8, 3.3, 0.0, 5.1, 43, "乳制品"),
    ("苹果", 52, 0.3, 14.0, 0.2, 2.4, 10.4, 1, "水果"),
    ("番茄", 18, 0.9, 3.9, 0.2, 1.2, 2.6, 5, "蔬菜"),
    ("全麦面包", 247, 13.0, 41.0, 3.4, 7.0, 5.0, 400, "主食"),
    ("胡萝卜", 41, 0.9, 10.0, 0.2, 2.8, 4.7, 69, "蔬菜"),
    ("土豆", 77, 2.0, 17.0, 0.1, 2.2, 0.8, 6, "蔬菜"),
    ("虾仁", 99, 24.0, 0.2, 0.3, 0.0, 0.0, 111, "蛋白质"),
    ("菠菜", 23, 2.9, 3.6, 0.4, 2.2, 0.4, 79, "蔬菜"),
    ("香蕉", 89, 1.1, 23.0, 0.3, 2.6, 12.2, 1, "水果"),
]


def init_database():
    engine = get_engine()

    if CONFIG.database.db_type == "sqlite":
        with engine.connect() as conn:
            for statement in SQLITE_SCHEMA.split(";"):
                statement = statement.strip()
                if statement:
                    conn.execute(text(statement))
            conn.commit()

        with engine.connect() as conn:
            count = conn.execute(text("SELECT COUNT(*) FROM foods")).scalar()
            if count == 0:
                for food in SAMPLE_FOODS:
                    conn.execute(
                        text(
                            """
                            INSERT INTO foods (name, calories, protein, carbs, fat, fiber, sugar, sodium, category)
                            VALUES (:n, :cal, :pro, :car, :fat, :fib, :sug, :sod, :cat)
                            """
                        ),
                        {
                            "n": food[0],
                            "cal": food[1],
                            "pro": food[2],
                            "car": food[3],
                            "fat": food[4],
                            "fib": food[5],
                            "sug": food[6],
                            "sod": food[7],
                            "cat": food[8],
                        },
                    )
                conn.commit()
        with engine.connect() as conn:
            for statement in SQLITE_VIEWS.split(";"):
                statement = statement.strip()
                if statement:
                    conn.execute(text(statement))
            conn.commit()
        return {"success": True, "db_type": "sqlite"}

    schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
    if os.path.exists(schema_path):
        with open(schema_path, "r", encoding="utf-8") as file:
            schema_sql = file.read()
        with engine.connect() as conn:
            for statement in schema_sql.split(";"):
                statement = statement.strip()
                if statement:
                    conn.execute(text(statement))
            conn.commit()
        return {"success": True, "db_type": "postgresql"}

    return {"success": False, "error": "Schema file not found"}


def check_database_health() -> dict[str, object]:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "healthy", "detail": f"{CONFIG.database.db_type} reachable"}
    except Exception as exc:
        logger.warning("Database health check failed", extra={"payload": {"error": str(exc)}})
        return {"status": "unhealthy", "detail": str(exc)}


async def check_database_health_async() -> dict[str, object]:
    return await asyncio.to_thread(check_database_health)
