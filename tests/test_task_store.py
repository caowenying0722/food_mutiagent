from uuid import uuid4

from src.tasks import TaskGraphStore


def test_task_graph_store_creates_and_loads_graph():
    store = TaskGraphStore()
    session_id = f"session-{uuid4()}"
    graph = store.create_graph(
        user_id="user-1",
        session_id=session_id,
        root_query="制定一周减脂计划",
        tasks=[
            {
                "id": "1",
                "name": "查询食材",
                "description": "查询高蛋白低热量食材",
                "dependencies": [],
                "tool_name": "nutrition.text2sql.query",
            },
            {
                "id": "2",
                "name": "生成食谱",
                "description": "生成一周食谱",
                "dependencies": ["1"],
                "tool_name": "nutrition.recipe.generate",
            },
        ],
        metadata={"source": "test"},
    )

    loaded = store.get_graph(graph.graph_id)

    assert loaded is not None
    assert loaded.session_id == session_id
    assert loaded.metadata["source"] == "test"
    assert len(loaded.tasks) == 2
    assert loaded.tasks[1].dependencies == ["1"]


def test_task_graph_store_updates_task_and_recovers_active_graph():
    store = TaskGraphStore()
    session_id = f"session-{uuid4()}"
    graph = store.create_graph(
        user_id="user-1",
        session_id=session_id,
        root_query="生成控糖食谱",
        tasks=[
            {
                "id": "1",
                "name": "生成食谱",
                "description": "生成控糖食谱",
                "dependencies": [],
                "tool_name": "nutrition.recipe.generate",
            }
        ],
    )

    store.update_graph_status(graph.graph_id, "running")
    store.update_task(
        graph.graph_id,
        "1",
        status="completed",
        result={"success": True, "name": "控糖午餐"},
    )

    recovered = store.load_active_graph(session_id=session_id, user_id="user-1")

    assert recovered is not None
    assert recovered.graph_id == graph.graph_id
    assert recovered.tasks[0].status == "completed"
    assert recovered.tasks[0].result["name"] == "控糖午餐"

    store.update_graph_status(graph.graph_id, "completed")
    assert store.load_active_graph(session_id=session_id, user_id="user-1") is None
