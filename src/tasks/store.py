"""Persistent task graph storage."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import text

from src.database.connection import get_engine


ACTIVE_GRAPH_STATUSES = ("pending", "running", "blocked")


@dataclass(frozen=True)
class TaskRecord:
    """A task inside a persisted graph."""

    task_id: str
    name: str
    description: str
    dependencies: List[str] = field(default_factory=list)
    tool_name: Optional[str] = None
    agent_name: Optional[str] = None
    status: str = "pending"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class TaskGraph:
    """Persisted task graph plus its tasks."""

    graph_id: str
    user_id: str
    session_id: str
    root_query: str
    status: str
    metadata: Dict[str, Any]
    tasks: List[TaskRecord]


class TaskGraphStore:
    """Stores task graphs so long-running plans can resume across sessions."""

    def __init__(self):
        self.engine = get_engine()
        self.ensure_schema()

    def ensure_schema(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS task_graphs (
                        graph_id VARCHAR(100) PRIMARY KEY,
                        user_id VARCHAR(100) NOT NULL,
                        session_id VARCHAR(100) NOT NULL,
                        root_query TEXT NOT NULL,
                        status VARCHAR(30) NOT NULL,
                        metadata TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )
            )
            conn.execute(
                text(
                    """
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
                    )
                    """
                )
            )
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_task_graphs_session ON task_graphs(session_id, status)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_task_graph_tasks_graph ON task_graph_tasks(graph_id)"))
            conn.commit()

    def create_graph(
        self,
        *,
        user_id: str,
        session_id: str,
        root_query: str,
        tasks: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
        graph_id: Optional[str] = None,
    ) -> TaskGraph:
        graph_id = graph_id or str(uuid4())
        task_records = [self._task_from_payload(task) for task in tasks]
        with self.engine.connect() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO task_graphs (graph_id, user_id, session_id, root_query, status, metadata)
                    VALUES (:graph_id, :user_id, :session_id, :root_query, :status, :metadata)
                    """
                ),
                {
                    "graph_id": graph_id,
                    "user_id": user_id,
                    "session_id": session_id,
                    "root_query": root_query,
                    "status": "pending",
                    "metadata": self._json(metadata or {}),
                },
            )
            for task in task_records:
                conn.execute(
                    text(
                        """
                        INSERT INTO task_graph_tasks
                        (id, graph_id, task_id, name, description, dependencies, tool_name, agent_name, status, result, error)
                        VALUES (:id, :graph_id, :task_id, :name, :description, :dependencies, :tool_name, :agent_name, :status, :result, :error)
                        """
                    ),
                    self._task_params(graph_id, task),
                )
            conn.commit()
        return self.get_graph(graph_id) or TaskGraph(
            graph_id=graph_id,
            user_id=user_id,
            session_id=session_id,
            root_query=root_query,
            status="pending",
            metadata=metadata or {},
            tasks=task_records,
        )

    def get_graph(self, graph_id: str) -> Optional[TaskGraph]:
        with self.engine.connect() as conn:
            graph_row = conn.execute(
                text(
                    """
                    SELECT graph_id, user_id, session_id, root_query, status, metadata
                    FROM task_graphs
                    WHERE graph_id = :graph_id
                    """
                ),
                {"graph_id": graph_id},
            ).fetchone()
            if graph_row is None:
                return None
            task_rows = conn.execute(
                text(
                    """
                    SELECT task_id, name, description, dependencies, tool_name, agent_name, status, result, error
                    FROM task_graph_tasks
                    WHERE graph_id = :graph_id
                    ORDER BY created_at ASC
                    """
                ),
                {"graph_id": graph_id},
            ).fetchall()
        return self._graph_from_rows(graph_row._asdict(), [row._asdict() for row in task_rows])

    def load_active_graph(self, *, session_id: str, user_id: Optional[str] = None) -> Optional[TaskGraph]:
        params: Dict[str, Any] = {"session_id": session_id}
        user_clause = ""
        if user_id:
            params["user_id"] = user_id
            user_clause = "AND user_id = :user_id"

        with self.engine.connect() as conn:
            row = conn.execute(
                text(
                    f"""
                    SELECT graph_id
                    FROM task_graphs
                    WHERE session_id = :session_id
                      {user_clause}
                      AND status IN ('pending', 'running', 'blocked')
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT 1
                    """
                ),
                params,
            ).fetchone()
        if row is None:
            return None
        return self.get_graph(row._asdict()["graph_id"])

    def update_task(
        self,
        graph_id: str,
        task_id: str,
        *,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        with self.engine.connect() as conn:
            conn.execute(
                text(
                    """
                    UPDATE task_graph_tasks
                    SET status = :status,
                        result = :result,
                        error = :error,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE graph_id = :graph_id AND task_id = :task_id
                    """
                ),
                {
                    "graph_id": graph_id,
                    "task_id": task_id,
                    "status": status,
                    "result": self._json(result) if result is not None else None,
                    "error": error,
                },
            )
            conn.commit()

    def update_graph_status(self, graph_id: str, status: str) -> None:
        with self.engine.connect() as conn:
            conn.execute(
                text(
                    """
                    UPDATE task_graphs
                    SET status = :status, updated_at = CURRENT_TIMESTAMP
                    WHERE graph_id = :graph_id
                    """
                ),
                {"graph_id": graph_id, "status": status},
            )
            conn.commit()

    def _task_from_payload(self, payload: Dict[str, Any]) -> TaskRecord:
        return TaskRecord(
            task_id=str(payload.get("id", "")),
            name=str(payload.get("name", "")),
            description=str(payload.get("description", "")),
            dependencies=[str(item) for item in payload.get("dependencies", [])],
            tool_name=payload.get("tool_name"),
            agent_name=payload.get("agent_name"),
            status=str(payload.get("status", "pending")),
        )

    def _task_params(self, graph_id: str, task: TaskRecord) -> Dict[str, Any]:
        return {
            "id": f"{graph_id}:{task.task_id}",
            "graph_id": graph_id,
            "task_id": task.task_id,
            "name": task.name,
            "description": task.description,
            "dependencies": self._json(task.dependencies),
            "tool_name": task.tool_name,
            "agent_name": task.agent_name,
            "status": task.status,
            "result": self._json(task.result) if task.result is not None else None,
            "error": task.error,
        }

    def _graph_from_rows(self, graph: Dict[str, Any], tasks: List[Dict[str, Any]]) -> TaskGraph:
        return TaskGraph(
            graph_id=str(graph["graph_id"]),
            user_id=str(graph["user_id"]),
            session_id=str(graph["session_id"]),
            root_query=str(graph["root_query"]),
            status=str(graph["status"]),
            metadata=self._loads(graph.get("metadata"), {}),
            tasks=[
                TaskRecord(
                    task_id=str(row["task_id"]),
                    name=str(row["name"]),
                    description=str(row["description"]),
                    dependencies=self._loads(row.get("dependencies"), []),
                    tool_name=row.get("tool_name"),
                    agent_name=row.get("agent_name"),
                    status=str(row["status"]),
                    result=self._loads(row.get("result"), None),
                    error=row.get("error"),
                )
                for row in tasks
            ],
        )

    def _json(self, value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    def _loads(self, raw: Any, default: Any) -> Any:
        if not raw:
            return default
        try:
            return json.loads(raw)
        except Exception:
            return default
