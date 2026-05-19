"""Base classes for agents."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel
from src.config import CONFIG


class AgentResponse(BaseModel):
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    needs_human_input: bool = False
    questions_for_human: List[str] = []


class BaseAgent(ABC):
    """Base class for all agents."""

    def __init__(
        self,
        name: str,
        description: str,
        model_name: str = CONFIG.llm.model_name,
        temperature: float = CONFIG.llm.temperature,
    ):
        self.name = name
        self.description = description
        self.model_name = model_name
        self.temperature = temperature

    @abstractmethod
    def invoke(self, task: str, context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Invoke the agent with a task."""
        pass

    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent."""
        return f"You are {self.name}. {self.description}"