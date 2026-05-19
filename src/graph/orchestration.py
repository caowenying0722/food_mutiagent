"""Simple orchestration without LangGraph to avoid async event loop issues."""

from typing import Dict, Any, List, Optional

from src.agents.router import Router
from src.agents.planner import Planner
from src.agents.nutrition_analyzer import NutritionAnalyzerAgent
from src.agents.recipe_generator import RecipeGeneratorAgent
from src.tools.text2sql.analyzer import Text2SQLAnalyzer
from src.tools.text2sql.generator import Text2SQLGenerator
from src.tools.text2sql.executor import Text2SQLExecutor
from src.tools.rag.retriever import RAGRetriever


class SimpleOrchestrator:
    """Simple sync-based orchestrator."""

    def __init__(self):
        self.router = Router()
        self.planner = Planner()
        self.nutrition_analyzer = NutritionAnalyzerAgent()
        self.recipe_generator = RecipeGeneratorAgent()
        self.text2sql_analyzer = Text2SQLAnalyzer()
        self.text2sql_generator = Text2SQLGenerator()
        self.text2sql_executor = Text2SQLExecutor()
        self.rag_retriever = RAGRetriever()

    def run(self, query: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run the orchestration synchronously."""
        context = context or {}

        # Step 1: Route the query
        response = self.router.invoke(query, context)
        intent_type = response.data.get("intent_type", "complex") if response.success else "complex"

        if response.needs_human_input:
            return {
                "needs_human_input": True,
                "questions_for_human": response.questions_for_human,
                "context": context,
            }

        # Step 2: Process based on intent
        if intent_type == "chitchat":
            return self._handle_chitchat(query, context)
        elif intent_type == "simple":
            return self._handle_simple_query(query, context)
        else:
            return self._handle_complex_query(query, context)

    def _handle_chitchat(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle chitchat/conversational messages directly via LLM."""
        llm_response = self.nutrition_analyzer.invoke(query, context, force_conversational=True)
        if llm_response.success:
            return {
                "final_result": {"llm_analysis": llm_response.data},
                "context": context,
            }
        return {
            "error": llm_response.error or "LLM response failed",
            "context": context,
        }

    def _handle_simple_query(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle simple queries via Text2SQL, with RAG and LLM fallbacks."""
        try:
            # Tier 1: Try Text2SQL (only if query likely contains food entities)
            analysis = self.text2sql_analyzer.analyze(query)
            if analysis.entities:
                sql = self.text2sql_generator.generate(analysis, context)
                result = self.text2sql_executor.execute(sql, self_reflect=True, max_retries=3)

                if result.get("success") and result.get("rows"):
                    return {
                        "final_result": result,
                        "context": context,
                    }

            # Tier 2: Try RAG
            rag_result = self.rag_retriever.retrieve(query)
            if rag_result.get("success") and rag_result.get("results"):
                return {
                    "final_result": rag_result,
                    "context": context,
                }

            # Tier 3: LLM direct answer
            llm_response = self.nutrition_analyzer.invoke(query, context)
            if llm_response.success:
                return {
                    "final_result": {"llm_analysis": llm_response.data},
                    "context": context,
                }
            return {
                "error": llm_response.error or "LLM analysis failed",
                "context": context,
            }
        except Exception as e:
            return {
                "error": str(e),
                "context": context,
            }

    def _handle_complex_query(self, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle complex queries via Planner."""
        try:
            plan_response = self.planner.invoke(query, context)

            if plan_response.needs_human_input:
                return {
                    "needs_human_input": True,
                    "questions_for_human": plan_response.questions_for_human,
                    "context": context,
                }

            tasks = plan_response.data.get("tasks", [])
            results = {}

            for task in tasks:
                task_id = task["id"]
                agent_name = task.get("agent_name", "nutrition_analyzer")

                try:
                    if agent_name == "nutrition_analyzer":
                        result = self.nutrition_analyzer.invoke(task["description"], context)
                    elif agent_name == "recipe_generator":
                        result = self.recipe_generator.invoke(task["description"], context)
                    elif agent_name == "text2sql":
                        result = self._execute_text2sql(task["description"])
                    elif agent_name == "rag_engine":
                        result = self.rag_retriever.retrieve(task["description"])
                    else:
                        result = {"error": f"Unknown agent: {agent_name}"}

                    results[task_id] = result
                except Exception as e:
                    results[task_id] = {"error": str(e)}

            synthesized = self._synthesize_response(query, results)

            return {
                "final_result": {"task_results": results, "synthesized_response": synthesized},
                "context": context,
            }
        except Exception as e:
            return {
                "error": str(e),
                "context": context,
            }

    def _execute_text2sql(self, description: str) -> Dict[str, Any]:
        """Execute Text2SQL synchronously."""
        analysis = self.text2sql_analyzer.analyze(description)
        sql = self.text2sql_generator.generate(analysis)
        return self.text2sql_executor.execute(sql, self_reflect=True, max_retries=3)

    def _synthesize_response(self, query: str, task_results: Dict[str, Any]) -> str:
        """Synthesize individual task results into a coherent natural-language response."""
        # Build a summary of all task results
        result_summaries = []
        for task_id, result in task_results.items():
            if isinstance(result, dict):
                if result.get("error"):
                    result_summaries.append(f"任务{task_id}失败: {result['error']}")
                elif result.get("rows"):
                    names = [r.get("name", "?") for r in result.get("rows", [])[:5]]
                    cals = [str(r.get("calories", "?")) for r in result.get("rows", [])[:5]]
                    result_summaries.append(f"数据库查到: {', '.join(names)}, 热量分别为: {', '.join(cals)}kcal")
                elif result.get("results"):
                    texts = [r.get("text", "")[:150] for r in result.get("results", [])[:3]]
                    result_summaries.append(f"检索到: {' | '.join(texts)}")
            elif hasattr(result, "data") and result.data:
                d = result.data
                if "food_name" in d:
                    result_summaries.append(f"{d['food_name']}: {d.get('calories', 0)}kcal, 蛋白质{d.get('protein', 0)}g, 碳水{d.get('carbs', 0)}g, 脂肪{d.get('fat', 0)}g")
                elif "name" in d and "ingredients" in d:
                    ingrs = [i.get("name", "?") for i in d.get("ingredients", [])[:8]]
                    steps = d.get("steps", "")
                    result_summaries.append(f"食谱: {d['name']} ({d.get('meal_type', '')}), 食材: {', '.join(ingrs)}, 做法: {str(steps)[:200]}")
                elif "analysis" in d:
                    result_summaries.append(str(d["analysis"])[:300])
                else:
                    result_summaries.append(str(d)[:200])

        combined = "\n".join(result_summaries) if result_summaries else "无具体结果"

        prompt = f"""你是一个营养助手。用户的问题是："{query}"

以下是系统收集到的相关信息：
{combined}

请根据以上信息，用中文给用户一个自然、连贯、友好的回复。严格遵守：
- 不要用列表或编号列出"任务1、任务2"
- 像普通人对话一样组织内容
- 只引用上面"系统收集到的相关信息"中真实存在的数据，不要编造任何食谱名称、食物数据、卡路里数值或用户个人信息
- 如果某个信息在上面的数据中不存在，不要声称"系统里有"或"数据库显示"
- 如果信息不全，诚实告诉用户你需要更多信息，而不是编造填补
- 保持回复在500字以内"""
        try:
            response = self.nutrition_analyzer.llm.invoke(prompt)
            return response.content.strip()
        except Exception:
            return "抱歉，我无法综合这些信息。请尝试重新提问。"


_orchestrator = None

def create_graph() -> SimpleOrchestrator:
    """Create and return an orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = SimpleOrchestrator()
    return _orchestrator