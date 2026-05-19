"""Gradio web interface for Nutrition Assistant."""

from typing import List, Dict, Any, Tuple
import gradio as gr
from src.graph.orchestration import create_graph
from src.tools.memory.short_term import ShortTermMemory
from src.tools.memory.long_term import LongTermMemory
from src.database.connection import init_database


class NutritionAssistantApp:
    """Gradio-based web interface for the nutrition assistant."""

    def __init__(self):
        init_database()
        self.graph = create_graph()
        self.short_term_memory = ShortTermMemory()
        self.long_term_memory = LongTermMemory()
        self.user_id = "default"

    def process_message(self, message: str, history: List[dict]) -> Tuple[str, List[dict], str]:
        """Process a user message synchronously."""
        if not message or not message.strip():
            return "", history, ""

        self.short_term_memory.add(role="user", content=message)

        try:
            context = self._build_context_sync()
            result = self.graph.run(message, context)
            response = self._format_response(result)
            self.short_term_memory.add(role="assistant", content=response)

            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": response})

            # Auto-save long-term memory every few turns
            memory_status = ""
            if self.short_term_memory.count() % 6 == 0:
                memory_status = self._auto_save_memory()

            return "", history, memory_status

        except Exception as e:
            error_response = f"抱歉，处理您的请求时出现错误: {str(e)}"
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": error_response})
            return "", history, ""

    def _build_context_sync(self) -> Dict[str, Any]:
        """Build context synchronously, including both short-term and long-term memory."""
        context = {}
        context["conversation_history"] = self.short_term_memory.get_conversation_context()

        # Recall long-term memories relevant to the conversation
        try:
            memories = self.long_term_memory.recall("", top_k=10)
            if memories:
                profile_parts = []
                for m in memories:
                    profile_parts.append(f"- [{m.get('memory_type', '')}] {m.get('content', '')}")
                context["user_profile"] = "\n".join(profile_parts)
        except Exception:
            context["user_profile"] = ""

        return context

    def _format_response(self, result: Dict[str, Any]) -> str:
        """Format the result state into a readable response."""
        needs_human_input = result.get("needs_human_input", False)
        questions_for_human = result.get("questions_for_human", [])
        final_result = result.get("final_result")
        error = result.get("error")

        if needs_human_input and questions_for_human:
            questions = "\n".join([f"- {q}" for q in questions_for_human])
            return f"我需要更多信息来帮助您:\n{questions}"

        if final_result:
            if isinstance(final_result, dict):
                if "llm_analysis" in final_result:
                    return self._format_llm_analysis(final_result["llm_analysis"])
                if "rows" in final_result:
                    return self._format_database_results(final_result)
                if "task_results" in final_result:
                    synthesized = final_result.get("synthesized_response", "")
                    if synthesized:
                        return synthesized
                    return self._format_task_results(final_result)
                if "results" in final_result:
                    return self._format_rag_results(final_result)
            return str(final_result)

        if error:
            return f"错误: {error}"

        return "抱歉，我无法处理您的请求。"

    def _format_database_results(self, result: Dict[str, Any]) -> str:
        rows = result.get("rows", [])
        if not rows:
            return "没有找到相关结果。"
        formatted = ["📊 查询结果:\n"]
        for i, row in enumerate(rows[:5], 1):
            formatted.append(f"{i}. {row.get('name', 'N/A')}")
            formatted.append(f"   热量: {row.get('calories', 'N/A')} | 蛋白质: {row.get('protein', 'N/A')}g")
            formatted.append(f"   碳水: {row.get('carbs', 'N/A')}g | 脂肪: {row.get('fat', 'N/A')}g")
        return "\n".join(formatted)

    def _format_task_results(self, result: Dict[str, Any]) -> str:
        from src.agents.base import AgentResponse

        task_results = result.get("task_results", {})
        formatted: list = []
        for task_id, task_result in task_results.items():
            if isinstance(task_result, AgentResponse):
                if task_result.success and task_result.data:
                    formatted.append(f"✅ 任务{task_id}: {self._format_agent_data(task_result.data)}")
                elif task_result.error:
                    formatted.append(f"❌ 任务{task_id}: {task_result.error}")
                else:
                    formatted.append(f"✅ 任务{task_id}: 完成")
            elif isinstance(task_result, dict):
                if task_result.get("success"):
                    rows = task_result.get("rows", [])
                    results = task_result.get("results", [])
                    if rows:
                        names = ", ".join([r.get("name", "?") for r in rows[:5]])
                        formatted.append(f"✅ 任务{task_id}: 查到 {names}")
                    elif results:
                        texts = [r.get("text", "")[:60] for r in results[:3]]
                        formatted.append(f"✅ 任务{task_id}: 检索到相关内容")
                    else:
                        formatted.append(f"✅ 任务{task_id}: 完成")
                else:
                    formatted.append(f"❌ 任务{task_id}: {task_result.get('error', '失败')}")
            else:
                formatted.append(f"⚠ 任务{task_id}: {str(task_result)[:100]}")
        if not formatted:
            return "没有任务结果。"
        return "\n".join(formatted)

    def _format_agent_data(self, data: Dict[str, Any]) -> str:
        """Format agent response data concisely."""
        # Nutrition analysis data
        if "food_name" in data and "calories" in data:
            return f"{data.get('food_name', '?')} {data.get('calories', 0)}kcal, 蛋白质{data.get('protein', 0)}g"
        # Recipe data
        if "name" in data and "ingredients" in data:
            ingr_count = len(data.get("ingredients", []))
            return f"{data.get('name', '食谱')} ({ingr_count}种食材, {data.get('meal_type', '')})"
        # Fallback
        return str(data.get("analysis", ""))[:80] if "analysis" in data else "完成"

    def _format_rag_results(self, result: Dict[str, Any]) -> str:
        results = result.get("results", [])
        if not results:
            return "没有找到相关文档。"
        formatted = ["📄 检索结果:\n"]
        for i, r in enumerate(results[:3], 1):
            text = r.get("text", "")[:200]
            formatted.append(f"{i}. {text}...")
        return "\n\n".join(formatted)

    def _format_llm_analysis(self, data: Dict[str, Any]) -> str:
        """Format LLM nutritional analysis result."""
        analysis = data.get("analysis", "")

        # Conversational / non-food response
        if data.get("food_name") == "对话" or (data.get("calories", 0) == 0 and data.get("protein", 0) == 0 and data.get("carbs", 0) == 0):
            return analysis if analysis else "抱歉，我无法处理您的请求。"

        food_name = data.get("food_name", "未知食物")
        calories = data.get("calories", 0)
        protein = data.get("protein", 0)
        carbs = data.get("carbs", 0)
        fat = data.get("fat", 0)
        fiber = data.get("fiber", 0)

        lines = [
            f"**{food_name}** 营养成分 (每100g)",
            "",
            f"- 热量: {calories:.1f} kcal",
            f"- 蛋白质: {protein:.1f} g",
            f"- 碳水: {carbs:.1f} g",
            f"- 脂肪: {fat:.1f} g",
            f"- 膳食纤维: {fiber:.1f} g",
        ]
        if analysis:
            lines.extend(["", analysis])

        return "\n".join(lines)

    def clear_conversation(self) -> Tuple[List[dict], str]:
        self.short_term_memory.clear()
        return [{"role": "assistant", "content": ""}], ""

    def save_memory(self) -> str:
        try:
            summaries = self.long_term_memory.generate_summary(self.short_term_memory)
            if summaries:
                self.long_term_memory.store_summaries(summaries)
            return "记忆已保存"
        except Exception as e:
            return f"保存记忆时出错: {str(e)}"

    def _auto_save_memory(self) -> str:
        """Auto-save long-term memory silently (best-effort)."""
        try:
            summaries = self.long_term_memory.generate_summary(self.short_term_memory)
            if summaries:
                self.long_term_memory.store_summaries(summaries)
        except Exception:
            pass
        return ""


def create_gradio_app() -> gr.Blocks:
    app = NutritionAssistantApp()

    with gr.Blocks(title="膳食与营养助手") as demo:
        gr.Markdown("# 🍽️ 膳食与营养助手")
        gr.Markdown("您的智能营养规划助手，支持简单查询和复杂膳食计划")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="对话历史", height=500, show_label=False)
                msg_input = gr.Textbox(label="输入", placeholder="输入您的问题...", lines=3)
                with gr.Row():
                    submit_btn = gr.Button("发送", variant="primary")
                    clear_btn = gr.Button("清空对话")
                    save_btn = gr.Button("保存记忆")

            with gr.Column(scale=1):
                gr.Markdown("### 使用示例")
                gr.Markdown("""
                **简单查询:** "鸡胸肉的热量是多少？"
                **复杂任务:** "制定一周减脂计划"
                """)
                gr.Markdown("### 当前状态")
                memory_status = gr.Textbox(label="记忆状态", interactive=False, lines=2)

        submit_btn.click(app.process_message, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot, memory_status])
        msg_input.submit(app.process_message, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot, memory_status])
        clear_btn.click(app.clear_conversation, outputs=[chatbot, msg_input])
        save_btn.click(app.save_memory, outputs=[memory_status])

    return demo


if __name__ == "__main__":
    demo = create_gradio_app()
    demo.launch(server_name="0.0.0.0", server_port=7860, prevent_thread_lock=True)