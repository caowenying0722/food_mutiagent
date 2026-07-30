"""Mock LLM backend used when no external API key is configured."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator

from src.database.connection import SAMPLE_FOODS
from src.utils import estimate_token_count

FOOD_INDEX = {food[0]: food for food in SAMPLE_FOODS}


@dataclass
class MockMessage:
    content: str
    usage_metadata: dict[str, int] = field(default_factory=dict)
    response_metadata: dict[str, object] = field(default_factory=dict)


def _chunk_text(text: str, chunk_size: int = 16) -> Iterator[MockMessage]:
    for start in range(0, len(text), chunk_size):
        chunk = text[start:start + chunk_size]
        yield MockMessage(content=chunk)


class MockChatModel:
    def __init__(self, streaming: bool = False):
        self.streaming = streaming

    def invoke(self, prompt: str) -> MockMessage:
        content = self._build_response(prompt)
        return MockMessage(
            content=content,
            usage_metadata={
                "input_tokens": estimate_token_count(prompt),
                "output_tokens": estimate_token_count(content),
                "total_tokens": estimate_token_count(prompt) + estimate_token_count(content),
            },
        )

    async def ainvoke(self, prompt: str) -> MockMessage:
        return self.invoke(prompt)

    def stream(self, prompt: str):
        content = self._build_response(prompt)
        return _chunk_text(content)

    async def astream(self, prompt: str):
        for chunk in self.stream(prompt):
            yield chunk

    def _build_response(self, prompt: str) -> str:
        if "intent_type" in prompt and "missing_params" in prompt and "用户当前查询" in prompt:
            return self._route(prompt)
        if "将以下营养任务分解为子任务" in prompt:
            return self._plan(prompt)
        if "提取SQL查询所需的组件" in prompt:
            return self._analyze_sql(prompt)
        if "基于分析结果生成SQLite查询" in prompt:
            return self._generate_sql(prompt)
        if "分析用户查询中提到的食物的营养成分" in prompt:
            return self._analyze_food(prompt)
        if "你是一个营养助手，但你也是一个友好的对话伙伴" in prompt:
            return self._conversation(prompt)
        if "请回答用户的通用营养建议问题" in prompt:
            return self._guidance(prompt)
        if "根据以下约束条件生成一份食谱" in prompt:
            return self._recipe(prompt)
        if "分析以下对话，提取用户的一切有价值信息" in prompt:
            return self._memory_summary(prompt)
        if "以下是系统收集到的相关信息" in prompt and "自然、连贯、友好的回复" in prompt:
            return self._synthesize(prompt)
        if "test connectivity" in prompt.lower():
            return "pong"
        return "好的，我明白了。"

    def _extract_query(self, prompt: str, marker: str) -> str:
        match = re.search(rf"{marker}\s*[:：]\s*(.+)", prompt)
        if match:
            return match.group(1).strip().strip('"')
        return ""

    def _route(self, prompt: str) -> str:
        query = self._extract_query(prompt, "用户当前查询")
        lowered = query.lower()
        if any(keyword in query for keyword in ("你好", "谢谢", "再见", "我叫", "天气", "我叫什么", "刚刚问了什么", "刚才问了什么", "目标是什么")):
            intent = "chitchat"
            confidence = 0.95
            missing = []
        elif any(keyword in query for keyword in ("通用", "基本原则", "原则", "注意事项", "科普")) and any(
            topic in query for topic in ("减脂", "减肥", "饮食", "营养", "增肌", "控糖")
        ):
            intent = "guidance"
            confidence = 0.95
            missing = []
        elif any(keyword in query for keyword in ("计划", "食谱", "一周", "菜单", "安排")):
            intent = "complex"
            confidence = 0.92
            missing = ["目标热量或饮食偏好"] if "菜单" in query and "减脂" not in query and "增肌" not in query else []
        else:
            intent = "simple"
            confidence = 0.9
            missing = []
        return json.dumps(
            {
                "intent_type": intent,
                "confidence": confidence,
                "missing_params": missing,
                "reasoning": f"根据关键词将“{query}”归类为{intent}",
            },
            ensure_ascii=False,
        )

    def _plan(self, prompt: str) -> str:
        query = self._extract_query(prompt, "任务")
        tasks = [
            {
                "id": "1",
                "name": "分析需求",
                "description": f"分析“{query}”涉及的营养目标和约束",
                "dependencies": [],
                "agent_name": "nutrition_analyzer",
            },
            {
                "id": "2",
                "name": "查询食材数据",
                "description": query,
                "dependencies": [],
                "agent_name": "text2sql",
            },
            {
                "id": "3",
                "name": "生成食谱建议",
                "description": f"基于前面的信息，为“{query}”生成建议",
                "dependencies": ["1", "2"],
                "agent_name": "recipe_generator",
            },
        ]
        return json.dumps(
            {
                "tasks": tasks,
                "reasoning": "先分析需求，再查询结构化数据，最后生成建议。",
                "is_complete": True,
            },
            ensure_ascii=False,
        )

    def _analyze_sql(self, prompt: str) -> str:
        query = self._extract_query(prompt, "问题")
        entities = [food for food in FOOD_INDEX if food in query]
        filters: dict[str, object] = {}
        protein_gt = re.search(r"蛋白质.*?(高于|超过|大于)\s*(\d+)", query)
        if protein_gt:
            filters["protein_gt"] = int(protein_gt.group(2))
        calories_lt = re.search(r"热量.*?(低于|少于|小于)\s*(\d+)", query)
        if calories_lt:
            filters["calories_lt"] = int(calories_lt.group(2))
        return json.dumps(
            {
                "entities": entities,
                "filters": filters,
                "aggregations": [],
                "order_by": ["protein DESC"] if "蛋白质" in query else [],
                "limit": 10,
                "reasoning": "已提取食物实体和营养过滤条件。",
            },
            ensure_ascii=False,
        )

    def _generate_sql(self, prompt: str) -> str:
        entities_match = re.search(r"entities:\s*\[(.*?)\]", prompt, re.DOTALL)
        entity = ""
        if entities_match:
            candidate = entities_match.group(1).replace("'", "").replace('"', "").strip()
            entity = candidate.split(",")[0].strip() if candidate else ""
        filters = []
        protein_gt = re.search(r"'?protein_gt'?:\s*(\d+)", prompt)
        if protein_gt:
            filters.append(f"protein > {protein_gt.group(1)}")
        calories_lt = re.search(r"'?calories_lt'?:\s*(\d+)", prompt)
        if calories_lt:
            filters.append(f"calories < {calories_lt.group(1)}")
        if entity:
            filters.append(f"name LIKE '%{entity}%'")
        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""
        return (
            "SELECT name, calories, protein, carbs, fat, fiber "
            f"FROM foods {where_clause} LIMIT 10"
        ).strip()

    def _analyze_food(self, prompt: str) -> str:
        query = self._extract_query(prompt, "查询")
        for name, calories, protein, carbs, fat, fiber, *_rest in SAMPLE_FOODS:
            if name in query:
                return json.dumps(
                    {
                        "food_name": name,
                        "calories": calories,
                        "protein": protein,
                        "carbs": carbs,
                        "fat": fat,
                        "fiber": fiber,
                        "analysis": f"{name}是常见的营养食材，适合结合整体饮食目标安排摄入。",
                    },
                    ensure_ascii=False,
                )
        return json.dumps(
            {
                "food_name": "对话",
                "calories": 0,
                "protein": 0,
                "carbs": 0,
                "fat": 0,
                "fiber": 0,
                "analysis": "未识别到明确食物，请转入对话回复。",
            },
            ensure_ascii=False,
        )

    def _conversation(self, prompt: str) -> str:
        query = self._extract_query(prompt, "用户刚才说")
        history_match = re.search(r"之前的对话:\n(.*?)\n\n", prompt, re.DOTALL)
        history = history_match.group(1) if history_match else ""
        name_match = self._extract_name_match(history)
        goal_match = re.search(r"(?:目标是|当前目标是|我的目标是)(减脂|减肥|减重|增肌|控糖|低碳|高蛋白)", history + "\n" + query)
        if "我叫什么" in query or "我的名字" in query:
            if name_match:
                return f"你之前说你叫{name_match.group(1)}，我记得呢。"
            return "你还没有告诉我名字呢。"
        if "目标是什么" in query:
            if goal_match:
                return f"你的当前目标是{goal_match.group(1)}。"
            return "我还没有记录到你的明确目标。"
        if "我刚刚问了什么" in query:
            lines = [line for line in history.splitlines() if line.startswith("用户:")]
            if lines:
                return f"你刚才问的是：{lines[-1].replace('用户:', '').strip()}"
            return "我们刚开始聊天，还没有上一句问题。"
        if name_match and "我叫" in query:
            return f"{name_match.group(1)}你好，很高兴认识你。"
        if "天气" in query:
            return "听起来你现在心情不错，天气好的时候出去走走也挺好。"
        return "好的，我在这儿，继续和我说说吧。"

    def _extract_name_match(self, history: str):
        for match in re.finditer(r"(?:我的名字叫|我名字叫|名字叫|我叫)\s*([^\s，。！？!?,]+)", history):
            candidate = match.group(1)
            if candidate not in {"什么", "什么名字", "啥", "谁"}:
                return match
        return None

    def _guidance(self, prompt: str) -> str:
        query = self._extract_query(prompt, "用户问题")
        if "减脂" in query or "减肥" in query or "减重" in query:
            return (
                "可以，通用的减脂基本原则可以先抓这几条：\n"
                "1. 保持温和热量缺口，不要靠极端节食硬扛。\n"
                "2. 每餐安排优质蛋白质，比如蛋、奶、鱼虾、鸡胸肉、豆制品。\n"
                "3. 多吃蔬菜和高纤维食物，提高饱腹感，也让饮食更稳定。\n"
                "4. 主食选粗细搭配，控制总量，少喝含糖饮料和高热量零食。\n"
                "5. 配合规律睡眠和日常活动，体重变化看一到两周趋势。"
            )
        return "可以，先保证饮食结构稳定、蛋白质充足、蔬菜足量，并根据目标调整总热量。"

    def _recipe(self, prompt: str = "") -> str:
        if any(keyword in prompt for keyword in ("不吃米饭", "不想吃米饭", "不喜欢米饭", "不要米饭", "避免米饭")):
            return json.dumps(
                {
                    "name": "红薯鸡胸肉能量碗",
                    "description": "用红薯替代米饭，适合不想吃米饭但仍需要稳定主食的减脂主餐。",
                    "ingredients": [
                        {"name": "鸡胸肉", "quantity": "150", "unit": "g"},
                        {"name": "西兰花", "quantity": "120", "unit": "g"},
                        {"name": "红薯", "quantity": "120", "unit": "g"},
                    ],
                    "instructions": [
                        "鸡胸肉切块，加少量黑胡椒腌制。",
                        "西兰花焯水后备用。",
                        "红薯蒸熟后与鸡胸肉和西兰花搭配。"
                    ],
                    "nutritional_info": {
                        "calories": 420,
                        "protein": 39,
                        "carbs": 36,
                        "fat": 10,
                        "fiber": 6,
                    },
                    "meal_type": "午餐",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "name": "高蛋白菜花鸡胸肉碗",
                "description": "一份适合减脂期的高蛋白主餐。",
                "ingredients": [
                    {"name": "鸡胸肉", "quantity": "150", "unit": "g"},
                    {"name": "西兰花", "quantity": "120", "unit": "g"},
                    {"name": "米饭", "quantity": "100", "unit": "g"},
                ],
                "instructions": [
                    "鸡胸肉切块，加少量黑胡椒腌制。",
                    "西兰花焯水后备用。",
                    "鸡胸肉煎熟，与米饭和西兰花装盘。"
                ],
                "nutritional_info": {
                    "calories": 430,
                    "protein": 39,
                    "carbs": 34,
                    "fat": 11,
                    "fiber": 5,
                },
                "meal_type": "午餐",
            },
            ensure_ascii=False,
        )

    def _memory_summary(self, prompt: str) -> str:
        conversation = self._extract_query(prompt, "对话内容")
        summaries = []
        name_match = re.search(r"我叫([^\s，。！？!?,]+)", conversation)
        goal_match = re.search(r"(减脂|增肌|控糖|低碳)", conversation)
        if name_match:
            summaries.append(
                {
                    "user_id": "default",
                    "preference_type": "personal",
                    "content": f"用户名字是{name_match.group(1)}",
                    "confidence": 0.95,
                    "extracted_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        if goal_match:
            summaries.append(
                {
                    "user_id": "default",
                    "preference_type": "goal",
                    "content": f"用户当前目标是{goal_match.group(1)}",
                    "confidence": 0.9,
                    "extracted_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        return json.dumps(summaries, ensure_ascii=False)

    def _synthesize(self, prompt: str) -> str:
        query = self._extract_query(prompt, "用户的问题是")
        info_match = re.search(r"以下是系统收集到的相关信息：\n(.*?)\n\n请根据以上信息", prompt, re.DOTALL)
        info = info_match.group(1).strip() if info_match else ""
        if not info or info == "无具体结果":
            return f"关于“{query}”，我目前拿到的信息还不够完整，你可以再补充一下目标或限制。"
        return f"关于“{query}”，我已经整理到这些信息：{info}。如果你愿意，我可以继续把它细化成更具体的饮食建议。"
