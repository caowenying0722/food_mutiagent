"""Build RAG document corpus from external nutrition data sources.

Downloads / processes data from:
  - food-material (1396 food introductions, 1696 nutrient profiles)
  - china-food-composition-data (75 category files with official China food data)

Usage: python scripts/build_rag_corpus.py
Output: data/rag_nutrition_docs.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_food_material_introductions(path: Path) -> list[dict]:
    """Load food_material.json and convert each food introduction into a RAG doc."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = []
    for item in data:
        name = (item.get("name") or "").strip()
        alias = (item.get("alias") or "").strip()
        introduction = (item.get("introduction") or "").strip()
        season = (item.get("season") or "").strip()
        effect = (item.get("effect") or "").strip()
        body_constitution = (item.get("body_constitution") or "").strip()
        small_class = (item.get("small_class") or "").strip()
        big_class = (item.get("big_class") or "").strip()

        if not name or not introduction:
            continue

        # Build a rich text chunk
        parts = [f"【{name}】"]
        if alias:
            parts.append(f"别名：{alias}")
        parts.append(introduction)
        if season:
            parts.append(f"季节：{season}")
        if effect:
            parts.append(f"功效：{effect}")
        if body_constitution:
            parts.append(f"体质建议：{body_constitution}")

        text = "。".join(parts) if not text_ends_with_period("".join(parts)) else "".join(parts)

        docs.append({
            "text": text,
            "metadata": {
                "name": name,
                "alias": alias,
                "season": season,
                "effect": effect,
                "body_constitution": body_constitution,
                "category": f"{big_class}/{small_class}" if big_class else small_class,
                "source": "food_material",
                "doc_type": "food_introduction",
            },
        })

    return docs


def load_food_material_nutrients(path: Path) -> list[dict]:
    """Load nutrient.json and convert each entry into a structured RAG doc."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    KNOWN_FIELDS = {
        "食物名称": "name",
        "食物类别": "category",
        "食部(%)": "edible_portion",
        "能量(千卡)": "energy_kcal",
        "蛋白质(克)": "protein_g",
        "脂肪(克)": "fat_g",
        "碳水化合物(克)": "carbs_g",
        "膳食纤维(克)": "fiber_g",
        "水分(克)": "water_g",
        "灰分(克)": "ash_g",
        "维生素A(μgRE)": "vitamin_a",
        "胡萝卜素(μg)": "carotene",
        "维生素B6(毫克)": "vitamin_b6",
        "维生素B12(μg)": "vitamin_b12",
        "维生素C(毫克)": "vitamin_c",
        "维生素E(毫克)": "vitamin_e",
        "硫胺素(毫克)": "thiamin",
        "核黄素(毫克)": "riboflavin",
        "烟酸(毫克)": "niacin",
        "磷(毫克)": "phosphorus",
        "钾(毫克)": "potassium",
        "钠(μg)": "sodium",
        "铁(毫克)": "iron",
        "钙(毫克)": "calcium",
        "铜(毫克)": "copper",
        "碘(μg)": "iodine",
        "叶酸(μg)": "folate",
        "锌(毫克)": "zinc",
        "镁(毫克)": "magnesium",
        "锰(毫克)": "manganese",
        "胆固醇(毫克)": "cholesterol",
    }

    docs = []
    for item in data:
        name = (item.get("食物名称") or "").strip()
        category = (item.get("食物类别") or "").strip()
        if not name:
            continue

        # Build human-readable nutrition summary
        lines = [f"【{name}】营养成分（每100g可食部）："]
        if category:
            lines.append(f"类别：{category}")

        # Core macronutrients
        energy = item.get("能量(千卡)", "")
        protein = item.get("蛋白质(克)", "")
        fat = item.get("脂肪(克)", "")
        carbs = item.get("碳水化合物(克)", "")
        fiber = item.get("膳食纤维(克)", "")

        macro_parts = []
        if energy:
            macro_parts.append(f"能量{energy}千卡")
        if protein:
            macro_parts.append(f"蛋白质{protein}g")
        if fat:
            macro_parts.append(f"脂肪{fat}g")
        if carbs:
            macro_parts.append(f"碳水化合物{carbs}g")
        if fiber:
            macro_parts.append(f"膳食纤维{fiber}g")
        if macro_parts:
            lines.append("，".join(macro_parts))

        # Key micronutrients
        micro_parts = []
        for field_label, field_key in [
            ("维生素A", "维生素A(μgRE)"),
            ("维生素C", "维生素C(毫克)"),
            ("维生素E", "维生素E(毫克)"),
            ("钙", "钙(毫克)"),
            ("铁", "铁(毫克)"),
            ("锌", "锌(毫克)"),
            ("钾", "钾(毫克)"),
            ("镁", "镁(毫克)"),
        ]:
            value = item.get(field_key, "")
            if value:
                micro_parts.append(f"{field_label}{value}")
        if micro_parts:
            lines.append("微量元素：" + "，".join(micro_parts))

        text = "。".join(lines)

        docs.append({
            "text": text,
            "metadata": {
                "name": name,
                "category": category,
                "source": "nutrient_db",
                "doc_type": "nutrition_data",
                # Store original fields for potential structured queries
                "energy_kcal": energy,
                "protein_g": protein,
                "fat_g": fat,
                "carbs_g": carbs,
                "fiber_g": fiber,
            },
        })

    return docs


def load_china_food_composition(path: Path) -> list[dict]:
    """Load china-food-composition-data category files into RAG docs."""
    docs = []
    for file_path in sorted(path.glob("*.json")):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Extract category name from filename: merged-畜肉类及其制品-猪.json → 畜肉类/猪
        stem = file_path.stem
        parts = stem.replace("merged-", "").split("-")
        category = "/".join(parts) if len(parts) > 1 else parts[0]

        for item in data:
            name = (item.get("foodName") or "").strip()
            if not name:
                continue

            lines = [f"【{name}】（{category}）每100g可食部："]
            energy = item.get("energyKCal", "")
            protein = item.get("protein", "")
            fat = item.get("fat", "")
            carbs = item.get("CHO", "")
            fiber = item.get("dietaryFiber", "")

            macro_parts = []
            if energy:
                macro_parts.append(f"能量{energy}千卡")
            if protein:
                macro_parts.append(f"蛋白质{protein}g")
            if fat:
                macro_parts.append(f"脂肪{fat}g")
            if carbs:
                macro_parts.append(f"碳水化合物{carbs}g")
            if fiber:
                macro_parts.append(f"膳食纤维{fiber}g")
            if macro_parts:
                lines.append("，".join(macro_parts))

            extra_parts = []
            for field_key, label in [
                ("Ca", "钙"), ("Fe", "铁"), ("Zn", "锌"),
                ("K", "钾"), ("Mg", "镁"), ("vitaminA", "维生素A"),
                ("vitaminC", "维生素C"), ("vitaminE", "维生素E"),
            ]:
                value = item.get(field_key, "")
                if value and value != "-":
                    extra_parts.append(f"{label}{value}")
            if extra_parts:
                lines.append("微量元素：" + "，".join(extra_parts))

            text = "。".join(lines)
            docs.append({
                "text": text,
                "metadata": {
                    "name": name,
                    "category": category,
                    "source": "china_food_composition",
                    "doc_type": "nutrition_data",
                    "food_code": item.get("foodCode", ""),
                },
            })

    return docs


def text_ends_with_period(text: str) -> bool:
    return text.rstrip().endswith(("。", ".", "！", "？", "?", "!"))


def build_corpus(
    food_material_path: Path,
    nutrient_path: Path,
    china_food_dir: Path,
    output_path: Path,
) -> int:
    """Build the complete RAG corpus from all available sources."""
    all_docs: list[dict] = []

    # Source 1: Food introductions (rich descriptions)
    if food_material_path.exists():
        intro_docs = load_food_material_introductions(food_material_path)
        all_docs.extend(intro_docs)
        print(f"  food_material introductions: {len(intro_docs)} docs")

    # Source 2: Nutrient profiles from food-material
    if nutrient_path.exists():
        nutrient_docs = load_food_material_nutrients(nutrient_path)
        all_docs.extend(nutrient_docs)
        print(f"  food_material nutrients:     {len(nutrient_docs)} docs")

    # Source 3: China Food Composition official data
    if china_food_dir.exists():
        china_docs = load_china_food_composition(china_food_dir)
        all_docs.extend(china_docs)
        print(f"  china food composition:      {len(china_docs)} docs")

    # Add general nutrition knowledge documents
    knowledge_docs = build_knowledge_base()
    all_docs.extend(knowledge_docs)
    print(f"  nutrition knowledge base:    {len(knowledge_docs)} docs")

    # Deduplicate by text content
    seen_texts: set[str] = set()
    unique_docs = []
    for doc in all_docs:
        text_key = doc["text"][:100]
        if text_key not in seen_texts:
            seen_texts.add(text_key)
            unique_docs.append(doc)

    deduped = len(all_docs) - len(unique_docs)
    if deduped:
        print(f"  deduplicated: {deduped} duplicate docs removed")

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(unique_docs, f, ensure_ascii=False, indent=2)

    return len(unique_docs)


def build_knowledge_base() -> list[dict]:
    """Create general nutrition knowledge docs for RAG."""
    knowledge_items = [
        {
            "title": "蛋白质的作用与来源",
            "text": (
                "蛋白质是人体必需的宏量营养素，由氨基酸组成，是构成肌肉、骨骼、皮肤、"
                "酶和激素的重要成分。每克蛋白质提供4千卡能量。优质蛋白来源包括：鸡胸肉（每100g含31g蛋白质，165千卡）、"
                "鸡蛋（每100g含13g蛋白质，155千卡）、三文鱼（每100g含20g蛋白质，208千卡）、"
                "豆腐（每100g含8g蛋白质，76千卡）、希腊酸奶（每100g含17g蛋白质，100千卡）。"
                "一般成年人每日蛋白质推荐摄入量为每公斤体重0.8-1.2g，减脂期建议1.2-1.6g，增肌期建议1.6-2.2g。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "蛋白质", "category": "宏量营养素"},
        },
        {
            "title": "碳水化合物的分类与选择",
            "text": (
                "碳水化合物是人体最主要的能量来源，每克提供4千卡能量。分为简单碳水（糖类）和复杂碳水（淀粉、膳食纤维）。"
                "优质碳水来源包括：燕麦（每100g含27g碳水，4g膳食纤维）、红薯（每100g含24g碳水，3.3g膳食纤维）、"
                "全麦面包（每100g含41g碳水，7g膳食纤维）、米饭（每100g含26g碳水）、藜麦（每100g含21g碳水）。"
                "减脂期间建议选择低GI碳水，如燕麦、红薯、糙米等；增肌期间可在训练前后补充快速碳水。"
                "膳食纤维每日推荐摄入量为25-30g，有助于促进肠道蠕动、增加饱腹感、控制血糖。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "碳水化合物", "category": "宏量营养素"},
        },
        {
            "title": "脂肪的分类与选择",
            "text": (
                "脂肪是重要的能量储备和细胞膜成分，每克提供9千卡能量。分为饱和脂肪、不饱和脂肪（单不饱和、多不饱和）"
                "和反式脂肪。优质脂肪来源包括：牛油果（每100g含15g健康脂肪，160千卡）、杏仁（每100g含14g脂肪，164千卡）、"
                "三文鱼（富含Omega-3不饱和脂肪酸）、橄榄油、亚麻籽。"
                "每日脂肪摄入应占总热量的20-35%，其中饱和脂肪不超过10%。减脂期每天脂肪摄入建议控制在30-50g。"
                "反式脂肪应尽量避免，常见于油炸食品、人造黄油和部分烘焙食品中。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "脂肪", "category": "宏量营养素"},
        },
        {
            "title": "减脂饮食原则",
            "text": (
                "减脂的核心是创造热量缺口，即摄入热量小于消耗热量。每日热量缺口建议控制在300-500千卡，"
                "不宜过大以防肌肉流失和代谢下降。减脂饮食应遵循以下原则：1）保证充足的蛋白质摄入（每公斤体重1.2-1.6g）"
                "以维持肌肉量；2）选择高膳食纤维食物（蔬菜、全谷物）增加饱腹感；"
                "3）控制精制碳水和添加糖的摄入；4）保证健康脂肪摄入（占总热量15-25%）；"
                "5）多喝水（每日2-3L）；6）规律进食，避免过度饥饿导致暴饮暴食。"
                "推荐食物：鸡胸肉、西兰花（每100g仅55千卡，高纤维）、燕麦、鸡蛋、绿叶蔬菜、低脂奶制品。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "减脂", "category": "饮食方案"},
        },
        {
            "title": "增肌饮食原则",
            "text": (
                "增肌需要热量盈余和充足的蛋白质摄入。每日热量盈余建议在300-500千卡。增肌饮食要点："
                "1）蛋白质摄入每公斤体重1.6-2.2g，分布在3-5餐中；2）碳水化合物摄入充足（占总热量45-60%），"
                "为训练提供能量；3）训练后30-60分钟内补充蛋白质+碳水（如乳清蛋白+香蕉）；"
                "4）保证每日3-4L水分摄入；5）补充足够的微量元素（锌、镁、维生素D）支持睾酮分泌。"
                "推荐食物：鸡胸肉、三文鱼、牛肉、鸡蛋、牛奶、燕麦、红薯、香蕉、西兰花、杏仁。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "增肌", "category": "饮食方案"},
        },
        {
            "title": "中国居民膳食指南核心推荐",
            "text": (
                "《中国居民膳食指南（2022）》核心推荐：1）食物多样，谷类为主，每天摄入12种以上食物，每周25种以上；"
                "2）吃动平衡，健康体重，每周至少5天中等强度运动，累计150分钟以上；"
                "3）多吃蔬果、奶类、大豆，每天摄入蔬菜300-500g，水果200-350g；"
                "4）适量吃鱼、禽、蛋、瘦肉，每周吃鱼280-525g，畜禽肉280-525g，蛋类280-350g；"
                "5）少盐少油，控糖限酒，每天食盐不超过5g，烹调油25-30g，添加糖不超过50g（最好25g以下）；"
                "6）足量饮水，每日1500-1700ml。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "膳食指南", "category": "指南标准"},
        },
        {
            "title": "常见维生素缺乏与食物补充",
            "text": (
                "维生素是维持正常生理功能必需的微量营养素。常见缺乏与食物来源："
                "维生素A（缺乏导致夜盲症）：胡萝卜、西兰花、猪肝；"
                "维生素B族（缺乏导致疲劳、口腔溃疡）：全谷物、瘦肉、蛋类、豆类；"
                "维生素C（缺乏导致坏血病、免疫力下降）：番茄（每100g含2.6mg）、柑橘类、猕猴桃；"
                "维生素D（缺乏导致钙吸收不良）：蛋黄、三文鱼、牛奶（强化）；"
                "维生素E（抗氧化）：杏仁（每100g含维生素E）、牛油果、植物油。"
                "一般情况下通过均衡饮食即可满足维生素需求，不必盲目补充维生素制剂。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "维生素", "category": "微量营养素"},
        },
        {
            "title": "矿物质与电解质平衡",
            "text": (
                "关键矿物质的作用与来源：钙（骨骼健康、肌肉收缩）——牛奶（每100g含3.2g蛋白质，钙含量高）、"
                "豆腐、绿叶蔬菜；铁（血红蛋白、携氧）——红肉、菠菜（每100g含2.9g蛋白质，铁含量高）、动物肝脏；"
                "锌（免疫、伤口愈合）——牡蛎、牛肉、南瓜籽；钾（血压调节）——香蕉（每100g含钾）、土豆、菠菜；"
                "镁（能量代谢、肌肉放松）——杏仁、菠菜、全谷物；钠（体液平衡）——食盐，每日不超过5g。"
                "运动出汗会导致电解质流失，长时间运动后应注意补充含电解质的饮品。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "矿物质", "category": "微量营养素"},
        },
        {
            "title": "食物GI值与血糖管理",
            "text": (
                "升糖指数（GI）衡量食物引起血糖升高的速度和程度。GI≤55为低GI食物，56-69为中GI食物，≥70为高GI食物。"
                "低GI食物举例：燕麦（GI约55）、苹果（GI约36）、红薯（GI约54）、全麦面包、豆类、大部分蔬菜。"
                "高GI食物举例：白面包（GI约75）、白米饭（GI约73）、西瓜（GI约72）、土豆泥（GI约87）。"
                "搭配蛋白质、脂肪和膳食纤维可以降低一餐的整体GI值。减脂和控糖人群建议优先选择低GI食物，"
                "有助于控制血糖波动、延长饱腹感、减少脂肪储存。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "GI值", "category": "营养概念"},
        },
        {
            "title": "减脂期一日参考食谱",
            "text": (
                "减脂期一日参考食谱（约1500千卡）：早餐（7:00-8:00）——燕麦50g+牛奶200ml+水煮蛋1个；"
                "上午加餐（10:00）——苹果1个；午餐（12:00-13:00）——鸡胸肉150g+西兰花200g+杂粮饭100g；"
                "下午加餐（15:30）——希腊酸奶100g+杏仁10g；晚餐（18:00-19:00）——三文鱼120g+清炒菠菜200g"
                "+红薯100g。本食谱提供约蛋白质110g、碳水150g、脂肪45g、膳食纤维25g。"
                "可根据个人口味替换同类食材，保持总热量和三大宏量营养素比例不变。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "减脂食谱", "category": "食谱示例"},
        },
        {
            "title": "健康零食选择指南",
            "text": (
                "健康零食选择原则：每份热量控制在100-200千卡，高蛋白或高纤维以增加饱腹感，低添加糖。"
                "推荐零食：希腊酸奶（每100g约100千卡，17g蛋白质）、一小把杏仁约15g（约100千卡，富含健康脂肪和蛋白质）、"
                "苹果（每100g约52千卡，高纤维）、水煮蛋（每个约78千卡，6.5g蛋白质）、"
                "胡萝卜条配鹰嘴豆泥、一小碗毛豆。应避免的零食：薯片、饼干、含糖饮料、糖果、奶油糕点。"
                "建议每天安排1-2次健康加餐，可有效避免正餐过度饥饿导致的暴饮暴食。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "零食", "category": "饮食建议"},
        },
        {
            "title": "外出就餐的营养策略",
            "text": (
                "外出就餐时保持健康饮食的策略：1）优先选择蒸、煮、烤、炖的烹饪方式，避免油炸；"
                "2）要求酱汁单独盛放，可自行控制用量；3）先吃蔬菜和蛋白质，最后吃主食；"
                "4）主菜优先选择瘦肉、鱼类、豆腐等低脂蛋白质来源；5）用开水涮掉多余的油脂和盐分；"
                "6）避免含糖饮料，选择白水或无糖茶；7）控制份量——一半蔬菜、四分之一蛋白质、四分之一主食。"
                "火锅可选择清汤锅底，多涮蔬菜和瘦肉，蘸料少油。麻辣烫可选择清汤，多加蔬菜和豆制品。"
            ),
            "metadata": {"doc_type": "nutrition_knowledge", "topic": "外出就餐", "category": "饮食建议"},
        },
    ]

    docs = []
    for item in knowledge_items:
        docs.append({
            "text": f"【{item['title']}】{item['text']}",
            "metadata": item["metadata"],
        })
    return docs


def main():
    # Paths to source data
    tmp = Path("C:/Users/caowenying/AppData/Local/Temp")
    food_material_path = tmp / "food-material/json/food_material.json"
    nutrient_path = tmp / "food-material/json/nutrient.json"
    china_food_dir = tmp / "china-food-composition-data/json_data"

    output_path = PROJECT_ROOT / "data" / "rag_nutrition_docs.json"

    print("Building RAG corpus...")
    print(f"  food_material.json:  {food_material_path.exists() and 'FOUND' or 'MISSING'}")
    print(f"  nutrient.json:       {nutrient_path.exists() and 'FOUND' or 'MISSING'}")
    print(f"  china food data:     {china_food_dir.exists() and 'FOUND' or 'MISSING'}")

    total = build_corpus(food_material_path, nutrient_path, china_food_dir, output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nDone! {total} documents written to {output_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
