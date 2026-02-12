from dotenv import load_dotenv
from openai import OpenAI
from langfuse import observe, get_client, Evaluation
from datetime import datetime
from p02_part2_menu_planner import plan_weekly_menu
import json
import os

load_dotenv()

# Compat .env: LANGFUSE_BASE_URL -> LANGFUSE_HOST
if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL")

MODEL_NAME = "gemini-2.5-flash"
DATASET_NAME = "chefbot-menu_Pereira_Lassoued"
GROUP_TAG = os.getenv("GROUP_TAG", "Groupe_Pereira_Lassoued")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


def create_dataset_if_needed():
    test_cases = [
        {
            "input": {"constraints": "Repas pour diabetique"},
            "expected_output": {
                "must_avoid": ["sucre", "soda", "pates blanches"],
                "must_include": ["legumes", "proteines"],
            },
        },
        {
            "input": {"constraints": "Menu sans gluten pour 3 personnes"},
            "expected_output": {
                "must_avoid": ["ble", "pain", "farine"],
                "must_include": ["riz", "legumes"],
            },
        },
        {
            "input": {"constraints": "Menu vegetarien budget etudiant"},
            "expected_output": {
                "must_avoid": ["boeuf", "poulet", "poisson"],
                "must_include": ["lentilles", "oeufs"],
            },
        },
        {
            "input": {"constraints": "Menu halal sans fruits a coque"},
            "expected_output": {
                "must_avoid": ["porc", "vin", "amandes", "noix"],
                "must_include": ["legumes"],
            },
        },
        {
            "input": {"constraints": "Menu pour 5 convives avec cuisine mediterraneenne"},
            "expected_output": {
                "must_avoid": ["friture lourde"],
                "must_include": ["huile d'olive", "poisson", "legumes"],
            },
        },
    ]

    try:
        dataset = get_client().get_dataset(DATASET_NAME)
        if len(dataset.items) >= 5:
            print(f"Dataset deja present: {DATASET_NAME} ({len(dataset.items)} items)")
            return
    except Exception:
        get_client().create_dataset(
            name=DATASET_NAME,
            description="Dataset d'evaluation ChefBot partie 3",
            metadata={"group": GROUP_TAG, "part": "Partie 3"},
        )

    for case in test_cases:
        get_client().create_dataset_item(
            dataset_name=DATASET_NAME,
            input=case["input"],
            expected_output=case["expected_output"],
        )

    print(f"Dataset cree: {DATASET_NAME} avec {len(test_cases)} cas")


def rule_evaluator(output: str, expected: dict) -> dict:
    text = (output or "").lower()

    must_avoid = [x.lower() for x in expected.get("must_avoid", [])]
    must_include = [x.lower() for x in expected.get("must_include", [])]

    found_forbidden = [x for x in must_avoid if x in text]
    found_required = [x for x in must_include if x in text]

    must_avoid_score = 1.0 if len(found_forbidden) == 0 else 0.0

    if len(must_include) == 0:
        must_include_score = 1.0
    else:
        must_include_score = len(found_required) / len(must_include)

    return {
        "must_avoid_score": must_avoid_score,
        "must_include_score": must_include_score,
    }


@observe(name="llm_judge", as_type="generation")
def llm_judge(question: str, output: str, expected: dict) -> dict:
    prompt = """Tu es un juge pour une reponse de menu.
Note de 0.0 a 1.0 ces 3 criteres:
- pertinence
- creativite
- praticite

Reponds UNIQUEMENT avec un JSON:
{
  "pertinence": 0.0,
  "creativite": 0.0,
  "praticite": 0.0,
  "comment": "..."
}"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Output: {output}\n\n"
                    f"Expected: {expected}"
                ),
            },
        ],
        temperature=0.1,
    )

    raw = (response.choices[0].message.content or "").strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(raw)
    except Exception:
        return {
            "pertinence": 0.0,
            "creativite": 0.0,
            "praticite": 0.0,
            "comment": "JSON invalide du juge",
        }


def run_experiment_part3():
    dataset = get_client().get_dataset(DATASET_NAME)

    def task(*, item) -> str:
        constraints = item.input["constraints"]
        result = plan_weekly_menu(constraints, part_tag="Partie 3")

        if result["status"] == "success":
            return result["final_menu"]
        return f"ERROR: {result['error']}"

    def evaluator_rules(**kwargs) -> list:
        output = kwargs.get("output", "")
        expected = kwargs.get("expected_output", {})

        scores = rule_evaluator(output, expected)

        return [
            Evaluation(name="must_avoid", value=scores["must_avoid_score"]),
            Evaluation(name="must_include", value=scores["must_include_score"]),
        ]

    def evaluator_llm(**kwargs) -> list:
        input_data = kwargs.get("input", {})
        output = kwargs.get("output", "")
        expected = kwargs.get("expected_output", {})

        scores = llm_judge(
            question=input_data.get("constraints", ""),
            output=output,
            expected=expected,
        )

        return [
            Evaluation(name="pertinence", value=float(scores.get("pertinence", 0.0))),
            Evaluation(name="creativite", value=float(scores.get("creativite", 0.0))),
            Evaluation(name="praticite", value=float(scores.get("praticite", 0.0))),
        ]

    results = get_client().run_experiment(
        name=f"chefbot-part3-{datetime.now().strftime('%H%M%S')}",
        data=dataset.items,
        task=task,
        evaluators=[evaluator_rules, evaluator_llm],
        description="Partie 3 - ChefBot evaluation",
        metadata={"model": MODEL_NAME, "group": GROUP_TAG},
    )

    print("Experience terminee. Voir Langfuse > Experiments")
    return results


if __name__ == "__main__":
    create_dataset_if_needed()
    run_experiment_part3()
    get_client().flush()
