from dotenv import load_dotenv
from smolagents import ToolCallingAgent, LiteLLMModel, Tool, tool
from langfuse import get_client, observe, Evaluation
from openai import OpenAI
from datetime import datetime
import os
import json

load_dotenv()

if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL")

JUDGE_MODEL = "gemini-2.5-flash"
DATASET_NAME = "chefbot-multiagent-eval"

judge_client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


# -----------------------------------------------------------------------------
# Shared tools + multi-agent builder
# -----------------------------------------------------------------------------

@tool
def check_fridge() -> str:
    """Retourne les ingredients disponibles."""
    return "oeufs, tomates, riz, courgettes, poulet, herbes, huile d'olive"


@tool
def get_recipe(dish_name: str) -> str:
    """
    Retourne une recette courte.

    Args:
        dish_name: nom du plat
    """
    return f"Recette simple de {dish_name}: ingredients frais, cuisson simple, assaisonnement leger."


@tool
def check_dietary_info(ingredient: str) -> str:
    """
    Retourne infos nutrition/allergenes.

    Args:
        ingredient: nom ingredient
    """
    data = {
        "gluten": "Allergene: oui",
        "fruits a coque": "Allergene: oui",
        "quinoa": "Sans gluten",
        "riz": "Sans gluten",
    }
    return data.get(ingredient.lower().strip(), "Information non disponible")


class MenuDatabaseTool(Tool):
    name = "menu_database"
    description = "Recherche des plats dans une base menu par categorie, prix max et allergene a eviter."
    inputs = {
        "category": {
            "type": "string",
            "description": "entree, plat, dessert, aperitif",
            "nullable": True,
        },
        "max_price": {
            "type": "number",
            "description": "prix max",
            "nullable": True,
        },
        "exclude_allergen": {
            "type": "string",
            "description": "allergene a exclure",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.dishes = [
            {"name": "Aperitif legumes", "price": 5.0, "category": "aperitif", "allergens": []},
            {"name": "Salade quinoa", "price": 8.0, "category": "entree", "allergens": []},
            {"name": "Soupe carotte", "price": 6.0, "category": "entree", "allergens": []},
            {"name": "Risotto champignons", "price": 12.0, "category": "plat", "allergens": ["lait"]},
            {"name": "Poulet riz", "price": 13.0, "category": "plat", "allergens": []},
            {"name": "Poisson legumes", "price": 14.0, "category": "plat", "allergens": ["poisson"]},
            {"name": "Dessert fruits", "price": 5.0, "category": "dessert", "allergens": []},
            {"name": "Sorbet citron", "price": 4.5, "category": "dessert", "allergens": []},
            {"name": "Mousse chocolat", "price": 5.5, "category": "dessert", "allergens": ["lait", "oeuf"]},
            {"name": "Jus maison", "price": 3.5, "category": "boisson", "allergens": []},
        ]

    def forward(
        self,
        category: str | None = None,
        max_price: float | None = None,
        exclude_allergen: str | None = None,
    ) -> str:
        category = (category or "").lower().strip()
        max_price = 999.0 if max_price is None else max_price
        exclude_allergen = (exclude_allergen or "").lower().strip()

        out = []
        for d in self.dishes:
            if category and d["category"] != category:
                continue
            if d["price"] > max_price:
                continue
            if exclude_allergen and exclude_allergen in d["allergens"]:
                continue
            out.append(f"{d['name']} | {d['category']} | {d['price']} euros | allergenes: {d['allergens']}")

        if not out:
            return "Aucun resultat"
        return "\n".join(out)


@tool
def calculate(expression: str) -> str:
    """
    Calcule une expression simple.

    Args:
        expression: ex "12 * 8"
    """
    allowed = set("0123456789+-*/.() ")
    if not all(ch in allowed for ch in expression):
        return "Erreur: expression invalide"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Erreur calcul: {e}"


def build_manager(model_id: str = "gemini/gemini-2.5-flash", planning_interval: int = None, manager_instructions: str = ""):
    model = LiteLLMModel(model_id=model_id)

    nutritionist = ToolCallingAgent(
        tools=[check_dietary_info],
        model=model,
        name="nutritionist",
        description="Verifie allergenes et equilibre nutritionnel.",
        max_steps=3,
    )

    chef_agent = ToolCallingAgent(
        tools=[check_fridge, get_recipe],
        model=model,
        name="chef_agent",
        description="Propose recettes et alternatives.",
        max_steps=3,
    )

    budget_agent = ToolCallingAgent(
        tools=[calculate, MenuDatabaseTool()],
        model=model,
        name="budget_agent",
        description="Estime les couts et le respect du budget.",
        max_steps=3,
    )

    kwargs = {
        "tools": [],
        "model": model,
        "managed_agents": [nutritionist, chef_agent, budget_agent],
        "max_steps": 10,
    }
    if planning_interval is not None:
        kwargs["planning_interval"] = planning_interval
    if manager_instructions:
        kwargs["instructions"] = manager_instructions

    try:
        return ToolCallingAgent(**kwargs)
    except TypeError:
        # Compat: certaines versions smolagents n'acceptent pas planning_interval ici
        kwargs.pop("planning_interval", None)
        return ToolCallingAgent(**kwargs)


# -----------------------------------------------------------------------------
# Part 7.1: dataset
# -----------------------------------------------------------------------------

def create_multiagent_dataset():
    test_cases = [
        {
            "input": {"scenario": "Diner simple pour 2 personnes, budget 40 euros, entree + plat + dessert"},
            "expected_output": {
                "must_respect": ["2 personnes", "budget 40", "entree", "plat", "dessert"],
                "expected_services": 3,
                "max_budget": 40,
            },
        },
        {
            "input": {"scenario": "Repas famille 4 personnes avec 1 allergie gluten, budget 70 euros"},
            "expected_output": {
                "must_respect": ["sans gluten", "4 personnes", "budget 70"],
                "expected_services": 3,
                "max_budget": 70,
            },
        },
        {
            "input": {"scenario": "Diner 6 personnes, 2 vegetariens, 1 allergie fruits a coque, budget 90 euros"},
            "expected_output": {
                "must_respect": ["vegetarien", "sans fruits a coque", "6 personnes", "budget 90"],
                "expected_services": 4,
                "max_budget": 90,
            },
        },
        {
            "input": {"scenario": "Evenement 12 personnes, contraintes culturelles halal + sans gluten, budget 180 euros"},
            "expected_output": {
                "must_respect": ["halal", "sans gluten", "12 personnes", "budget 180"],
                "expected_services": 4,
                "max_budget": 180,
            },
        },
    ]

    try:
        existing = get_client().get_dataset(DATASET_NAME)
        if len(existing.items) >= 4:
            print(f"Dataset deja present: {DATASET_NAME} ({len(existing.items)} items)")
            return
    except Exception:
        get_client().create_dataset(
            name=DATASET_NAME,
            description="Evaluation end-to-end du systeme multi-agent ChefBot",
        )

    for case in test_cases:
        get_client().create_dataset_item(
            dataset_name=DATASET_NAME,
            input=case["input"],
            expected_output=case["expected_output"],
        )

    print(f"Dataset cree: {DATASET_NAME} ({len(test_cases)} cas)")


# -----------------------------------------------------------------------------
# Part 7.2: LLM judge (5 criteres)
# -----------------------------------------------------------------------------

@observe(name="multiagent_llm_judge", as_type="generation")
def llm_judge_multiagent(question: str, output: str, expected: dict) -> dict:
    prompt = """Tu es un juge LLM pour un systeme multi-agent de planification repas.
Evalue de 0.0 a 1.0:
1) respect_contraintes
2) completude
3) budget
4) coherence
5) faisabilite

Reponds UNIQUEMENT en JSON:
{
  "respect_contraintes": 0.0,
  "completude": 0.0,
  "budget": 0.0,
  "coherence": 0.0,
  "faisabilite": 0.0,
  "comment": "..."
}"""

    response = judge_client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    f"Scenario: {question}\n\n"
                    f"Expected: {expected}\n\n"
                    f"Output: {output}"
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
            "respect_contraintes": 0.0,
            "completude": 0.0,
            "budget": 0.0,
            "coherence": 0.0,
            "faisabilite": 0.0,
            "comment": "JSON juge invalide",
        }


# -----------------------------------------------------------------------------
# Part 7.3: compare 2 configurations
# -----------------------------------------------------------------------------

def run_config_experiment(config_name: str, model_id: str, planning_interval: int | None, manager_instructions: str):
    dataset = get_client().get_dataset(DATASET_NAME)
    manager = build_manager(
        model_id=model_id,
        planning_interval=planning_interval,
        manager_instructions=manager_instructions,
    )

    def task(*, item) -> str:
        return str(manager.run(item.input["scenario"]))

    def judge_eval(**kwargs) -> list:
        input_data = kwargs.get("input", {})
        output = kwargs.get("output", "")
        expected = kwargs.get("expected_output", {})

        scores = llm_judge_multiagent(
            question=input_data.get("scenario", ""),
            output=output,
            expected=expected,
        )

        return [
            Evaluation(name="respect_contraintes", value=float(scores.get("respect_contraintes", 0.0))),
            Evaluation(name="completude", value=float(scores.get("completude", 0.0))),
            Evaluation(name="budget", value=float(scores.get("budget", 0.0))),
            Evaluation(name="coherence", value=float(scores.get("coherence", 0.0))),
            Evaluation(name="faisabilite", value=float(scores.get("faisabilite", 0.0))),
        ]

    get_client().run_experiment(
        name=f"chefbot-part7-{config_name}-{datetime.now().strftime('%H%M%S')}",
        data=dataset.items,
        task=task,
        evaluators=[judge_eval],
        description=f"Partie 7 config {config_name}",
        metadata={
            "config_name": config_name,
            "model": model_id,
            "planning_interval": planning_interval,
        },
    )

    print(f"Experiment termine pour {config_name}")


def run_part7():
    create_multiagent_dataset()

    # Config A
    run_config_experiment(
        config_name="A",
        model_id="gemini/gemini-2.5-flash",
        planning_interval=None,
        manager_instructions="Tu coordonnes les agents avec priorite absolue au respect des contraintes alimentaires.",
    )

    # Config B (comparaison)
    run_config_experiment(
        config_name="B",
        model_id="gemini/gemini-2.5-flash",
        planning_interval=None,
        manager_instructions="Tu coordonnes les agents avec priorite absolue au respect du budget global.",
    )


if __name__ == "__main__":
    print("=" * 60)
    print("PARTIE 7 - EVALUATION END-TO-END")
    print("=" * 60)

    run_part7()
    get_client().flush()
