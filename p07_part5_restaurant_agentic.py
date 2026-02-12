from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel, Tool, tool
from langfuse import get_client
import os
from datetime import datetime

load_dotenv()

MODEL_ID = "gemini/gemini-2.5-flash"


class MenuDatabaseTool(Tool):
    name = "menu_database"
    description = "Recherche des plats dans une base menu par categorie, prix max et allergene a eviter."
    inputs = {
        "category": {
            "type": "string",
            "description": "Categorie: entree, plat, dessert, boisson, ou vide",
            "nullable": True,
        },
        "max_price": {
            "type": "number",
            "description": "Prix max en euros",
            "nullable": True,
        },
        "exclude_allergen": {
            "type": "string",
            "description": "Allergene a exclure, ex: gluten, lait, fruits_a_coque",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        self.dishes = [
            {"name": "Salade provencale", "price": 7.5, "prep_time": 10, "allergens": [], "category": "entree", "vegetarian": True},
            {"name": "Soupe de legumes", "price": 6.0, "prep_time": 15, "allergens": [], "category": "entree", "vegetarian": True},
            {"name": "Poulet grille", "price": 13.5, "prep_time": 25, "allergens": [], "category": "plat", "vegetarian": False},
            {"name": "Riz safrane legumes", "price": 11.0, "prep_time": 20, "allergens": [], "category": "plat", "vegetarian": True},
            {"name": "Pates carbonara", "price": 12.0, "prep_time": 20, "allergens": ["gluten", "lait"], "category": "plat", "vegetarian": False},
            {"name": "Poisson du jour", "price": 14.5, "prep_time": 25, "allergens": ["poisson"], "category": "plat", "vegetarian": False},
            {"name": "Tarte pommes", "price": 5.5, "prep_time": 10, "allergens": ["gluten", "lait"], "category": "dessert", "vegetarian": True},
            {"name": "Fruits frais", "price": 4.0, "prep_time": 5, "allergens": [], "category": "dessert", "vegetarian": True},
            {"name": "Yaourt nature", "price": 3.5, "prep_time": 2, "allergens": ["lait"], "category": "dessert", "vegetarian": True},
            {"name": "Jus orange", "price": 3.0, "prep_time": 1, "allergens": [], "category": "boisson", "vegetarian": True},
            {"name": "Eau petillante", "price": 2.5, "prep_time": 1, "allergens": [], "category": "boisson", "vegetarian": True},
        ]

    def forward(
        self,
        category: str | None = None,
        max_price: float | None = None,
        exclude_allergen: str | None = None,
    ) -> str:
        category = (category or "").strip().lower()
        max_price = 100.0 if max_price is None else max_price
        exclude_allergen = (exclude_allergen or "").strip().lower()

        matches = []
        for dish in self.dishes:
            if category and dish["category"] != category:
                continue
            if dish["price"] > max_price:
                continue
            if exclude_allergen and exclude_allergen in dish["allergens"]:
                continue
            matches.append(dish)

        if len(matches) == 0:
            return "Aucun plat trouve avec ces criteres"

        lines = []
        for dish in matches:
            lines.append(
                f"{dish['name']} | {dish['category']} | {dish['price']} euros | {dish['prep_time']} min | allergenes: {dish['allergens']}"
            )
        return "\n".join(lines)


@tool
def calculate(expression: str) -> str:
    """
    Evalue une expression mathematique simple.

    Args:
        expression: Ex: "12.5 * 3 + 7"
    """
    allowed = set("0123456789+-*/.() ")
    if not all(ch in allowed for ch in expression):
        return "Erreur: expression invalide"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Erreur calcul: {e}"


def build_restaurant_agent(conversational: bool = False):
    model = LiteLLMModel(model_id=MODEL_ID)
    agent = CodeAgent(
        tools=[MenuDatabaseTool(), calculate],
        model=model,
        planning_interval=2,
        instructions=(
            "Tu es un serveur de restaurant. "
            "Propose des menus realistes, respecte les contraintes client, "
            "et calcule le total de facon explicite en euros."
        ),
        max_steps=8,
    )
    return agent


def run_part5_demo():
    agent = build_restaurant_agent()

    question = (
        "On est 3. Un vegetarien, un sans gluten, et moi je mange de tout. "
        "Budget max 60 euros pour le groupe. Proposez-nous un menu complet."
    )

    print("\n--- PARTIE 5.2 - Agent planificateur ---")
    answer = agent.run(question)
    print(answer)


def run_part5_conversation():
    agent = build_restaurant_agent(conversational=True)

    print("\n--- PARTIE 5.3 - Conversation 3 tours ---")

    turn1 = "On est 2, on veut des suggestions entree + plat." 
    res1 = agent.run(turn1)
    print(f"Tour 1:\n{res1}\n")

    turn2 = "Finalement on remplace un plat par une option sans gluten." 
    res2 = agent.run(turn2, reset=False)
    print(f"Tour 2:\n{res2}\n")

    turn3 = "Parfait, donne maintenant l'addition totale." 
    res3 = agent.run(turn3, reset=False)
    print(f"Tour 3:\n{res3}\n")

    run_file = f"/Users/wajdi/Code/Langfuse/run_part5_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(run_file, "w") as f:
        f.write("PARTIE 5 - TRACE TEXTE\n\n")
        f.write(f"Tour 1 question: {turn1}\n")
        f.write(f"Tour 1 reponse:\n{res1}\n\n")
        f.write(f"Tour 2 question: {turn2}\n")
        f.write(f"Tour 2 reponse:\n{res2}\n\n")
        f.write(f"Tour 3 question: {turn3}\n")
        f.write(f"Tour 3 reponse:\n{res3}\n")

    print(f"Trace texte sauvegardee: {run_file}")


if __name__ == "__main__":
    print("=" * 60)
    print("PARTIE 5 - LE RESTAURANT INTELLIGENT")
    print("=" * 60)

    run_part5_demo()
    run_part5_conversation()

    get_client().flush()
