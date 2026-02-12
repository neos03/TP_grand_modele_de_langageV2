from dotenv import load_dotenv
from smolagents import ToolCallingAgent, LiteLLMModel, Tool, tool
from langfuse import get_client

load_dotenv()

MODEL_ID = "gemini/gemini-2.5-flash"


# -----------------------------------------------------------------------------
# TOOLS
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
    recipes = {
        "aperitif legumes": "Batonnets de legumes + sauce yaourt citron.",
        "salade quinoa": "Quinoa, tomates, concombre, herbes, huile d'olive.",
        "risotto champignons": "Riz rond, champignons, bouillon, parmesan optionnel.",
        "dessert fruits": "Salade de fruits frais de saison.",
    }
    key = dish_name.lower().strip()
    return recipes.get(key, f"Recette simple de {dish_name}: preparer avec ingredients frais et assaisonnement leger.")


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
        "quinoa": "Sans gluten, riche en proteines",
        "yaourt": "Allergene possible: lait",
        "champignons": "Faible calories, riche fibres",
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
            {"name": "Houmous maison", "price": 4.5, "category": "aperitif", "allergens": ["sesame"]},
            {"name": "Salade quinoa", "price": 8.0, "category": "entree", "allergens": []},
            {"name": "Soupe carotte", "price": 6.0, "category": "entree", "allergens": []},
            {"name": "Risotto champignons", "price": 12.0, "category": "plat", "allergens": ["lait"]},
            {"name": "Poulet riz", "price": 13.0, "category": "plat", "allergens": []},
            {"name": "Poisson legumes", "price": 14.0, "category": "plat", "allergens": ["poisson"]},
            {"name": "Dessert fruits", "price": 5.0, "category": "dessert", "allergens": []},
            {"name": "Mousse chocolat", "price": 5.5, "category": "dessert", "allergens": ["lait", "oeuf"]},
            {"name": "Sorbet citron", "price": 4.5, "category": "dessert", "allergens": []},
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


# -----------------------------------------------------------------------------
# MULTI-AGENT
# -----------------------------------------------------------------------------

def build_multi_agent_system():
    model = LiteLLMModel(model_id=MODEL_ID)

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
        description="Propose recettes et alternatives depuis le frigo.",
        max_steps=3,
    )

    budget_agent = ToolCallingAgent(
        tools=[calculate, MenuDatabaseTool()],
        model=model,
        name="budget_agent",
        description="Estime les couts et respecte le budget.",
        max_steps=3,
    )

    manager = ToolCallingAgent(
        tools=[],
        model=model,
        managed_agents=[nutritionist, chef_agent, budget_agent],
        max_steps=6,
    )

    return manager


def run_part6_demo():
    manager = build_multi_agent_system()

    query = (
        "Je recois 8 personnes samedi soir. Parmi eux : 2 vegetariens, "
        "1 intolerant au gluten, 1 allergique aux fruits a coque. "
        "Budget total : 120 euros. Je veux un aperitif, une entree, "
        "un plat principal et un dessert. Il faut que tout le monde puisse manger chaque service."
    )

    print("=" * 60)
    print("PARTIE 6 - MULTI AGENT")
    print("=" * 60)
    result = manager.run(query)
    print(result)


if __name__ == "__main__":
    run_part6_demo()
    get_client().flush()
