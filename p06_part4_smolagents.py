from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel, tool
from langfuse import observe, get_client, propagate_attributes
import os

load_dotenv()

model = LiteLLMModel(model_id="gemini/gemini-2.5-flash")
GROUP_TAG = os.getenv("GROUP_TAG", "Groupe_Pereira_Lassoued")


@tool
def check_fridge() -> str:
    """
    Retourne la liste des ingredients disponibles dans le frigo.
    """
    ingredients = [
        "oeufs",
        "tomates",
        "courgettes",
        "riz",
        "poulet",
        "yaourt nature",
        "fromage",
        "ail",
        "oignon",
        "huile d'olive",
    ]
    return ", ".join(ingredients)


@tool
def get_recipe(dish_name: str) -> str:
    """
    Retourne une recette detaillee pour un plat donne.

    Args:
        dish_name: Nom du plat.
    """
    recipes = {
        "omelette aux herbes": (
            "Ingredients: oeufs, herbes, sel, poivre, huile d'olive. "
            "Etapes: battre les oeufs, cuire 5 min a feu moyen."
        ),
        "riz au poulet": (
            "Ingredients: riz, poulet, oignon, ail, huile d'olive. "
            "Etapes: cuire le riz, faire revenir le poulet, melanger."
        ),
        "salade tomate yaourt": (
            "Ingredients: tomates, yaourt nature, ail, huile d'olive. "
            "Etapes: couper tomates, faire sauce yaourt-ail, assembler."
        ),
    }

    key = dish_name.lower().strip()
    return recipes.get(key, f"Recette non trouvee pour '{dish_name}'")


@tool
def check_dietary_info(ingredient: str) -> str:
    """
    Retourne les informations nutritionnelles et allergeniques d'un ingredient.

    Args:
        ingredient: Nom de l'ingredient.
    """
    info = {
        "oeufs": "Proteines elevees, allergene: oeuf",
        "fromage": "Riche en calcium, allergene: lait",
        "riz": "Glucides complexes, sans gluten",
        "poulet": "Proteines maigres, sans gluten",
        "yaourt nature": "Probiotiques, allergene: lait",
        "tomates": "Faible calories, riche en vitamines",
    }

    key = ingredient.lower().strip()
    return info.get(key, f"Pas d'info pour '{ingredient}'")


@observe(name="smolagents_part4")
def run_smolagents(question: str) -> str:
    with propagate_attributes(tags=[GROUP_TAG, "Partie 4"]):
        get_client().update_current_trace(
            metadata={
                "group": GROUP_TAG,
                "part": "Partie 4",
                "type": "smolagents",
                "model": "gemini/gemini-2.5-flash",
            }
        )

        agent = CodeAgent(
            tools=[check_fridge, get_recipe, check_dietary_info],
            model=model,
            max_steps=5,
        )

        result = agent.run(question)
        return str(result)


if __name__ == "__main__":
    print("=" * 60)
    print("PARTIE 4.3 - VERSION SMOLAGENTS")
    print("=" * 60)

    user_question = (
        "J'ai du riz, des tomates et des oeufs dans mon frigo. "
        "Propose 2 idees de plats, donne une recette detaillee pour le meilleur plat, "
        "et verifie les infos dietetiques des oeufs."
    )

    answer = run_smolagents(user_question)

    print("\\n--- REPONSE AGENT ---")
    print(answer)

    print("\\nComparaison rapide:")
    print("- Boucle manuelle: plus verbeux, on gere chaque iteration a la main.")
    print("- Smolagents: plus court, le framework gere la boucle et les appels outils.")

    get_client().flush()
