from dotenv import load_dotenv
from openai import OpenAI
from langfuse import observe, get_client, propagate_attributes
import json
import os

load_dotenv()

# Compat .env: LANGFUSE_BASE_URL -> LANGFUSE_HOST
if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL")

MODEL_NAME = "gemini-2.5-flash"
GROUP_TAG = os.getenv("GROUP_TAG", "Groupe_Pereira_Lassoued")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)


# =============================================================================
# TOOLS DEFINITIONS (JSON schema)
# =============================================================================

tools = [
    {
        "type": "function",
        "function": {
            "name": "check_fridge",
            "description": "Retourne la liste des ingredients disponibles dans le frigo.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_recipe",
            "description": "Retourne une recette detaillee pour un plat donne.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dish_name": {
                        "type": "string",
                        "description": "Nom du plat, ex: omelette aux herbes",
                    }
                },
                "required": ["dish_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_dietary_info",
            "description": "Retourne les informations nutritionnelles et allergeniques d'un ingredient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ingredient": {
                        "type": "string",
                        "description": "Nom de l'ingredient, ex: oeuf",
                    }
                },
                "required": ["ingredient"],
            },
        },
    },
]


# =============================================================================
# TOOLS IMPLEMENTATIONS (simulees)
# =============================================================================

@observe()
def check_fridge() -> str:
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


@observe()
def get_recipe(dish_name: str) -> str:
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


@observe()
def check_dietary_info(ingredient: str) -> str:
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


TOOL_REGISTRY = {
    "check_fridge": check_fridge,
    "get_recipe": get_recipe,
    "check_dietary_info": check_dietary_info,
}


# =============================================================================
# MANUAL TOOL-CALLING LOOP
# =============================================================================

@observe(name="tool_calling_agent")
def tool_calling_agent(question: str) -> str:
    with propagate_attributes(tags=[GROUP_TAG, "Partie 4"]):
        get_client().update_current_trace(
            metadata={
                "group": GROUP_TAG,
                "part": "Partie 4",
                "type": "tool_calling_manual",
                "model": MODEL_NAME,
            }
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Tu es ChefBot. Utilise les outils quand c'est utile. "
                    "Si un outil est necessaire, appelle-le puis donne une reponse finale claire."
                ),
            },
            {"role": "user", "content": question},
        ]

        for i in range(5):
            print(f"\\n[Iteration {i + 1}]")

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.2,
            )

            message = response.choices[0].message

            # Si pas de tool call -> reponse finale
            if not message.tool_calls:
                return message.content

            messages.append(message)

            for tool_call in message.tool_calls:
                name = tool_call.function.name

                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except Exception:
                    args = {}

                print(f"Tool call: {name}({args})")

                func = TOOL_REGISTRY.get(name)
                if not func:
                    result = f"Erreur: outil inconnu '{name}'"
                else:
                    try:
                        result = func(**args)
                    except Exception as e:
                        result = f"Erreur pendant l'execution de {name}: {e}"

                print(f"Result: {result}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        return "Erreur: maximum 5 iterations atteint"


if __name__ == "__main__":
    print("=" * 60)
    print("PARTIE 4.2 - TOOL CALLING MANUEL")
    print("=" * 60)

    user_question = (
        "J'ai du riz, des tomates et des oeufs dans mon frigo. "
        "Propose 2 idees de plats, donne une recette detaillee pour le meilleur plat, "
        "et verifie les infos dietetiques des oeufs."
    )

    answer = tool_calling_agent(user_question)

    print("\\n--- REPONSE FINALE ---")
    print(answer)

    get_client().flush()
