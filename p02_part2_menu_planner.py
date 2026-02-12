from dotenv import load_dotenv
from openai import OpenAI
from langfuse import observe, get_client, propagate_attributes
import json
import os

load_dotenv()

# Compat .env: LANGFUSE_BASE_URL -> LANGFUSE_HOST
if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL")

GROUP_TAG = os.getenv("GROUP_TAG", "Groupe_Pereira_Lassoued")
MODEL_NAME = "gemini-2.5-flash"

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
langfuse = get_client()


@observe(name="plan_weekly_menu")
def plan_weekly_menu(constraints: str, part_tag: str = "Partie 2") -> dict:
    with propagate_attributes(tags=[GROUP_TAG, part_tag]):
        get_client().update_current_trace(
            metadata={
                "type": "weekly_menu",
                "constraints": constraints,
                "model": MODEL_NAME,
                "part": part_tag,
            }
        )

        try:
            plan = planning_step(constraints)

            step_results = []
            for index, step in enumerate(plan["steps"]):
                result = execution_step(step, index, constraints, step_results)
                step_results.append(result)

            final_menu = synthesis_step(constraints, step_results)

            return {
                "status": "success",
                "constraints": constraints,
                "plan": plan,
                "step_results": step_results,
                "final_menu": final_menu,
            }

        except Exception as e:
            get_client().update_current_span(
                level="ERROR",
                status_message=str(e),
            )
            return {
                "status": "error",
                "constraints": constraints,
                "error": str(e),
            }


@observe(name="planning", as_type="generation")
def planning_step(constraints: str, retry_count: int = 0) -> dict:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Decompose la demande en 3 a 5 etapes. "
                    "Reponds uniquement en JSON: "
                    '{"steps": ["...", "..."], "reasoning": "..."}'
                ),
            },
            {"role": "user", "content": constraints},
        ],
        temperature=0.3,
    )

    content = (response.choices[0].message.content or "").strip()
    content = content.replace("```json", "").replace("```", "").strip()

    try:
        plan = json.loads(content)
    except Exception as e:
        get_client().update_current_span(
            level="ERROR",
            status_message=f"JSON invalide dans planning_step: {e}",
        )

        # Retry max 1 fois
        if retry_count < 1:
            return planning_step(constraints, retry_count=retry_count + 1)

        raise

    if "steps" not in plan or not isinstance(plan["steps"], list) or len(plan["steps"]) == 0:
        raise ValueError("Le planning JSON ne contient pas une liste 'steps' valide")

    get_client().update_current_span(metadata={"num_steps": len(plan["steps"])})
    return plan


@observe(name="execution", as_type="generation")
def execution_step(step: str, step_index: int, constraints: str, previous_results: list) -> dict:
    get_client().update_current_span(
        metadata={
            "step_index": step_index + 1,
            "step": step,
        }
    )

    context = "\n".join([f"- {r['output']}" for r in previous_results])
    if context == "":
        context = "Aucun resultat precedent"

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Execute uniquement l'etape demandee, de facon concise.",
            },
            {
                "role": "user",
                "content": (
                    f"Contraintes: {constraints}\n"
                    f"Contexte:\n{context}\n\n"
                    f"Etape {step_index + 1}: {step}"
                ),
            },
        ],
        temperature=0.5,
    )

    return {
        "step_index": step_index + 1,
        "step": step,
        "output": response.choices[0].message.content,
    }


@observe(name="synthesis", as_type="generation")
def synthesis_step(constraints: str, step_results: list) -> str:
    all_results = "\n\n".join(
        [f"Etape {r['step_index']} ({r['step']}):\n{r['output']}" for r in step_results]
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Fais une synthese finale en menu de 7 jours "
                    "(dejeuner + diner), claire et coherente."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Contraintes: {constraints}\n\n"
                    f"Resultats intermediaires:\n{all_results}"
                ),
            },
        ],
        temperature=0.4,
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    user_constraints = (
        "Menu de la semaine pour 2 personnes, budget modere, "
        "sans fruits a coque, et avec 2 repas vegetariens minimum."
    )

    result = plan_weekly_menu(user_constraints)

    print("\n--- RESULTAT PARTIE 2 ---")
    print(result)

    if result["status"] == "success":
        print("\n--- MENU FINAL ---")
        print(result["final_menu"])
    else:
        print(f"Erreur: {result['error']}")

    langfuse.flush()
