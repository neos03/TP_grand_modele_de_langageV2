import os
from dotenv import load_dotenv
from openai import OpenAI
from langfuse import observe, get_client, propagate_attributes

load_dotenv()

# Compat: some setups use LANGFUSE_BASE_URL instead of LANGFUSE_HOST
if os.getenv("LANGFUSE_BASE_URL") and not os.getenv("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL", "")

GROUP_TAG = os.getenv("GROUP_TAG", "Groupe_Pereira_Lassoued")
MODEL_NAME = "gemini-2.5-flash"

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
langfuse = get_client()


@observe(name="ask_chef", as_type="generation")
def ask_chef(question: str, temperature: float = 0.7) -> str:
    with propagate_attributes(tags=[GROUP_TAG, "Partie 1"]):
        get_client().update_current_trace(
            metadata={
                "type": "chefbot_base_call",
                "season": "hiver",
                "temperature": temperature,
                "model": MODEL_NAME,
            }
        )

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Tu es ChefBot, un chef cuisinier francais specialise "
                        "en cuisine de saison. Tu proposes des idees simples, "
                        "realistes et bonnes."
                    ),
                },
                {"role": "user", "content": question},
            ],
            temperature=temperature,
        )

        return response.choices[0].message.content


if __name__ == "__main__":
    question = "Propose-moi un diner simple de saison pour 2 personnes."

    print("\\n--- Temperature 0.1 ---")
    print(ask_chef(question, temperature=0.1))

    print("\\n--- Temperature 0.7 ---")
    print(ask_chef(question, temperature=0.7))

    print("\\n--- Temperature 1.2 ---")
    print(ask_chef(question, temperature=1.2))

    # Observation rapide:
    # - 0.1: reponse plus stable et concise
    # - 0.7: bon compromis, un peu plus de variete
    # - 1.2: plus creatif, parfois moins precis

    langfuse.flush()
