from p02_part2_menu_planner import plan_weekly_menu, langfuse


if __name__ == "__main__":
    constraints = "Menu de semaine pour 2, sans gluten, budget etudiant"

    result = plan_weekly_menu(constraints)

    print("\n--- PARTIE 2 / MULTI CALL ---")
    if result["status"] == "success":
        print(result["final_menu"])
    else:
        print(f"Erreur: {result['error']}")

    langfuse.flush()
