
import asyncio

from app.agents.product_manager.product_manager import ProductManagerAgent


async def main():
    agent = ProductManagerAgent()

    try:
        specification = await agent.generate_specification(
            user_request="""
                Build a task management platform for small teams.

                Users should be able to register and log in.
                Users can create projects and invite team members.
                Project owners can create, assign, and manage tasks.
                Assigned members can update task status and add comments.
                Tasks should have priorities and due dates.

                The application should protect user data and
                ensure that only authorized users can access projects.
            """
        )

        print("\n========== PRODUCT SPECIFICATION ==========\n")
        print(specification.model_dump_json(indent=2))

        print("\n========== RESULT SUMMARY ==========\n")
        print("Project:", specification.project_name)
        print("Status:", specification.status.value)
        print(
            "Functional requirements:",
            len(specification.functional_requirements),
        )
        print(
            "Non-functional requirements:",
            len(specification.non_functional_requirements),
        )
        print("User stories:", len(specification.user_stories))
        print(
            "Acceptance criteria:",
            len(specification.acceptance_criteria),
        )
        print("Open questions:", specification.open_questions)

    finally:
        await agent.client.aio.aclose()


if __name__ == "__main__":
    asyncio.run(main())
