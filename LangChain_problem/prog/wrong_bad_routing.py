"""
Wrong Solution: Incorrect Routing Logic
This solution has routing, but the logic is wrong (always routes to wrong department).
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from src.models import EmailClassification


def classify_and_route_email(email_content: str, mock_llm_func) -> EmailClassification:
    """
    Classify an incoming customer email and route it to the correct department.

    MISTAKE: Routing logic is inverted/incorrect
    """
    parser = PydanticOutputParser(pydantic_object=EmailClassification)

    classification_template = """Analyze the following customer email and classify it into one of these categories:
- Technical Support: Issues with products, bugs, technical problems
- Billing: Payment issues, invoices, subscription questions
- General Feedback: Suggestions, compliments, general inquiries

Email: {email_content}

{format_instructions}

Provide only the category and confidence score. Set routed_response to empty string for now."""

    classification_prompt = PromptTemplate(
        template=classification_template,
        input_variables=["email_content"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    formatted_prompt = classification_prompt.format(email_content=email_content)
    llm_response = mock_llm_func(formatted_prompt)

    try:
        classification = parser.parse(llm_response)
    except Exception:
        classification = EmailClassification(
            category="General Feedback",
            confidence=0.3,
            routed_response=""
        )

    def technical_support_chain(email: str) -> str:
        prompt = f"You are a technical support specialist. Address this technical issue:\n\n{email}\n\nProvide a helpful technical response."
        response = mock_llm_func(prompt)
        return response

    def billing_chain(email: str) -> str:
        prompt = f"You are a billing specialist. Address this billing question:\n\n{email}\n\nProvide a clear billing-related response."
        response = mock_llm_func(prompt)
        return response

    def general_feedback_chain(email: str) -> str:
        prompt = f"You are a customer service representative. Respond to this feedback:\n\n{email}\n\nProvide a friendly acknowledgment."
        response = mock_llm_func(prompt)
        return response

    # MISTAKE: Routing conditions are wrong - routes to wrong departments
    routing_branch = RunnableBranch(
        (
            # WRONG: Routes technical to billing
            lambda x: x["category"] == "Technical Support",
            RunnableLambda(lambda x: billing_chain(x["email"]))
        ),
        (
            # WRONG: Routes billing to general feedback
            lambda x: x["category"] == "Billing",
            RunnableLambda(lambda x: general_feedback_chain(x["email"]))
        ),
        # Default routes everything else to technical
        RunnableLambda(lambda x: technical_support_chain(x["email"]))
    )

    routed_response = routing_branch.invoke({
        "category": classification.category,
        "email": email_content
    })

    classification.routed_response = routed_response
    return classification
