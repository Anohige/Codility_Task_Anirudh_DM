"""
Smart Support Router - Golden Solution (100% Correct)
This is the reference implementation demonstrating proper use of LangChain components.
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from src.models import EmailClassification


def classify_and_route_email(email_content: str, mock_llm_func) -> EmailClassification:
    """
    Classify an incoming customer email and route it to the correct department.

    Args:
        email_content: The content of the customer email
        mock_llm_func: A mock LLM function that takes a prompt and returns a response

    Returns:
        EmailClassification object with category, confidence, and routed_response
    """
    # Step 1: Set up the output parser
    parser = PydanticOutputParser(pydantic_object=EmailClassification)

    # Step 2: Create classification prompt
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

    # Step 3: Get classification
    formatted_prompt = classification_prompt.format(email_content=email_content)
    llm_response = mock_llm_func(formatted_prompt)

    # Parse the classification
    try:
        classification = parser.parse(llm_response)
    except Exception:
        # Fallback for edge cases
        classification = EmailClassification(
            category="General Feedback",
            confidence=0.3,
            routed_response=""
        )

    # Step 4: Define department-specific chains
    def technical_support_chain(email: str) -> str:
        """Handle technical support inquiries."""
        prompt = f"You are a technical support specialist. Address this technical issue:\n\n{email}\n\nProvide a helpful technical response."
        response = mock_llm_func(prompt)
        return response

    def billing_chain(email: str) -> str:
        """Handle billing inquiries."""
        prompt = f"You are a billing specialist. Address this billing question:\n\n{email}\n\nProvide a clear billing-related response."
        response = mock_llm_func(prompt)
        return response

    def general_feedback_chain(email: str) -> str:
        """Handle general feedback."""
        prompt = f"You are a customer service representative. Respond to this feedback:\n\n{email}\n\nProvide a friendly acknowledgment."
        response = mock_llm_func(prompt)
        return response

    # Step 5: Route to appropriate chain based on category
    routing_branch = RunnableBranch(
        (
            lambda x: x["category"] == "Technical Support",
            RunnableLambda(lambda x: technical_support_chain(x["email"]))
        ),
        (
            lambda x: x["category"] == "Billing",
            RunnableLambda(lambda x: billing_chain(x["email"]))
        ),
        # Default case
        RunnableLambda(lambda x: general_feedback_chain(x["email"]))
    )

    # Execute routing
    routed_response = routing_branch.invoke({
        "category": classification.category,
        "email": email_content
    })

    # Step 6: Return complete classification with routed response
    classification.routed_response = routed_response

    return classification
