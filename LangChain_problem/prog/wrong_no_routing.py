"""
Wrong Solution: Missing Routing Logic
This solution classifies correctly but fails to route to specialized department chains.
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from src.models import EmailClassification


def classify_and_route_email(email_content: str, mock_llm_func) -> EmailClassification:
    """
    Classify an incoming customer email and route it to the correct department.

    MISTAKE: Classification works, but no routing to specialized chains
    """
    # Step 1: Set up the output parser (CORRECT)
    parser = PydanticOutputParser(pydantic_object=EmailClassification)

    # Step 2: Create classification prompt (CORRECT)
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

    # Step 3: Get classification (CORRECT)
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

    # MISTAKE: No routing logic - just returns a generic response
    # Should route to specialized chains based on category
    classification.routed_response = "Thank you for contacting us. We have received your message."

    return classification
