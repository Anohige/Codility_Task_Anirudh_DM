"""
Wrong Solution: Missing PydanticOutputParser
This solution fails to use the PydanticOutputParser, leading to unstructured output.
"""

from langchain_core.prompts import PromptTemplate
from src.models import EmailClassification
import json


def classify_and_route_email(email_content: str, mock_llm_func) -> EmailClassification:
    """
    Classify an incoming customer email and route it to the correct department.

    MISTAKE: Not using PydanticOutputParser - trying to manually parse LLM output
    """
    # Create classification prompt without proper format instructions
    classification_template = """Analyze the following customer email and classify it into one of these categories:
- Technical Support
- Billing
- General Feedback

Email: {email_content}

Return JSON with category, confidence, and routed_response."""

    classification_prompt = PromptTemplate(
        template=classification_template,
        input_variables=["email_content"]
    )

    # Get classification
    formatted_prompt = classification_prompt.format(email_content=email_content)
    llm_response = mock_llm_func(formatted_prompt)

    # MISTAKE: Trying to manually parse without PydanticOutputParser
    # This will often fail or produce incorrect results
    try:
        data = json.loads(llm_response)
        classification = EmailClassification(**data)
    except Exception:
        # Fallback creates incorrect default
        classification = EmailClassification(
            category="General Feedback",
            confidence=0.5,
            routed_response="Error parsing response"
        )

    return classification
