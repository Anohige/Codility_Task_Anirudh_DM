"""
Smart Support Router - Solution Template

Your task: Implement the classify_and_route_email function below.
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda

# The EmailClassification model is provided for you (similar to ListNode in LeetCode):
# class EmailClassification(BaseModel):
#     category: Literal["Technical Support", "Billing", "General Feedback"]
#     confidence: float
#     routed_response: str

from src.models import EmailClassification


def classify_and_route_email(email_content: str, mock_llm_func) -> EmailClassification:
    """
    Classify an incoming customer email and route it to the correct department.

    Args:
        email_content: The content of the customer email
        mock_llm_func: A mock LLM function that takes a prompt and returns a response

    Returns:
        EmailClassification object with category, confidence, and routed_response

    TODO: Implement your solution using:
    1. PromptTemplate for classification
    2. PydanticOutputParser to structure the output
    3. RunnableBranch to route to specialized department chains
    4. Return a complete EmailClassification object
    """
    pass
