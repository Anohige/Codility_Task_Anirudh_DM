"""
Automated test suite for Smart Support Router
Tests classification and routing logic with mocked LLM responses
"""

import pytest
import sys
import os

# Add directories to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'prog'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def create_mock_llm():
    """
    Create a deterministic mock LLM function based on keywords in prompts.
    This ensures tests are deterministic and work offline.
    """
    def mock_llm_func(prompt: str) -> str:
        prompt_lower = prompt.lower()

        # Classification responses based on email content keywords
        if "classify" in prompt_lower or "analyze the following" in prompt_lower:
            # Check in email only (extract email from prompt)
            email_start = prompt_lower.find("email:") + 6
            email_section = prompt_lower[email_start:email_start+500] if email_start > 0 else prompt_lower

            # Billing keywords
            if any(word in email_section for word in ["invoice", "charged", "refund", "subscription payment"]):
                return '''{
                    "category": "Billing",
                    "confidence": 0.9,
                    "routed_response": ""
                }'''
            # General Feedback keywords
            elif any(word in email_section for word in ["suggestions for improvement", "love your product", "i love"]):
                return '''{
                    "category": "General Feedback",
                    "confidence": 0.85,
                    "routed_response": ""
                }'''
            # Technical Support keywords
            elif any(word in email_section for word in ["crashing", "error code", "broken and showing", "error messages"]):
                return '''{
                    "category": "Technical Support",
                    "confidence": 0.9,
                    "routed_response": ""
                }'''
            # Default for unclear/empty cases
            else:
                return '''{
                    "category": "General Feedback",
                    "confidence": 0.5,
                    "routed_response": ""
                }'''

        # Department-specific chain responses
        elif "technical support specialist" in prompt_lower:
            return "Our technical team will investigate this issue and provide a solution within 24 hours."
        elif "billing specialist" in prompt_lower:
            return "Our billing department will review your account and respond within 2 business days."
        elif "customer service representative" in prompt_lower:
            return "Thank you for your valuable feedback. We appreciate your input."

        # Fallback
        return "Generic response"

    return mock_llm_func


class TestSmartSupportRouter:
    """Test suite for email classification and routing"""

    @pytest.fixture
    def mock_llm(self):
        """Provide mock LLM for all tests"""
        return create_mock_llm()

    def test_technical_support_classification(self, mock_llm):
        """Test that technical support emails are correctly classified"""
        from solution import classify_and_route_email

        email = "My application keeps crashing when I try to login. Getting error code 500."
        result = classify_and_route_email(email, mock_llm)

        assert result.category == "Technical Support"
        assert result.confidence > 0.7
        assert len(result.routed_response) > 0
        assert "technical" in result.routed_response.lower()

    def test_billing_classification(self, mock_llm):
        """Test that billing emails are correctly classified"""
        from solution import classify_and_route_email

        email = "I was charged twice for my subscription this month. Can I get a refund?"
        result = classify_and_route_email(email, mock_llm)

        assert result.category == "Billing"
        assert result.confidence > 0.7
        assert len(result.routed_response) > 0
        assert "billing" in result.routed_response.lower()

    def test_general_feedback_classification(self, mock_llm):
        """Test that general feedback emails are correctly classified"""
        from solution import classify_and_route_email

        email = "I love your product! Just wanted to share some suggestions for improvement."
        result = classify_and_route_email(email, mock_llm)

        assert result.category == "General Feedback"
        assert result.confidence > 0.7
        assert len(result.routed_response) > 0

    def test_edge_case_empty_email(self, mock_llm):
        """Test handling of empty email content"""
        from solution import classify_and_route_email

        email = ""
        result = classify_and_route_email(email, mock_llm)

        # Should handle gracefully, not crash
        assert result.category in ["Technical Support", "Billing", "General Feedback"]
        assert 0 <= result.confidence <= 1

    def test_edge_case_ambiguous_email(self, mock_llm):
        """Test handling of ambiguous email that could fit multiple categories"""
        from solution import classify_and_route_email

        email = "Hello, I need help."
        result = classify_and_route_email(email, mock_llm)

        # Should classify (likely General Feedback) without crashing
        assert result.category in ["Technical Support", "Billing", "General Feedback"]
        assert 0 <= result.confidence <= 1
        assert len(result.routed_response) > 0

    def test_output_structure(self, mock_llm):
        """Test that output follows the correct Pydantic structure"""
        from solution import classify_and_route_email, EmailClassification

        email = "My payment method is not updating properly."
        result = classify_and_route_email(email, mock_llm)

        # Should be an EmailClassification instance
        assert isinstance(result, EmailClassification)
        assert hasattr(result, 'category')
        assert hasattr(result, 'confidence')
        assert hasattr(result, 'routed_response')

    def test_routing_technical_to_correct_chain(self, mock_llm):
        """Test that technical emails are routed to technical support chain"""
        from solution import classify_and_route_email

        email = "The software is broken and showing error messages."
        result = classify_and_route_email(email, mock_llm)

        assert result.category == "Technical Support"
        # Check that response came from technical chain
        assert "technical" in result.routed_response.lower() or "issue" in result.routed_response.lower()

    def test_routing_billing_to_correct_chain(self, mock_llm):
        """Test that billing emails are routed to billing chain"""
        from solution import classify_and_route_email

        email = "I need an invoice for last month's subscription payment."
        result = classify_and_route_email(email, mock_llm)

        assert result.category == "Billing"
        # Check that response came from billing chain
        assert "billing" in result.routed_response.lower() or "account" in result.routed_response.lower()

    def test_confidence_score_range(self, mock_llm):
        """Test that confidence scores are within valid range [0, 1]"""
        from solution import classify_and_route_email

        emails = [
            "My app crashed",
            "Billing question",
            "Great service!",
            ""
        ]

        for email in emails:
            result = classify_and_route_email(email, mock_llm)
            assert 0 <= result.confidence <= 1, f"Confidence {result.confidence} out of range for email: {email}"

    def test_multiple_classifications_consistency(self, mock_llm):
        """Test that same email gets same classification (deterministic)"""
        from solution import classify_and_route_email

        email = "System error when accessing dashboard"

        result1 = classify_and_route_email(email, mock_llm)
        result2 = classify_and_route_email(email, mock_llm)

        assert result1.category == result2.category
        assert result1.confidence == result2.confidence


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
