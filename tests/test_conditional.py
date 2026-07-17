import importlib
import sys
from pathlib import Path
from unittest.mock import Mock

import boto3
import pytest
from langchain_core.messages import AIMessage, HumanMessage


@pytest.fixture
def conditional(monkeypatch):
    """Import conditional.py without creating a real AWS client."""
    fake_client = Mock(name="bedrock_runtime")
    fake_session = Mock(name="aws_session")
    fake_session.client.return_value = fake_client
    session_factory = Mock(return_value=fake_session)
    monkeypatch.setattr(boto3, "Session", session_factory)
    monkeypatch.setenv("AWS_REGION", "us-west-2")

    src_path = str(Path(__file__).resolve().parents[1] / "src")
    monkeypatch.syspath_prepend(src_path)
    sys.modules.pop("conditional", None)
    module = importlib.import_module("conditional")

    module._fake_bedrock_client = fake_client
    module._fake_aws_session = fake_session
    module._session_factory = session_factory
    yield module
    sys.modules.pop("conditional", None)


def test_initializes_bedrock_client_in_configured_region(conditional):
    conditional._session_factory.assert_called_once_with(
        profile_name="default", region_name="us-west-2"
    )
    conditional._fake_aws_session.client.assert_called_once_with("bedrock-runtime")
    assert conditional.AWS_PROFILE == "default"
    assert conditional.AWS_REGION == "us-west-2"
    assert conditional.MODEL_ID == "amazon.nova-lite-v1:0"


def test_call_llm_sends_converse_request_and_combines_text(conditional):
    conditional._fake_bedrock_client.converse.return_value = {
        "output": {
            "message": {
                "content": [
                    {"text": "Hello "},
                    {"toolUse": {"name": "ignored"}},
                    {"text": "world"},
                ]
            }
        }
    }

    result = conditional.call_llm("Say hello")

    assert result == "Hello world"
    conditional._fake_bedrock_client.converse.assert_called_once_with(
        modelId="amazon.nova-lite-v1:0",
        messages=[{"role": "user", "content": [{"text": "Say hello"}]}],
        inferenceConfig={"temperature": 0.3, "maxTokens": 500},
    )


def test_call_llm_wraps_bedrock_errors(conditional):
    conditional._fake_bedrock_client.converse.side_effect = RuntimeError("denied")

    with pytest.raises(Exception, match="LLM call failed: denied"):
        conditional.call_llm("hello")


def test_input_node_parses_classification(conditional, monkeypatch):
    monkeypatch.setattr(
        conditional,
        "call_llm",
        Mock(
            return_value=(
                "CATEGORY: question\n"
                "CONFIDENCE: 0.91\n"
                "REASONING: The user requested information"
            )
        ),
    )

    result = conditional.input_node({"user_input": "What is Bedrock?"})

    assert result["query_type"] == "QUESTION"
    assert result["confidence"] == pytest.approx(0.91)
    assert result["llm_reasoning"] == "The user requested information"
    assert result["processing_step"] == "classified"
    assert result["messages"] == [HumanMessage(content="What is Bedrock?")]


def test_input_node_uses_safe_defaults_when_llm_fails(conditional, monkeypatch):
    monkeypatch.setattr(
        conditional, "call_llm", Mock(side_effect=RuntimeError("service unavailable"))
    )

    result = conditional.input_node({"user_input": "Something"})

    assert result["query_type"] == "UNCLEAR"
    assert result["confidence"] == pytest.approx(0.3)
    assert result["processing_step"] == "classification_failed"
    assert "service unavailable" in result["llm_reasoning"]


@pytest.mark.parametrize(
    ("query_type", "confidence", "expected"),
    [
        ("GREETING", 0.9, "greeting"),
        ("QUESTION", 0.9, "question"),
        ("COMMAND", 0.9, "command"),
        ("FEEDBACK", 0.9, "feedback"),
        ("UNCLEAR", 0.9, "fallback"),
        ("GREETING", 0.59, "fallback"),
    ],
)
def test_route_query(conditional, query_type, confidence, expected):
    state = {"query_type": query_type, "confidence": confidence}
    assert conditional.route_query(state) == expected


def test_greeting_handler_returns_model_response(conditional, monkeypatch):
    monkeypatch.setattr(conditional, "call_llm", Mock(return_value="  Welcome!  "))

    result = conditional.greeting_handler({"user_input": "Hello"})

    assert result["result"] == "Welcome!"
    assert result["route_taken"] == "greeting_path"
    assert result["messages"] == [AIMessage(content="Welcome!")]


def test_greeting_handler_uses_fallback_when_llm_fails(conditional, monkeypatch):
    monkeypatch.setattr(conditional, "call_llm", Mock(side_effect=RuntimeError))

    result = conditional.greeting_handler({"user_input": "Hello"})

    assert result["result"] == "Hello! How can I help you today?"
    assert result["processing_step"] == "greeting_completed"


def test_complete_greeting_workflow(conditional, monkeypatch):
    responses = iter(
        [
            "CATEGORY: GREETING\nCONFIDENCE: 0.95\nREASONING: A greeting",
            "Hello from Bedrock!",
        ]
    )
    monkeypatch.setattr(conditional, "call_llm", Mock(side_effect=responses))

    result = conditional.run_workflow("Hello")

    assert result["query_type"] == "GREETING"
    assert result["route_taken"] == "greeting_path"
    assert result["result"] == "Hello from Bedrock!"
    assert result["processing_step"] == "completed"
    assert len(result["messages"]) == 3
