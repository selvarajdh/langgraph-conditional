from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
import boto3
import operator
import os
import sys

if os.name == "nt" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Load the named profile from the standard AWS shared config files.
# Environment variables can override the profile, file locations, region, and model.
AWS_PROFILE = os.getenv("AWS_PROFILE", "default")
AWS_SHARED_CREDENTIALS_FILE = os.getenv(
    "AWS_SHARED_CREDENTIALS_FILE",
    os.path.join(os.path.expanduser("~"), ".aws", "credentials"),
)
AWS_CONFIG_FILE = os.getenv(
    "AWS_CONFIG_FILE",
    os.path.join(os.path.expanduser("~"), ".aws", "config"),
)
AWS_REGION = os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION", "us-west-2"))
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

os.environ.setdefault("AWS_SHARED_CREDENTIALS_FILE", AWS_SHARED_CREDENTIALS_FILE)
os.environ.setdefault("AWS_CONFIG_FILE", AWS_CONFIG_FILE)

try:
    aws_session = boto3.Session(profile_name=AWS_PROFILE, region_name=AWS_REGION)
    bedrock_runtime = aws_session.client("bedrock-runtime")
    print(
        f"AWS Bedrock client initialized with profile '{AWS_PROFILE}' "
        f"in {AWS_REGION}"
    )
except Exception as e:
    raise RuntimeError(f"Unable to initialize AWS Bedrock client: {e}") from e

print(f"AWS Bedrock LLM initialized ({MODEL_ID})\n")

# Helper function to call LLM
def call_llm(prompt: str) -> str:
    """Call AWS Bedrock and return the model's text response."""
    try:
        response = bedrock_runtime.converse(
            modelId=MODEL_ID,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.3, "maxTokens": 500},
        )
        content_blocks = response["output"]["message"]["content"]
        return "".join(block["text"] for block in content_blocks if "text" in block)
    except Exception as e:
        raise Exception(f"LLM call failed: {str(e)}")
    
#    PART 1: DEFINE STATE
class AgentState(TypedDict):
    """
    State schema for our LLM-powered conditional workflow.
    """
    messages: Annotated[list, operator.add]
    user_input: str
    query_type: str      # LLM-classified query type
    confidence: float    # Classification confidence
    processing_step: str
    result: str
    route_taken: str
    llm_reasoning: str   # NEW: Store LLM's reasoning

print(" State schema defined with LLM integration")
print(f" - query_type: LLM classified category")
print(f" - confidence: Classification confidence score")
print(f" - llm_reasoning: LLM's classification explanation\n")

def input_node(state: AgentState) -> AgentState:
    """
    Node 1: Use AWS Bedrock to classify the input intelligently
    """
    print(f" INPUT NODE: Received '{state['user_input']}")
    print(f" Calling AWS Bedrock for classification...")

    classification_prompt=f"""Analyze this user input and classify it into ONE of these categories:
- GREETING: SOcial pleasantries, helllos, goodbyes
- QUESTION: Information requests, queries about facts or how-to
- COMMAND: Action requests, instructions to do something
- FEEDBACK: Opinions, compliants, praise, suggestions
- UNCLEAR: Ambiguous or off-topic inputs

user input: "{state["user_input"]}"

Respond in this exact format:
CATEGORY: [category name]
CONFIDENCE: [number between 0.0 and 1.0]
REASONING: [brief explanation]"""

    try: 
        # Call AWS Bedrock using the native boto3 SDK
        llm_output = call_llm(classification_prompt)

        # Parse LLM response
        lines = llm_output.strip().split('\n')
        category = "UNCLEAR"
        confidence = 0.5
        reasoning = "Unable to parse LLM response"

        for line in lines:
            if line.startswith("CATEGORY"):
                category = line.split(":",1)[1].strip().upper()
            elif line.startswith("CONFIDENCE"):
                try:
                    confidence = float(line.split(":", 1)[1].strip())
                except:
                    confidence = 0.5
            elif line.startswith("REASONING"):
                reasoning = line.split(":", 1)[1].strip()

        print(f" Classification: {category} (confidence: {confidence:.2f})")
        print(f" Reasoning: {reasoning}")

        return {
            "messages": [HumanMessage(content=state["user_input"])],
            "query_type": category,
            "confidence": confidence,
            "llm_reasoning": reasoning,
            "processing_step": "classified"
        }
    except Exception as e:
        print(f" Error in classification: {str(e)}")
        return {
            "messages": [HumanMessage(content=state["user_input"])],
            "query_type": "UNCLEAR",
            "confidence": 0.3,
            "llm_reasoning": f"Error: {str(e)}",
            "processing_step": "classification_failed"
        }
print(" LLM-powered classification node defined\n")

def greeting_handler(state: AgentState) -> AgentState:
    """
    Handler for greetings - generates personalized responses
    """
    print(f" GREETING HANDLER: Generating warm response...")

    prompt= f"""Generate s friendly, warm greeting response to: "{state['user_input']}"
Keep it conversational and natural. 1-2 sentences maximum."""

    try:
        result = call_llm(prompt).strip()
        print(f" Generated: {result[:60]}...")
    except Exception as e:
        result = "Hello! How can I help you today?"
        print(f" Using fallback greeting")

    return {
        "messages": [AIMessage(content=result)],
        "result": result,
        "route_taken": "greeting_path",
        "processing_step": "greeting_completed"
    }
   
def question_handler(state: AgentState) -> AgentState:
    """
    Handler for questions - provides detailed answers
    """

    print(f" QUESTION HANDLER: Researching answer....")

    prompt = f"""Answer this question thoroughly but concisely: "{state['user_input']}"
Provide a helpful, accurate response. Include examples if relevant. Keep it under 150 words."""
    
    try:
        result = call_llm(prompt).strip()
        print(f" Generated answer ({len(result)} chars)")
    except Exception as e:
        result = f"I understand your question about: '{state['user_input']}'. Let me provide you with accurate information on this topic."
        print(f" using fallback response")

    return {
        "messages": [AIMessage(content=result)],
        "result": result,
        "route_taken": "question_path",
        "processing_step": "question_completed"
    }

def command_handler(state: AgentState) -> AgentState:
    """
    Handler for commands - acknowledges and plans action
    """

    print(f" COMMAND HANDLER: Proessing action request....")

    prompt = f"""The user requested "{state['user_input']}"
Acknowledge the request and outline the steps you would take to fulfill it. Be specific but concise (2-3 sentences)"""
    
    try:
        result = call_llm(prompt).strip()
        print(f" Action plan generated")
    except Exception as e:
        result = f"I understand you want me to: '{state['user_input']}'. I'll process this request accordingly."
        print(f" using fallback response")
    return {
        "messages": [AIMessage(content=result)],
        "result": result,
        "route_taken": "command_path",
        "processing_step": "command_completed"
    }

def feedback_handler(state: AgentState) -> AgentState:
    """
    Handler for feedback - acknowledges and response empathetically
    """
    print(f" FEEDBACK HANDLER: Processing feedback....")

    prompt = f"""The user provided feedback: "{state['user_input']}"set
Respond empathetically, acknowledging their input. Thank then or address their concern appropriately. Keep it brief and sincere."""
    
    try:
        result = call_llm(prompt).strip()
        print(f" Empathetic response generated")
    except Exception as e:
        result = "Thank you for your feedback! I really appreciate you taking the time to shre your thoughts."
        print(f" Using fallback response")

    return {
        "messages": [AIMessage(content=result)],
        "result": result,
        "route_taken": "fallback_path",
        "processing_step": "feedback_completed"
    }

def fallback_handler(state: AgentState) -> AgentState:
    """
    Fallback handler for unclear inputs - asks for clarification
    """
    print(f" FALLBACK HANDLER: Input unclear, requesting clarification...")

    prompt = f"""The user said: "{state['user_input']}" but it's unclear what they want.
Politely ask for clarification. Be helpful and suggest what kind of information you can provide. Keep it brief."""

    try:
        result = call_llm(prompt).strip()
        print(f" Clarification request generated")
    except Exception as e:
        result = "I want to help you, but I'm not quite sure what you are looking for. Could you please provide more details or rephrase your text"
        print(f" Using fallback clarification")

    return {
        "messages": [AIMessage(content=result)],
        "result": result,
        "route_taken": "fallback_path",
        "processing_step": "fallback_completed"
    }

def output_node(state: AgentState) -> AgentState:
    """
    Final node: Package the response
    """
    print(f" OUTPUT NODE: Finalizing response from {state['route_taken']}...")

    return {
        "messages": [AIMessage(content=f"[{state['route_taken']}])] {state['result']}")],
        "processing_step": "completed"
    }

print(" All handler nodes defined with LLM integration\n")

def route_query(state: AgentState) -> Literal["greeting", "question", "command", "feedback", "fallback"]:
    """
    Router function based on LLM classification
    """

    print(f" ROUTER: Deciding route for query_type='{state['query_type']}', confidence={state['confidence']:.2f}")

    query_type = state["query_type"]
    confidence = state["confidence"]

    # Route based on LLM classification and confidence
    if confidence < 0.6:
        print(f" -> Low confidence, routing to FALLBACK")
        return "fallback"
    
    if query_type == "GREETING":
        print(f" -> Routing to GREETING handler")
        return "greeting"
    elif query_type == "QUESTION":
        print(f" -> Routing to QUESTION handler")
        return "question"
    elif query_type == "COMMAND":
        print(f" -> Routing to COMMAND handler")
        return "command"
    elif query_type == "FEEDBACK":
        print(f" -> Routing to FEEDBACK handler")
        return "feedback"
    else:
        print(f" -> Unknown category, Routing to FALLBACK handler")
        return "fallback"
    
print(" Router function defined with confidence thresholding\n")

## PART 5 BUILD THE GRAPH

workflow = StateGraph(AgentState)

# Add all nodes
workflow.add_node("input", input_node)
workflow.add_node("greeting", greeting_handler)
workflow.add_node("question", question_handler)
workflow.add_node("command", command_handler)
workflow.add_node("feedback", feedback_handler)
workflow.add_node("fallback", fallback_handler)
workflow.add_node("output", output_node)

print(" All nodes added to graph\n")

#set entry point
workflow.set_entry_point("input")

# Add conditional edge with 5 possible routes
workflow.add_conditional_edges(
    "input",
    route_query,
    {
        "greeting":"greeting",
        "question":"question",
        "command":"command",
        "feedback":"feedback",
        "fallback":"fallback"
    }
)

print(f" CONDITIONAL EDGE added with 5 routes\n")

# Add edges to output
workflow.add_edge("greeting", "output")
workflow.add_edge("question", "output")
workflow.add_edge("command", "output")
workflow.add_edge("feedback", "output")
workflow.add_edge("fallback", "output")
workflow.add_edge("output", END)

print(" All edges connecte (handlers -> output -> END)\n")

app = workflow.compile()

print(" Graph compiled with LLM-powered routing!\n")
print("=" * 70)

## RUN THE WORKFLOW

def run_workflow(user_input: str):
    """
    Helper function to run the workflow
    """
    print(f"\n{'=' * 70}")
    print(f"RUNNING WORKFLOW: '{user_input}'")
    print(f"{'=' * 70}")

    initial_state = {
        "messages": [],
        "user_input": user_input,
        "query_type": "",
        "confidence": 0.0,
        "processing_step": "intialized",
        "result": "",
        "route_taken": "",
        "llm_reasoning": ""
    }

    final_state = app.invoke(initial_state)

    print(f"\n{'=' * 70}")
    print(f"WORKFLOW COMPLETED")
    print(f"{'=' * 70}")
    print(f" Results")
    print(f" - Query Type: {final_state['query_type']}")
    print(f" - Confidence: {final_state['confidence']}")
    print(f" - Route taken: {final_state['route_taken']}")
    print(f" - LLM Reasoning: {final_state['llm_reasoning']}")
    print(f"\n Final Response")
    print(f" {final_state['result']}")
    print(f"\n{'=' * 70}")


    return final_state

if __name__ == "__main__":
    print(f"\n{'=' * 70}")
    print("DEMO: Testing LLM-powered Conditional Routing")
    print(f"\n{'=' * 70}")

    demo_inputs = [
        ("Simple Greeting", "Hey there! How it is going"),
        ("Technical Question", "What is LangGraph and how does it differ from LangChain?"),
        ("Action Command", "Can you create a summary of the latest AI research papers?"),
        ("User Feedback", "This tool is amazing! The response are really helpful."),
        (
            "Complex Question",
            "How do conditional edges improve workflow efficiency compared to linear flows?",
        ),
        ("Ambiguous Input", "hmm.. interesting"),
        ("Mixed Intent", "Hi! Can you explain how neural networks work?"),
    ]

    for test_name, user_input in demo_inputs:
        print(f"\n Test: {test_name}")
        run_workflow(user_input)
