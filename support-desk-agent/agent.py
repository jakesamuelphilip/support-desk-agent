"""
SUPPORT DESK AGENT: a free AI agent that runs entirely on your computer.

  * Model:      Ollama (free, local, no account, no API key)
  * Knowledge:  RAG over the "policies" folder (text files + an image read by OCR)
  * Tools:      search_policy, get_order, issue_refund
  * Guardrails: refund rules enforced in code; a HUMAN approves refunds over $200
  * Memory:     the conversation is remembered between your messages

Run:
    python agent.py            # interactive chat
    python agent.py --demo     # runs a scripted set of questions
"""

import json
import os
import sys

import rag
import tools
from rag import ollama_post

CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.2:3b")
NUM_CTX = 4096  # how much text the model can see at once (Ollama's default can be smaller)
MAX_STEPS = 6  # safety limit: tool calls per question
MAX_HISTORY = 24  # messages remembered (older ones are dropped)

SYSTEM_PROMPT = """You are a friendly customer support assistant for an online store.

Rules:
- For questions about policies (refunds, shipping, warranty), call search_policy and answer ONLY from its results. Mention the source file name.
- For questions about an order, call get_order. Never guess order details.
- To refund an order: call get_order first, check the policy with search_policy if you are unsure, then call issue_refund. Use reason 'damaged' or 'wrong_item' only.
- Refunds over $200 need manager approval. The system asks the manager automatically after you call issue_refund. Do not ask the customer for approval.
- If a tool returns an error, explain it simply to the customer. Do not repeat the same call.
- If the answer is not in the tool results, say you don't know. Never invent facts.
- Keep replies short and polite. You may call several tools in a row."""

DEMO_QUESTIONS = [
    "What is your refund policy for damaged items?",
    "How long is the warranty on electronics?",
    "Where is my order 4824?",
    "My order 4821 headphones arrived damaged. Please refund it.",
    "Order 4822, the monitor arrived damaged. Please refund it.",
    "Can I get a refund for order 4823? It is damaged.",
    "Do you sell gift cards?",
]


def short(value, limit=300):
    text = json.dumps(value) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[:limit] + " ..."


def trim_history(messages):
    """Keep the system prompt plus the most recent messages."""
    if len(messages) <= MAX_HISTORY + 1:
        return messages
    trimmed = [messages[0]] + messages[-MAX_HISTORY:]
    # Never start with an orphaned tool result: begin at a user message
    while len(trimmed) > 1 and trimmed[1].get("role") != "user":
        trimmed.pop(1)
    return trimmed


def ask_manager(request):
    """THE HUMAN APPROVAL STEP. Asked by our code, never by the model."""
    print("\n   *** MANAGER APPROVAL NEEDED ***")
    print(f"   Refund ${request['amount']:.2f} for order {request['order_id']} ({request['item']})")
    answer = input("   Approve this refund? (y/n): ").strip().lower()
    return answer.startswith("y")


def parse_arguments(raw):
    """Ollama normally sends arguments as a dict. Some setups send a JSON string."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw or {}


def run_agent_turn(messages, user_text):
    """One customer message in, one answer out. The agent may call tools in between."""
    messages.append({"role": "user", "content": user_text})

    for _ in range(MAX_STEPS):
        messages[:] = trim_history(messages)

        # THINK: the model reads everything so far and either answers or asks for tools
        data = ollama_post(
            "/api/chat",
            {
                "model": CHAT_MODEL,
                "messages": messages,
                "tools": tools.TOOL_SCHEMAS,
                "stream": False,
                "options": {"temperature": 0, "num_ctx": NUM_CTX},
            },
        )
        reply = data["message"]
        messages.append(reply)

        calls = reply.get("tool_calls") or []
        if not calls:  # no tools requested: this is the final answer
            return (reply.get("content") or "").strip() or "(The model gave an empty answer. Try rephrasing.)"

        # ACT: run each requested tool
        for call in calls:
            function = call.get("function", {})
            name = function.get("name", "")
            arguments = parse_arguments(function.get("arguments"))
            print(f"   [tool] {name}({json.dumps(arguments)})")

            result = tools.call_tool(name, arguments)

            # The approval gate: the tool asks for it, a HUMAN decides
            if isinstance(result, dict) and result.get("needs_approval"):
                if ask_manager(result):
                    result = tools.call_tool(name, arguments, approved=True)
                else:
                    result = {"error": "The manager DENIED this refund. Do not try again. Offer store credit instead."}

            print(f"   [result] {short(result)}")

            # OBSERVE: give the result back to the model
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})

    return "I could not finish that within my step limit. Could you rephrase or simplify the request?"


def main():
    if not os.path.isdir(rag.DEFAULT_FOLDER):
        sys.exit("The 'policies' folder was not found. Run this first:  python setup_sample_data.py")

    print("Loading policy documents (reading images with OCR, then creating embeddings) ...")
    index = rag.PolicyIndex(rag.DEFAULT_FOLDER)
    tools.set_index(index)
    for line in index.summary():
        print("  -", line)
    print(f"\nModel: {CHAT_MODEL}  (change with the CHAT_MODEL environment variable)")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if "--demo" in sys.argv:
        for question in DEMO_QUESTIONS:
            print("\n" + "=" * 70)
            print("You:", question)
            print("Agent:", run_agent_turn(messages, question))
        print("\nRefunds issued this session:", tools.REFUNDS)
        return

    print("\nTry: 'What is the refund policy?', 'Where is order 4824?', 'Refund order 4821, it is damaged'")
    print("Commands: /reset forgets the conversation, /quit exits.\n")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text == "/quit":
            break
        if user_text == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("(conversation cleared)\n")
            continue
        print("Agent:", run_agent_turn(messages, user_text), "\n")


if __name__ == "__main__":
    main()
