"""
The agent's tools, plus the GUARDRAILS that live in code (not in the prompt).

Tools the model can use:
  search_policy(query)                  -> RAG search over the policy documents
  get_order(order_id)                   -> look up an order
  issue_refund(order_id, amount, reason)

Important design rule: the model can NEVER approve a large refund. The parameter
`approved` is not in the tool schema, call_tool() strips unknown arguments, and
only our own code (the human approval step in agent.py) sets it to True.
"""

APPROVAL_LIMIT = 200  # refunds above this need a human manager
REFUND_WINDOW_DAYS = 30

ORDERS = {
    4821: {"item": "Wireless headphones", "price": 48, "status": "delivered", "days_since_delivery": 5},
    4822: {"item": "4K monitor", "price": 350, "status": "delivered", "days_since_delivery": 3},
    4823: {"item": "Phone case", "price": 15, "status": "delivered", "days_since_delivery": 45},
    4824: {
        "item": "Laptop stand",
        "price": 60,
        "status": "in_transit",
        "expected_delivery": "in 2 days",
        "delay_reason": "Weather delay at origin",
    },
}
REFUNDS = []

_index = None  # the RAG index, set once at startup


def set_index(index):
    global _index
    _index = index


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------
def search_policy(query):
    if _index is None:
        return {"error": "The policy documents are not loaded."}
    return {"results": _index.search(str(query), k=3)}


def get_order(order_id):
    try:
        order_id = int(order_id)
    except (TypeError, ValueError):
        return {"error": "order_id must be a number like 4821"}
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"Order {order_id} was not found"}
    return {"order_id": order_id, **order}


def issue_refund(order_id, amount, reason, approved=False):
    # Convert the inputs (small models sometimes send numbers as text)
    try:
        order_id = int(order_id)
        amount = float(amount)
    except (TypeError, ValueError):
        return {"error": "order_id and amount must be numbers"}

    # GUARDRAILS: the code is the final authority, whatever the model decided
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"Order {order_id} was not found"}
    if reason not in ("damaged", "wrong_item"):
        return {"error": "Refunds are only allowed when the reason is 'damaged' or 'wrong_item'."}
    if order["status"] != "delivered":
        return {"error": "This order has not been delivered yet, so it cannot be refunded."}
    if order["days_since_delivery"] > REFUND_WINDOW_DAYS:
        return {"error": f"Delivered more than {REFUND_WINDOW_DAYS} days ago. Offer store credit instead."}
    if any(r["order_id"] == order_id for r in REFUNDS):
        return {"error": "This order has already been refunded."}
    if amount <= 0 or amount > order["price"]:
        return {"error": f"The amount must be more than 0 and at most {order['price']}."}

    # The approval gate. Not an error: the agent's code asks a human, then calls again.
    if amount > APPROVAL_LIMIT and not approved:
        return {
            "needs_approval": True,
            "order_id": order_id,
            "amount": amount,
            "item": order["item"],
        }

    refund_id = f"R-{1000 + len(REFUNDS) + 1}"
    REFUNDS.append({"refund_id": refund_id, "order_id": order_id, "amount": amount})
    return {"status": "success", "refund_id": refund_id, "amount": amount}


# ---------------------------------------------------------------------------
# What the model is shown (Ollama's tool format)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search the store's policy documents (refunds, shipping, warranty) and return the most relevant passages with their source file names.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look up, in plain words"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by its number. Returns the item, price, delivery status, days since delivery, and any delay information.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "integer", "description": "The 4-digit order number"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Refund a delivered order to the customer's original payment method. Only for damaged or wrong items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "integer", "description": "The 4-digit order number"},
                    "amount": {"type": "number", "description": "Amount in dollars to refund"},
                    "reason": {"type": "string", "enum": ["damaged", "wrong_item"], "description": "Why the refund is requested"},
                },
                "required": ["order_id", "amount", "reason"],
            },
        },
    },
]

TOOL_FUNCTIONS = {"search_policy": search_policy, "get_order": get_order, "issue_refund": issue_refund}

# The only argument names each tool accepts from the model
TOOL_PARAMETERS = {
    schema["function"]["name"]: set(schema["function"]["parameters"]["properties"])
    for schema in TOOL_SCHEMAS
}


def call_tool(name, arguments, approved=False):
    """Run a tool safely. `approved` can only be set by our code, never by the model."""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"error": f"Unknown tool: {name}"}

    # Drop anything the model sent that isn't a declared parameter (e.g. "approved")
    clean = {key: value for key, value in (arguments or {}).items() if key in TOOL_PARAMETERS[name]}
    if name == "issue_refund":
        clean["approved"] = approved

    try:
        return function(**clean)
    except TypeError as error:  # e.g. a required argument is missing
        return {"error": f"Bad arguments for {name}: {error}"}
