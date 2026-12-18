import random
import re
from typing import Annotated, Literal

from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

MENU = {
    "paneer butter masala": 5,
    "veg biryani": 3,
    "masala dosa": 4,
    "chicken tikka": 6,
    "dal makhani": 5,
    "gulab jamun": 10,
}

COOK_SUCCESS_PROB = 0.6
SERVE_SUCCESS_PROB = 0.6

_COOK_QUEUE: list[bool] = []
_SERVE_QUEUE: list[bool] = []


def _cook_ok() -> bool:
    if _COOK_QUEUE:
        return _COOK_QUEUE.pop(0)
    return random.random() < COOK_SUCCESS_PROB


def _serve_ok() -> bool:
    if _SERVE_QUEUE:
        return _SERVE_QUEUE.pop(0)
    return random.random() < SERVE_SUCCESS_PROB


class OrderState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    dish_name: str
    required_quantity: int
    available_quantity: str
    status: str
    order_retry_attempts: int
    cook_retry_attempts: int
    serve_retry_attempts: int
    final_result: str


def initial_state(user_input: str) -> OrderState:
    return {
        "messages": [HumanMessage(content=user_input)],
        "dish_name": "",
        "required_quantity": 0,
        "available_quantity": "",
        "status": "",
        "order_retry_attempts": 3,
        "cook_retry_attempts": 2,
        "serve_retry_attempts": 2,
        "final_result": "",
    }


def _extract_order(text: str):
    lowered = text.lower()
    numbers = [int(n) for n in re.findall(r"\d+", lowered)]
    quantity = numbers[0] if numbers else 1
    for dish in MENU:
        if dish in lowered:
            return dish.title(), quantity, True
    stopwords = {
        "i",
        "want",
        "to",
        "a",
        "an",
        "the",
        "please",
        "can",
        "could",
        "you",
        "give",
        "me",
        "some",
        "of",
        "and",
        "or",
        "with",
        "for",
        "order",
    }
    tokens = [
        w
        for w in re.split(r"\W+", lowered)
        if w and w not in stopwords and not w.isdigit()
    ]
    phrase = " ".join(tokens)
    best_dish = None
    best_score = 0
    for dish in MENU:
        score = len(set(dish.split()) & set(phrase.split()))
        if score > best_score:
            best_score = score
            best_dish = dish
    if best_score > 0:
        return best_dish.title(), quantity, True
    if re.search(r"\b(?:hungry|eat|meal|craving|food|order)\b", lowered):
        return (phrase.title() or "Unknown Dish"), quantity, True
    return "", 0, False


def extract_order(state: OrderState) -> dict:
    text = state["messages"][-1].content
    dish, quantity, related = _extract_order(text)
    if not related:
        return {
            "messages": [
                AIMessage(
                    content="I am a food ordering AI agent. I can only take food orders from our menu. "
                    "Please order a dish such as Paneer Butter Masala, Veg Biryani, Masala Dosa, "
                    "Chicken Tikka, Dal Makhani, or Gulab Jamun."
                )
            ],
            "status": "unrelated",
            "final_result": "ended-unrelated",
        }
    return {
        "dish_name": dish,
        "required_quantity": quantity,
        "available_quantity": "",
        "status": "pending",
        "messages": [
            AIMessage(
                content=f"Order extracted: {quantity} x {dish}. Checking the menu..."
            )
        ],
    }


def confirm_router(state: OrderState) -> Literal["cook", "prompt_user"]:
    if state["status"] == "available":
        return "cook"
    return "prompt_user"


def order_confirm(state: OrderState) -> dict:
    dish = state["dish_name"].strip().lower()
    quantity = int(state["required_quantity"] or 0)
    available = MENU.get(dish, 0)
    if available == 0:
        status = "not_available"
    elif available >= quantity:
        status = "available"
    else:
        status = "partial"
    return {
        "available_quantity": str(available),
        "status": status,
        "messages": [
            AIMessage(
                content=f"Menu check: {state['dish_name']} - requested {quantity}, available {available} -> {status}"
            )
        ],
    }


def prompt_router(state: OrderState) -> Literal["cook", "apology_end", "extract_order"]:
    status = state["status"]
    if status == "available":
        return "cook"
    if status == "order_exhausted":
        return "apology_end"
    if status == "pending":
        return "extract_order"
    return END


def prompt_user(state: OrderState) -> dict:
    attempts = int(state["order_retry_attempts"]) - 1
    if attempts < 0:
        return {
            "order_retry_attempts": attempts,
            "status": "order_exhausted",
            "final_result": "ended-order-exhausted",
            "messages": [
                AIMessage(
                    content="Sorry, you have exhausted all order retry attempts. Ending the session."
                )
            ],
        }
    dish = state["dish_name"]
    available = state["available_quantity"]
    if state["status"] == "partial":
        prompt = (
            f"Only {available} of {dish} is available (you requested {state['required_quantity']}). "
            "Reply 'accept' to take the partial quantity, or 'reorder' to place a new order."
        )
    else:
        prompt = f"{dish} is not available (available {available}). Reply 'reorder' to place a new order."
    choice = interrupt(
        {"prompt": prompt, "status": state["status"], "available_quantity": available}
    )
    if (
        isinstance(choice, str)
        and choice.strip().lower() == "accept"
        and state["status"] == "partial"
    ):
        return {
            "order_retry_attempts": attempts,
            "required_quantity": int(available),
            "status": "available",
            "messages": [
                AIMessage(
                    content=f"Accepted partial availability: {available} x {dish}."
                )
            ],
        }
    if isinstance(choice, str) and choice.strip().lower() == "reorder":
        new_order = interrupt(
            {"prompt": "Please type your new order:", "status": "awaiting_order"}
        )
        return {
            "order_retry_attempts": attempts,
            "status": "pending",
            "messages": [HumanMessage(content=str(new_order))],
        }
    return {
        "order_retry_attempts": attempts,
        "status": "awaiting_order",
        "messages": [
            AIMessage(content="I didn't understand that. Please type your new order.")
        ],
    }


def cook(state: OrderState) -> dict:
    if _cook_ok():
        return {
            "status": "ready",
            "messages": [
                AIMessage(
                    content=f"The cook has prepared your {state['dish_name']}. Status: ready."
                )
            ],
        }
    return {
        "status": "cook_failed",
        "messages": [
            AIMessage(content="Cooking failed. The cook could not prepare the dish.")
        ],
    }


def cook_router(state: OrderState) -> Literal["serve", "cook_retry"]:
    if state["status"] == "ready":
        return "serve"
    return "cook_retry"


def cook_retry(state: OrderState) -> dict:
    attempts = int(state["cook_retry_attempts"]) - 1
    if attempts < 0:
        return {
            "cook_retry_attempts": attempts,
            "status": "cook_exhausted",
            "final_result": "ended-cook-exhausted",
            "messages": [
                AIMessage(
                    content="Sorry, the cook has exhausted all retry attempts. Ending the session."
                )
            ],
        }
    return {
        "cook_retry_attempts": attempts,
        "status": "cook_retrying",
        "messages": [AIMessage(content="Retrying the cook...")],
    }


def cook_retry_router(state: OrderState) -> Literal["cook", "apology_end"]:
    if state["status"] == "cook_retrying":
        return "cook"
    return "apology_end"


def serve(state: OrderState) -> dict:
    if _serve_ok():
        return {
            "status": "complete",
            "final_result": "completed",
            "messages": [
                AIMessage(content="Your order has been served! Your order is complete.")
            ],
        }
    return {
        "status": "serve_failed",
        "serve_retry_attempts": int(state["serve_retry_attempts"]) - 1,
        "messages": [AIMessage(content="Serving failed. Could not deliver the order.")],
    }


def serve_router(state: OrderState) -> Literal["serve_retry"]:
    if state["status"] == "complete":
        return END
    return "serve_retry"


def serve_retry(state: OrderState) -> dict:
    serve_attempts = int(state["serve_retry_attempts"]) - 1
    cook_attempts = int(state["cook_retry_attempts"])
    if cook_attempts > 0:
        return {
            "serve_retry_attempts": serve_attempts,
            "cook_retry_attempts": cook_attempts - 1,
            "status": "cook_retrying",
            "messages": [
                AIMessage(content="Retrying the cook before serving again...")
            ],
        }
    if serve_attempts > 0:
        return {
            "serve_retry_attempts": serve_attempts,
            "status": "serve_retrying",
            "messages": [AIMessage(content="Retrying serve...")],
        }
    return {
        "serve_retry_attempts": serve_attempts,
        "status": "serve_exhausted",
        "final_result": "ended-serve-exhausted",
        "messages": [
            AIMessage(
                content="Sorry, serving has exhausted all retry attempts. Ending the session."
            )
        ],
    }


def serve_retry_router(state: OrderState) -> Literal["cook", "serve", "apology_end"]:
    status = state["status"]
    if status == "cook_retrying":
        return "cook"
    if status == "serve_retrying":
        return "serve"
    return "apology_end"


def apology_end(state: OrderState) -> dict:
    reason = state["status"]
    if reason == "order_exhausted":
        message = "Sorry, we could not confirm your order after multiple attempts."
    elif reason == "cook_exhausted":
        message = "Sorry, we could not cook your order after retrying."
    elif reason == "serve_exhausted":
        message = "Sorry, we could not serve your order after retrying."
    else:
        message = "Sorry, your order could not be completed."
    return {
        "final_result": "ended",
        "messages": [AIMessage(content=message + " Ending the session.")],
    }


def build_graph():
    builder = StateGraph(OrderState)
    builder.add_node("extract_order", extract_order)
    builder.add_node("order_confirm", order_confirm)
    builder.add_node("prompt_user", prompt_user)
    builder.add_node("cook", cook)
    builder.add_node("serve", serve)
    builder.add_node("cook_retry", cook_retry)
    builder.add_node("serve_retry", serve_retry)
    builder.add_node("apology_end", apology_end)
    builder.add_edge(START, "extract_order")
    builder.add_conditional_edges(
        "extract_order",
        lambda state: END if state["status"] == "unrelated" else "order_confirm",
        {"order_confirm": "order_confirm", END: END},
    )
    builder.add_conditional_edges(
        "order_confirm",
        confirm_router,
        {"cook": "cook", "prompt_user": "prompt_user"},
    )
    builder.add_conditional_edges(
        "prompt_user",
        prompt_router,
        {
            "cook": "cook",
            "apology_end": "apology_end",
            "extract_order": "extract_order",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "cook",
        cook_router,
        {"serve": "serve", "cook_retry": "cook_retry"},
    )
    builder.add_conditional_edges(
        "cook_retry",
        cook_retry_router,
        {"cook": "cook", "apology_end": "apology_end"},
    )
    builder.add_conditional_edges(
        "serve",
        serve_router,
        {"serve_retry": "serve_retry", END: END},
    )
    builder.add_conditional_edges(
        "serve_retry",
        serve_retry_router,
        {"cook": "cook", "serve": "serve", "apology_end": "apology_end"},
    )
    builder.add_edge("apology_end", END)
    return builder.compile(checkpointer=MemorySaver())


def run_cli() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": "bookmenu-session-1"}}
    state = None
    printed = 0
    print("=== BookMenu AI Agent ===")
    print("Type your food order. Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye!")
            return
        if state is None:
            graph.update_state(
                config,
                {
                    "dish_name": "",
                    "required_quantity": 0,
                    "available_quantity": "",
                    "status": "",
                    "order_retry_attempts": 3,
                    "cook_retry_attempts": 2,
                    "serve_retry_attempts": 2,
                    "final_result": "",
                },
            )
            graph.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        else:
            graph.invoke(Command(resume=user_input), config)
        state = graph.get_state(config)
        for interrupt_info in state.interrupts:
            value = interrupt_info.value
            prompt = value.get("prompt") if isinstance(value, dict) else value
            print(f"Agent: {prompt}")
        new_messages = state.values["messages"][printed:]
        printed = len(state.values["messages"])
        for message in new_messages:
            if isinstance(message, HumanMessage):
                continue
            print(f"Agent: {message.content}")
        if state.next:
            print(f"(waiting for your reply at: {', '.join(state.next)})")
        else:
            print(f"[final_result: {state.values.get('final_result')}]")
            state = None


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
