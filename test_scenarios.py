from langgraph.types import Command

import bookmenu_Project as rp


def run_case(name, steps, cook_queue, serve_queue, expected_final):
    rp._COOK_QUEUE = list(cook_queue)
    rp._SERVE_QUEUE = list(serve_queue)
    graph = rp.build_graph()
    config = {"configurable": {"thread_id": name}}

    print(f"===== {name} =====")
    for kind, text in steps:
        if kind == "user":
            graph.invoke(rp.initial_state(text), config)
        else:
            graph.invoke(Command(resume=text), config)

        state = graph.get_state(config)
        for interrupt_info in state.interrupts:
            value = interrupt_info.value
            prompt = value.get("prompt") if isinstance(value, dict) else value
            print(f"  [interrupt] {prompt}")
        print(
            f"  step={kind!r} text={text!r} "
            f"next={state.next} final={state.values.get('final_result')!r}"
        )

    final_result = graph.get_state(config).values.get("final_result")
    print(f"  >>> FINAL: {final_result!r}\n")
    assert final_result == expected_final, (
        f"{name} expected {expected_final!r}, got {final_result!r}"
    )


run_case(
    "TC1",
    [
        ("user", "what is the weather today?"),
        ("user", "6 paneer butter masala"),
        ("resume", "reorder"),
        ("resume", "6 masala dosa"),
        ("resume", "reorder"),
        ("resume", "6 dal makhani"),
        ("resume", "reorder"),
        ("resume", "6 chicken tikka"),
    ],
    cook_queue=[],
    serve_queue=[],
    expected_final="ended-order-exhausted",
)

run_case(
    "TC2",
    [("user", "2 veg biryani")],
    cook_queue=[False, True, True],
    serve_queue=[False, True],
    expected_final="completed",
)

run_case(
    "TC3",
    [
        ("user", "6 paneer butter masala"),
        ("resume", "reorder"),
        ("resume", "2 veg biryani"),
    ],
    cook_queue=[False, True, True],
    serve_queue=[False, False],
    expected_final="ended-serve-exhausted",
)
