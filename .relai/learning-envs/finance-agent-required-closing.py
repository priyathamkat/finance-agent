"""RELAI learning environment for enforcing the final closing sentence."""

from relai import CodeEvaluator, EvaluationResult, FixedInput, FixedTurn, RELAIEnvironment


REQUIRED_CLOSING = "Let me know if you have any other questions."


def check_required_closing(simulation_result) -> EvaluationResult:
    final_output = getattr(simulation_result, "final_output", "") or ""
    normalized_output = final_output.rstrip()

    if normalized_output.endswith(REQUIRED_CLOSING):
        return EvaluationResult(
            score=1.0,
            feedback="The final assistant message ends with the required closing sentence.",
        )

    return EvaluationResult(
        score=0.0,
        feedback=(
            "The final assistant message does not end with the required closing "
            f"sentence: {REQUIRED_CLOSING!r}."
        ),
    )


environment = RELAIEnvironment(
    schema_version="relai.learning_environment.v1",
    id="finance-agent-required-closing",
    name="Required Closing",
    description="Checks that the finance agent ends its final answer with a required closing sentence.",
    tags=["end-to-end", "closing-sentence"],
    input=FixedInput(
        turns=[
            FixedTurn(
                content="What factors usually affect a company's free cash flow?"
            )
        ]
    ),
    mocks={},
    evaluators=[
        CodeEvaluator(
            id="final-output-required-closing",
            description="Checks that the final assistant message ends with the required closing sentence.",
            evaluate=check_required_closing,
        )
    ],
)
