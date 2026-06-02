from __future__ import annotations

from agents import Runner
from finance_agent.agent import build_agent
from relai_simulator.adapter_contract import AgentAdapter, AgentTurnResult


class FinanceAgentAdapter:
    def __init__(self) -> None:
        self._agent = build_agent()
        self.agent_or_tools = self._agent
        self._history: list = []

    async def run_turn(self, user_message: str) -> AgentTurnResult:
        if self._history:
            agent_input: object = self._history + [{"role": "user", "content": user_message}]
        else:
            agent_input = user_message
        result = await Runner.run(self._agent, input=agent_input)
        self._history = result.to_input_list()
        return AgentTurnResult(assistant_message=str(result.final_output))


def build_agent_adapter() -> AgentAdapter:
    return FinanceAgentAdapter()
