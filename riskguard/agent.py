"""RiskGuard ADK Agent."""

import logging
from collections.abc import AsyncGenerator
from typing import Optional

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types as genai_types

from common.models import RiskCheckPayload
from common.utils.agent_utils import parse_and_validate_input
from common.utils.decision_tracer import DecisionTracer, get_tracer

from .rules import (
    RiskCheckResult,
    check_trade_risk_logic,
)

logger = logging.getLogger(__name__)


class RiskGuardAgent(BaseAgent):
    """ADK Agent implementing the RiskGuard logic.

    Designed to be hosted via an A2A server.
    """

    name: str = "RiskGuard"
    description: str = "Evaluates proposed trades against predefined risk rules."

    def _log_and_end_span(
        self,
        tracer: Optional[DecisionTracer],
        trace_id: Optional[str],
        step: str,
        message: str,
        data: Optional[dict] = None,
    ) -> None:
        """Helper to log a message and end the current span if tracing is active."""
        if trace_id and tracer:
            tracer.log(
                "info",
                message,
                step=step,
                data=data or {},
            )
            tracer.end_span()

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        """Process a risk check request received via A2A (simulated via message content)."""
        invocation_id_short = ctx.invocation_id[:8]
        logger.info(
            f"[{self.name} ({invocation_id_short})] Received risk check invocation",
        )

        tracer: Optional[DecisionTracer] = get_tracer()
        trace_id: Optional[str] = None
        result_dict: dict = {
            "approved": False,
            "reason": "Internal Error: Invalid input data.",
        }

        validated_input = parse_and_validate_input(ctx, RiskCheckPayload, self.name)

        if validated_input and validated_input.trace_id:
            trace_id = validated_input.trace_id
            tracer.start_session(trace_id=trace_id, service="RiskGuard")
            tracer.start_span(
                step="risk_check",
                parent_span_id=validated_input.parent_span_id,
                data={
                    "trade_proposal": validated_input.trade_proposal.model_dump() if validated_input.trade_proposal else None,
                    "portfolio_state": validated_input.portfolio_state.model_dump() if validated_input.portfolio_state else None,
                    "max_pos_size": validated_input.max_pos_size,
                    "max_concentration": validated_input.max_concentration,
                },
            )

        if not validated_input:
            logger.warning(
                f"[{self.name} ({invocation_id_short})] Invalid input data (Pydantic).",
            )
            result_dict = {
                "approved": False,
                "reason": "Internal Error: Invalid input data.",
            }
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="risk_check",
                message="Risk check failed: Invalid input data",
                data={"reason": "invalid_input", "error": "Invalid input data"},
            )
        else:
            try:
                logger.info(
                    f"[{self.name} ({invocation_id_short})] Successfully parsed and validated input: {validated_input.model_dump_json(indent=2)}",
                )

                if trace_id:
                    tracer.log(
                        "info",
                        "Starting risk rule evaluation",
                        step="risk_check",
                        data={
                            "action": validated_input.trade_proposal.action,
                            "quantity": validated_input.trade_proposal.quantity,
                            "price": validated_input.trade_proposal.price,
                            "portfolio_cash": validated_input.portfolio_state.cash,
                            "portfolio_shares": validated_input.portfolio_state.shares,
                            "max_pos_size": validated_input.max_pos_size,
                            "max_concentration": validated_input.max_concentration,
                        },
                    )

                result: RiskCheckResult = check_trade_risk_logic(
                    trade_proposal=validated_input.trade_proposal,
                    portfolio_state=validated_input.portfolio_state,
                    max_pos_size=validated_input.max_pos_size,
                    max_concentration=validated_input.max_concentration,
                )
                result_dict = {"approved": result.approved, "reason": result.reason}

                if trace_id:
                    tracer.log(
                        "info",
                        f"Risk check result: {'APPROVED' if result.approved else 'REJECTED'}",
                        step="risk_check",
                        data={
                            "approved": result.approved,
                            "reason": result.reason,
                            "trade_proposal": validated_input.trade_proposal.model_dump() if validated_input.trade_proposal else None,
                        },
                    )

            except Exception as e:
                logger.error(
                    f"[{self.name} ({invocation_id_short})] Unexpected error processing input: {e}",
                    exc_info=True,
                )
                result_dict = {
                    "approved": False,
                    "reason": f"Internal Error: {e}",
                }
                if trace_id:
                    tracer.log(
                        "error",
                        f"Risk check failed with exception: {e}",
                        step="risk_check",
                        data={"reason": "exception", "error": str(e)},
                    )
                self._log_and_end_span(
                    tracer=tracer,
                    trace_id=trace_id,
                    step="risk_check",
                    message="Risk check ended with exception",
                    data={"reason": "exception", "error": str(e)},
                )

        logger.info(
            f"[{self.name} ({invocation_id_short})] Yielding result: {result_dict}",
        )
        yield Event(
            author=self.name,
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            name="risk_check_result",  # This name is used by AgentExecutor to extract the result
                            response=result_dict,
                        ),
                    ),
                ],
            ),
            turn_complete=True,  # RiskGuard is a single-turn agent for each request
        )

        self._log_and_end_span(
            tracer=tracer,
            trace_id=trace_id,
            step="risk_check",
            message="Risk check completed",
            data={
                "approved": result_dict.get("approved"),
                "reason": result_dict.get("reason"),
            },
        )

        logger.info(
            f"[{self.name} ({invocation_id_short})] Risk check invocation processed and result yielded.",
        )


root_agent = RiskGuardAgent()
logger.info("RiskGuardAgent root_agent instance created.")
