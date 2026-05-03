"""AlphaBot ADK Agent."""

import logging
import uuid
from collections.abc import AsyncGenerator
from typing import List, Optional

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.tools import BaseTool, ToolContext
from google.genai import types as genai_types

from common.config import (
    DEFAULT_TICKER,
)
from common.models import AlphaBotTaskPayload, PortfolioState
from common.utils.agent_utils import parse_and_validate_input
from common.utils.decision_tracer import DecisionTracer, get_tracer
from common.utils.indicators import calculate_sma

from .a2a_risk_tool import A2ARiskCheckTool

logger = logging.getLogger(__name__)


class AlphaBotAgent(BaseAgent):
    """ADK Agent implementing the AlphaBot trading logic."""

    ticker: Optional[str] = None
    tools: Optional[List[BaseTool]] = None

    def __init__(
        self,
        stock_ticker: str = DEFAULT_TICKER,
        agent_name: str = "AlphaBot",
        **kwargs,
    ):
        """Initialize the AlphaBotAgent."""
        a2a_tool = A2ARiskCheckTool()
        agent_description = (
            "AlphaBot agent using SMA crossover strategy with A2A risk checks."
        )
        super().__init__(
            name=agent_name,
            description=agent_description,
            **kwargs,
        )
        self.tools = [a2a_tool]
        self.ticker = stock_ticker
        logger.debug(f"[{self.name}] Initialized with ticker: {self.ticker}")

    def _calculate_indicators(
        self,
        historical_prices: List[float],
        short_period: int,
        long_period: int,
        invocation_id: str,
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """Calculate current and previous short/long SMAs."""
        logger.debug(
            f"[{self.name} ({invocation_id[:8]})] Calculating indicators with "
            f"short_period={short_period}, long_period={long_period}. "
            f"Historical prices count: {len(historical_prices)}.",
        )

        sma_short = calculate_sma(historical_prices, short_period)
        sma_long = calculate_sma(historical_prices, long_period)

        prev_sma_short = None
        prev_sma_long = None

        if len(historical_prices) > 1:
            previous_prices = historical_prices[:-1]
            if len(previous_prices) >= short_period:
                prev_sma_short = calculate_sma(previous_prices, short_period)
            if len(previous_prices) >= long_period:
                prev_sma_long = calculate_sma(previous_prices, long_period)

        logger.info(
            f"[{self.name} ({invocation_id[:8]})] SMAs: CurrShort={sma_short if sma_short is not None else 'N/A'}, "
            f"CurrLong={sma_long if sma_long is not None else 'N/A'}, "
            f"PrevShort={prev_sma_short if prev_sma_short is not None else 'N/A'}, "
            f"PrevLong={prev_sma_long if prev_sma_long is not None else 'N/A'}",
        )
        return sma_short, sma_long, prev_sma_short, prev_sma_long

    def _generate_signal(
        self,
        sma_short: float | None,
        sma_long: float | None,
        prev_sma_short: float | None,
        prev_sma_long: float | None,
        invocation_id: str,
    ) -> str | None:
        """Generate BUY/SELL signal based on SMA crossover."""
        logger.debug(f"[{self.name} ({invocation_id[:8]})] Generating signal...")
        if (
            sma_short is None
            or sma_long is None
            or prev_sma_short is None
            or prev_sma_long is None
        ):
            logger.info(
                f"[{self.name} ({invocation_id[:8]})] Not enough history for signal generation (one or more SMAs are None).",
            )
            return None

        buy_cond1 = prev_sma_short <= prev_sma_long
        buy_cond2 = sma_short > sma_long
        logger.info(
            f"[{self.name} ({invocation_id[:8]})] BUY Check: (Prev Short {prev_sma_short:.2f} <= Prev Long {prev_sma_long:.2f}) = {buy_cond1}, "
            f"(Curr Short {sma_short:.2f} > Curr Long {sma_long:.2f}) = {buy_cond2}",
        )
        if buy_cond1 and buy_cond2:
            logger.info(
                f"[{self.name} ({invocation_id[:8]})] +++ BUY SIGNAL DETECTED +++",
            )
            return "BUY"

        sell_cond1 = prev_sma_short >= prev_sma_long
        sell_cond2 = sma_short < sma_long
        logger.info(
            f"[{self.name} ({invocation_id[:8]})] SELL Check: (Prev Short {prev_sma_short:.2f} >= Prev Long {prev_sma_long:.2f}) = {sell_cond1}, "
            f"(Curr Short {sma_short:.2f} < Curr Long {sma_long:.2f}) = {sell_cond2}",
        )
        if sell_cond1 and sell_cond2:
            logger.info(
                f"[{self.name} ({invocation_id[:8]})] --- SELL SIGNAL DETECTED ---",
            )
            return "SELL"

        logger.info(
            f"[{self.name} ({invocation_id[:8]})] No crossover signal conditions met.",
        )
        return None

    def _determine_trade_proposal(
        self,
        signal: Optional[str],
        should_be_long: bool,
        portfolio_state: PortfolioState,
        current_price: float,
        trade_quantity: int,
        last_rejected_trade: Optional[dict],
    ) -> Optional[dict]:
        """Determine the trade proposal based on signal and current state."""
        trade_proposal = None
        ticker = self.ticker or DEFAULT_TICKER

        if signal == "BUY" and not should_be_long:
            trade_proposal = {
                "action": "BUY",
                "ticker": ticker,
                "quantity": trade_quantity,
                "price": current_price,
            }

        elif signal == "SELL" and should_be_long:
            # Prevent selling more shares than available
            if trade_quantity > portfolio_state.shares:
                logger.warning(
                    f"SELL signal ignored: Trade quantity ({trade_quantity}) "
                    f"exceeds available shares ({portfolio_state.shares}).",
                )
                return None

            trade_proposal = {
                "action": "SELL",
                "ticker": ticker,
                "quantity": trade_quantity,
                "price": current_price,
            }

        # If a new proposal was generated, check if it's the same as the last rejected one.
        if trade_proposal and trade_proposal == last_rejected_trade:
            logger.info(
                f"Signal to {signal} ignored as it matches a recently rejected trade.",
            )
            return None

        return trade_proposal

    async def _perform_risk_check(
        self,
        trade_proposal: dict,
        portfolio_state: PortfolioState,
        risk_params: dict,
        ctx: InvocationContext,
    ) -> dict | None:
        """Call the A2A Risk Check tool and returns the result."""
        invocation_id_short = ctx.invocation_id[:8]
        logger.info(
            f"[{self.name} ({invocation_id_short})] Performing A2A Risk Check for trade: {trade_proposal}",
        )

        tool_args = {
            "trade_proposal": trade_proposal,
            "portfolio_state": portfolio_state.model_dump(),
            "risk_params": risk_params,
        }
        logger.debug(
            f"[{self.name} ({invocation_id_short})] A2A Tool Args: {tool_args}",
        )

        a2a_risk_tool_instance = None
        if self.tools is not None:
            a2a_risk_tool_instance = next(
                (t for t in self.tools if isinstance(t, A2ARiskCheckTool)),
                None,
            )

        if not a2a_risk_tool_instance:
            logger.error(
                f"[{self.name} ({invocation_id_short})] ERROR - A2A Risk check tool not found.",
            )
            return {
                "approved": False,
                "reason": "Internal Error: Risk check tool misconfiguration.",
            }

        adk_tool_context = ToolContext(
            invocation_context=ctx,
            function_call_id=f"risk_check_{invocation_id_short}_{uuid.uuid4().hex[:4]}",
        )
        logger.debug(
            f"[{self.name} ({invocation_id_short})] Created ToolContext for A2A tool call: {adk_tool_context.function_call_id}",
        )

        tool_event = await a2a_risk_tool_instance.run_async(
            args=tool_args,
            tool_context=adk_tool_context,
        )

        risk_result = None
        logger.debug(
            f"[{self.name} ({invocation_id_short})] Received event from A2A tool: {tool_event.author}",
        )
        if tool_event.author == a2a_risk_tool_instance.name:
            if hasattr(tool_event, "get_function_responses") and callable(
                tool_event.get_function_responses,
            ):
                response_parts = tool_event.get_function_responses()
                if response_parts:
                    risk_result = response_parts[0].response
                    logger.info(
                        f"[{self.name} ({invocation_id_short})] Extracted risk result: {risk_result}",
                    )
                else:
                    logger.warning(
                        f"[{self.name} ({invocation_id_short})] Warning - Event from {tool_event.author} did not contain FunctionResponse parts.",
                    )
            else:
                logger.warning(
                    f"[{self.name} ({invocation_id_short})] Warning - Event from {tool_event.author} does not have 'get_function_responses' or it's not callable.",
                )
        else:
            logger.debug(
                f"[{self.name} ({invocation_id_short})] Received intermediate/other event from author: {tool_event.author}",
            )

        if risk_result is None:
            logger.error(
                f"[{self.name} ({invocation_id_short})] Did not receive a valid result from A2A RiskGuard tool after iterating.",
            )
            return {
                "approved": False,
                "reason": "A2A Error: No response from RiskGuard tool.",
            }
        return risk_result

    def _process_risk_result(
        self,
        risk_result: dict,
        trade_proposal: dict,
        signal: str,
        invocation_id: str,
    ) -> Event:
        """Process the risk check result and creates the final event with state_delta."""
        invocation_id_short = invocation_id[:8]
        logger.info(
            f"[{self.name} ({invocation_id_short})] Processing risk result={risk_result}, "
            f"trade_proposal={trade_proposal}, Original signal='{signal}'",
        )
        approved = risk_result.get("approved", False)
        reason = risk_result.get("reason", "No reason provided.")

        state_delta_content = {}
        new_should_be_long_value = None

        if approved:
            logger.info(
                f"[{self.name} ({invocation_id_short})] Trade APPROVED by RiskGuard. Reason: {reason}",
            )
            if signal == "BUY":
                new_should_be_long_value = True
            elif signal == "SELL":
                new_should_be_long_value = False

            if new_should_be_long_value is not None:
                state_delta_content["should_be_long"] = new_should_be_long_value
                logger.debug(
                    f"[{self.name} ({invocation_id_short})] Setting 'should_be_long' in state_delta to: {new_should_be_long_value}",
                )
            state_delta_content["approved_trade"] = trade_proposal
            final_event_text = f"Trade Approved (A2A): {reason}"
        else:
            logger.info(
                f"[{self.name} ({invocation_id_short})] Trade REJECTED by RiskGuard. Reason: {reason}",
            )
            # Persist the rejected trade proposal to prevent immediate re-proposal.
            state_delta_content["rejected_trade_proposal"] = trade_proposal
            # Do NOT update should_be_long, as the intended state was not achieved.
            final_event_text = f"Trade Rejected (A2A): {reason}"

        logger.info(
            f"[{self.name} ({invocation_id_short})] Final state_delta to be emitted: {state_delta_content}",
        )
        return Event(
            author=self.name,
            content=genai_types.Content(
                parts=[genai_types.Part(text=final_event_text)],
            ),
            actions=EventActions(state_delta=state_delta_content),
            turn_complete=True,
        )

    def _log_and_end_span(
        self,
        tracer: DecisionTracer,
        trace_id: Optional[str],
        step: str,
        day: Optional[int],
        message: str,
        data: Optional[dict] = None,
    ) -> None:
        """Helper to log a message and end the current span if tracing is active.

        This ensures consistent handling of early returns across all code paths.
        """
        if trace_id:
            tracer.log(
                "info",
                message,
                step=step,
                day=day,
                data=data or {},
            )
            tracer.end_span()

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        invocation_id_short = ctx.invocation_id[:8]
        logger.info(
            f"[{self.name} ({invocation_id_short})] >>> Invocation START. Session ID: {ctx.session.id} <<<",
        )

        current_should_be_long = ctx.session.state.get("should_be_long", False)
        last_rejected_trade = ctx.session.state.get("rejected_trade_proposal")
        logger.info(
            f"[{self.name} ({invocation_id_short})] Initial 'should_be_long' from session state: {current_should_be_long}",
        )

        tracer: DecisionTracer = get_tracer()
        trace_id: Optional[str] = None
        day: Optional[int] = None
        sma_short: Optional[float] = None
        sma_long: Optional[float] = None
        prev_sma_short: Optional[float] = None
        prev_sma_long: Optional[float] = None
        signal: Optional[str] = None

        validated_input = parse_and_validate_input(ctx, AlphaBotTaskPayload, self.name)
        if validated_input is None:
            logger.warning(
                f"[{self.name} ({invocation_id_short})] Invalid input data (Pydantic). Yielding error event.",
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[
                        genai_types.Part(
                            text="Error: Invalid input data structure or values.",
                        ),
                    ],
                ),
                turn_complete=True,
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (Invalid Input) <<<",
            )
            return

        historical_prices = validated_input.historical_prices
        current_price = validated_input.current_price
        portfolio_state = validated_input.portfolio_state
        short_sma_period = validated_input.short_sma_period
        long_sma_period = validated_input.long_sma_period
        trade_quantity = validated_input.trade_quantity
        day = validated_input.day
        trace_id = validated_input.trace_id
        parent_span_id = validated_input.parent_span_id

        if trace_id:
            tracer.start_session(trace_id=trace_id, service="AlphaBot")
            tracer.start_span(
                step="alphabot_decision",
                day=day,
                parent_span_id=parent_span_id,
                data={
                    "current_price": current_price,
                    "portfolio_cash": portfolio_state.cash,
                    "portfolio_shares": portfolio_state.shares,
                    "short_sma_period": short_sma_period,
                    "long_sma_period": long_sma_period,
                    "trade_quantity": trade_quantity,
                },
            )

        risk_params_for_tool = {
            "riskguard_url": validated_input.riskguard_url,
            "max_pos_size": validated_input.max_pos_size,
            "max_concentration": validated_input.max_concentration,
            "trace_id": trace_id,
            "parent_span_id": tracer.get_current_span_id() if trace_id else None,
        }

        if not historical_prices or current_price is None:
            logger.warning(
                f"[{self.name} ({invocation_id_short})] Insufficient market data. Yielding event.",
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[
                        genai_types.Part(
                            text="No signal due to insufficient market data.",
                        ),
                    ],
                ),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: Insufficient market data",
                data={"reason": "insufficient_market_data"},
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (Insufficient Market Data) <<<",
            )
            return

        tracer.log(
            "info",
            "Calculating SMA indicators",
            step="sma_calculation",
            day=day,
            data={
                "short_period": short_sma_period,
                "long_period": long_sma_period,
                "historical_prices_count": len(historical_prices),
            },
        ) if trace_id else None

        sma_short, sma_long, prev_sma_short, prev_sma_long = self._calculate_indicators(
            historical_prices,
            short_sma_period,
            long_sma_period,
            ctx.invocation_id,
        )

        if sma_short is None or sma_long is None:
            logger.info(
                f"[{self.name} ({invocation_id_short})] Not enough history for current SMAs. Yielding event.",
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[genai_types.Part(text="No signal yet (calculating SMAs).")],
                ),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: Not enough history for SMAs",
                data={
                    "reason": "insufficient_history_for_sma",
                    "sma_short": sma_short,
                    "sma_long": sma_long,
                },
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (Not enough history for SMAs) <<<",
            )
            return

        tracer.log(
            "info",
            "SMA calculation complete",
            step="sma_calculation",
            day=day,
            data={
                "sma_short": sma_short,
                "sma_long": sma_long,
                "prev_sma_short": prev_sma_short,
                "prev_sma_long": prev_sma_long,
            },
        ) if trace_id else None

        tracer.log(
            "info",
            "Generating trading signal",
            step="signal_generation",
            day=day,
            data={
                "sma_short": sma_short,
                "sma_long": sma_long,
                "prev_sma_short": prev_sma_short,
                "prev_sma_long": prev_sma_long,
            },
        ) if trace_id else None

        signal = self._generate_signal(
            sma_short,
            sma_long,
            prev_sma_short,
            prev_sma_long,
            ctx.invocation_id,
        )

        if signal == "SELL" and current_should_be_long and portfolio_state.shares == 0:
            logger.warning(
                f"[{self.name} ({invocation_id_short})] State Correction: SELL Signal, 'should_be_long' is True (from session), but no shares held. Correcting state.",
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[
                        genai_types.Part(
                            text="State correction: Position was long as per session state, but no shares held on SELL signal. Corrected to flat/not long.",
                        ),
                    ],
                ),
                actions=EventActions(state_delta={"should_be_long": False}),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: State correction applied",
                data={
                    "reason": "state_correction",
                    "signal": signal,
                    "should_be_long": current_should_be_long,
                    "shares_held": portfolio_state.shares,
                },
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (State Corrected) <<<",
            )
            return

        if signal is None:
            reason_no_signal = (
                "Not enough history for previous SMAs"
                if (prev_sma_short is None or prev_sma_long is None)
                and (sma_short is not None and sma_long is not None)
                else "Conditions not met"
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] No signal generated. Reason: {reason_no_signal}. Yielding event.",
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[genai_types.Part(text=f"No signal ({reason_no_signal}).")],
                ),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: No signal generated",
                data={
                    "reason": "no_signal",
                    "reason_detail": reason_no_signal,
                    "sma_short": sma_short,
                    "sma_long": sma_long,
                    "prev_sma_short": prev_sma_short,
                    "prev_sma_long": prev_sma_long,
                },
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (No Signal) <<<",
            )
            return

        tracer.log(
            "info",
            f"Signal generated: {signal}",
            step="signal_generation",
            day=day,
            data={
                "signal": signal,
                "sma_short": sma_short,
                "sma_long": sma_long,
                "prev_sma_short": prev_sma_short,
                "prev_sma_long": prev_sma_long,
            },
        ) if trace_id else None

        tracer.log(
            "info",
            "Determining trade proposal",
            step="trade_proposal",
            day=day,
            data={
                "signal": signal,
                "should_be_long": current_should_be_long,
                "last_rejected_trade": last_rejected_trade,
            },
        ) if trace_id else None

        trade_proposal = self._determine_trade_proposal(
            signal=signal,
            should_be_long=current_should_be_long,
            portfolio_state=portfolio_state,
            current_price=current_price,
            trade_quantity=trade_quantity,
            last_rejected_trade=last_rejected_trade,
        )

        if not trade_proposal:
            reason_no_trade = (
                "Signal generated, but no trade action needed based on current state or recent rejections."
                if signal
                else "No signal generated."
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[genai_types.Part(text=reason_no_trade)],
                ),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: No trade proposal",
                data={
                    "reason": "no_trade_proposal",
                    "reason_detail": reason_no_trade,
                    "signal": signal,
                    "should_be_long": current_should_be_long,
                    "last_rejected_trade": last_rejected_trade,
                },
            )
            return

        tracer.log(
            "info",
            f"Trade proposal generated: {trade_proposal}",
            step="trade_proposal",
            day=day,
            data={
                "trade_proposal": trade_proposal,
            },
        ) if trace_id else None

        logger.info(
            f"[{self.name} ({invocation_id_short})] Trade proposal generated: {trade_proposal}. Yielding informational event before risk check.",
        )
        yield Event(
            author=self.name,
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        text=f"Proposing {trade_proposal['action']} {trade_proposal['quantity']} {trade_proposal['ticker']} @ ${trade_proposal['price']:.2f} (pending A2A Risk Check)",
                    ),
                ],
            ),
        )

        tracer.log(
            "info",
            "Performing risk check via RiskGuard",
            step="risk_check",
            day=day,
            data={
                "trade_proposal": trade_proposal,
                "riskguard_url": validated_input.riskguard_url,
                "max_pos_size": validated_input.max_pos_size,
                "max_concentration": validated_input.max_concentration,
            },
        ) if trace_id else None

        risk_result = None
        try:
            risk_result = await self._perform_risk_check(
                trade_proposal,
                portfolio_state,
                risk_params_for_tool,
                ctx,
            )
        except Exception as e:
            logger.error(
                f"[{self.name} ({invocation_id_short})] Error during risk check tool call: {e}",
                exc_info=True,
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[genai_types.Part(text="Error during risk check.")],
                ),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: Risk check error",
                data={
                    "reason": "risk_check_error",
                    "error": str(e),
                    "trade_proposal": trade_proposal,
                },
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (Risk Check Error) <<<",
            )
            return

        if risk_result is None:
            logger.error(
                f"[{self.name} ({invocation_id_short})] Risk check returned None unexpectedly. Yielding error event.",
            )
            yield Event(
                author=self.name,
                content=genai_types.Content(
                    parts=[
                        genai_types.Part(
                            text="Trade proposal failed (no A2A risk response).",
                        ),
                    ],
                ),
                turn_complete=True,
            )
            self._log_and_end_span(
                tracer=tracer,
                trace_id=trace_id,
                step="alphabot_decision",
                day=day,
                message="Decision ended: No risk response",
                data={
                    "reason": "no_risk_response",
                    "trade_proposal": trade_proposal,
                },
            )
            logger.info(
                f"[{self.name} ({invocation_id_short})] >>> Invocation END (Null Risk Result) <<<",
            )
            return

        tracer.log(
            "info",
            f"Risk check result: {'APPROVED' if risk_result.get('approved') else 'REJECTED'}",
            step="risk_check",
            day=day,
            data={
                "approved": risk_result.get("approved"),
                "reason": risk_result.get("reason"),
                "trade_proposal": trade_proposal,
            },
        ) if trace_id else None

        final_event = self._process_risk_result(
            risk_result,
            trade_proposal,
            signal,
            ctx.invocation_id,
        )
        logger.info(
            f"[{self.name} ({invocation_id_short})] Yielding final event: {final_event.content.parts[0].text if final_event.content and final_event.content.parts else 'No Content'}, StateDelta: {final_event.actions.state_delta if final_event.actions else 'No Actions'}",
        )

        if trace_id:
            tracer.log(
                "info",
                "Final decision made",
                step="final_decision",
                day=day,
                data={
                    "risk_approved": risk_result.get("approved"),
                    "risk_reason": risk_result.get("reason"),
                    "trade_action": signal,
                    "trade_proposal": trade_proposal,
                    "sma_short": sma_short,
                    "sma_long": sma_long,
                },
            )

        yield final_event

        self._log_and_end_span(
            tracer=tracer,
            trace_id=trace_id,
            step="alphabot_decision",
            day=day,
            message="Decision cycle completed",
            data={
                "result": "completed",
                "risk_approved": risk_result.get("approved"),
                "trade_action": signal,
            },
        )

        logger.info(
            f"[{self.name} ({invocation_id_short})] >>> Invocation END (Processed) <<<",
        )


root_agent = AlphaBotAgent()
logger.info(
    "AlphaBot root_agent instance created. State 'should_be_long' will be managed via ADK session.",
)
