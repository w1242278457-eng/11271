"""Decision tracing utility for transparent agent decision-making.

This module provides a lightweight, dependency-free way to trace and log
the complete decision flow across Simulator, AlphaBot, and RiskGuard.

Key features:
- No external dependencies (uses only Python standard library)
- Structured JSON logging format
- Trace ID propagation across services via optional payload fields
- Span-based call chain visualization
- Context-aware logging within the same service/thread

Usage:
    from common.utils.decision_tracer import DecisionTracer, trace_span

    # Initialize with trace_id (at Simulator entry point)
    tracer = DecisionTracer.get_instance()
    tracer.start_session(trace_id="my-session-123", service="Simulator")

    # Create a span for a specific step
    with trace_span(step="calculate_sma", day=5, data={"prices": [...]}):
        # do work...
        tracer.log("info", "SMA calculated", data={"sma_short": 100.5})

    # Or use manually
    span_id = tracer.start_span(step="generate_signal")
    tracer.log("debug", "Checking crossover conditions")
    tracer.end_span(span_id)
"""

import contextvars
import json
import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

_current_trace_context: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "current_trace_context",
    default=None,
)


class DecisionTracer:
    """A singleton tracer for decision process observability.

    This class provides structured logging with trace_id and span_id
    to correlate decision steps across multiple services.

    Attributes:
        _instance: The singleton instance.
        _logger: The underlying Python logger.
        _trace_id: The current trace ID (set at session start).
        _service_name: The name of the current service (Simulator/AlphaBot/RiskGuard).
        _span_stack: Stack of active spans for nesting.
    """

    _instance: Optional["DecisionTracer"] = None
    _logger: logging.Logger
    _trace_id: Optional[str] = None
    _service_name: str = "Unknown"
    _span_stack: list = []

    def __new__(cls) -> "DecisionTracer":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self) -> None:
        """Initialize the tracer with a dedicated logger."""
        self._logger = logging.getLogger("DecisionTracer")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(message)s")
            handler.setFormatter(formatter)
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

    @classmethod
    def get_instance(cls) -> "DecisionTracer":
        """Get the singleton instance of DecisionTracer."""
        return cls()

    def set_level(self, level: int) -> None:
        """Set the logging level.

        Args:
            level: Logging level (e.g., logging.DEBUG, logging.INFO).
        """
        self._logger.setLevel(level)

    def start_session(
        self,
        trace_id: Optional[str] = None,
        service: str = "Unknown",
    ) -> str:
        """Start a new tracing session.

        This should be called at the entry point of each service.
        If trace_id is provided, it will be used (for cross-service propagation).
        If not, a new trace_id will be generated.

        Args:
            trace_id: Optional trace ID from upstream service.
            service: Name of the current service (Simulator/AlphaBot/RiskGuard).

        Returns:
            The trace_id being used for this session.
        """
        self._trace_id = trace_id or f"trace-{uuid.uuid4().hex[:12]}"
        self._service_name = service
        self._span_stack = []

        self._log_structured(
            level=logging.INFO,
            step="session_start",
            message=f"Session started in service: {service}",
            data={"service": service},
        )
        return self._trace_id

    def end_session(self, data: Optional[Dict[str, Any]] = None) -> None:
        """End the current tracing session.

        Args:
            data: Optional additional data to log with session end.
        """
        self._log_structured(
            level=logging.INFO,
            step="session_end",
            message="Session ended",
            data=data or {},
        )
        self._trace_id = None
        self._span_stack = []

    def get_trace_id(self) -> Optional[str]:
        """Get the current trace ID.

        Returns:
            The current trace_id, or None if no session is active.
        """
        return self._trace_id

    def get_current_span_id(self) -> Optional[str]:
        """Get the ID of the currently active span (top of stack).

        Returns:
            The current span_id, or None if no span is active.
        """
        if self._span_stack:
            return self._span_stack[-1]["span_id"]
        return None

    def start_span(
        self,
        step: str,
        day: Optional[int] = None,
        data: Optional[Dict[str, Any]] = None,
        parent_span_id: Optional[str] = None,
    ) -> str:
        """Start a new span representing a logical step in the decision process.

        Spans can be nested. The current top of the span stack becomes
        the parent of the new span, unless parent_span_id is explicitly provided.

        Args:
            step: Name of the step (e.g., "calculate_sma", "risk_check").
            day: Optional simulation day number for context.
            data: Optional additional data about this span.
            parent_span_id: Optional explicit parent span ID (for cross-service calls).

        Returns:
            The new span_id.
        """
        span_id = f"span-{uuid.uuid4().hex[:8]}"

        if parent_span_id is None and self._span_stack:
            parent_span_id = self._span_stack[-1]["span_id"]

        span_info = {
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "step": step,
            "start_time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "day": day,
            "data": data or {},
        }

        self._span_stack.append(span_info)

        self._log_structured(
            level=logging.DEBUG,
            step=step,
            message=f"Span started: {step}",
            data={"span_start": True, **(data or {})},
            span_id=span_id,
            parent_span_id=parent_span_id,
            day=day,
        )

        return span_id

    def end_span(
        self,
        span_id: Optional[str] = None,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        """End a span.

        If span_id is provided, ends that specific span (and any children).
        If not provided, ends the most recently started span (top of stack).

        Args:
            span_id: Optional specific span to end.
            result: Optional result data to log with span completion.
        """
        if not self._span_stack:
            return

        if span_id:
            while self._span_stack and self._span_stack[-1]["span_id"] != span_id:
                self._span_stack.pop()
            if not self._span_stack:
                return

        span_info = self._span_stack.pop()
        span_info["end_time"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

        self._log_structured(
            level=logging.DEBUG,
            step=span_info["step"],
            message=f"Span ended: {span_info['step']}",
            data={
                "span_end": True,
                "start_time": span_info["start_time"],
                "end_time": span_info["end_time"],
                **(result or {}),
            },
            span_id=span_info["span_id"],
            parent_span_id=span_info["parent_span_id"],
            day=span_info.get("day"),
        )

    def log(
        self,
        level: str,
        message: str,
        step: Optional[str] = None,
        day: Optional[int] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log a message within the current tracing context.

        Args:
            level: Log level ("debug", "info", "warning", "error").
            message: Human-readable log message.
            step: Optional step name (uses current span's step if not provided).
            day: Optional day number.
            data: Optional structured data to include.
        """
        level_map = {
            "debug": logging.DEBUG,
            "info": logging.INFO,
            "warning": logging.WARNING,
            "warn": logging.WARNING,
            "error": logging.ERROR,
        }
        log_level = level_map.get(level.lower(), logging.INFO)

        current_span = self._span_stack[-1] if self._span_stack else None
        current_step = step or (current_span["step"] if current_span else "unknown")
        current_day = day if day is not None else (current_span["day"] if current_span else None)

        self._log_structured(
            level=log_level,
            step=current_step,
            message=message,
            data=data or {},
            span_id=current_span["span_id"] if current_span else None,
            parent_span_id=current_span["parent_span_id"] if current_span else None,
            day=current_day,
        )

    def _log_structured(
        self,
        level: int,
        step: str,
        message: str,
        data: Dict[str, Any],
        span_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        day: Optional[int] = None,
    ) -> None:
        """Internal method to create and emit structured log entry.

        Args:
            level: Logging level.
            step: Step name.
            message: Human-readable message.
            data: Structured data.
            span_id: Current span ID.
            parent_span_id: Parent span ID.
            day: Day number.
        """
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "trace_id": self._trace_id,
            "service": self._service_name,
            "level": logging.getLevelName(level),
            "step": step,
            "message": message,
        }

        if span_id:
            log_entry["span_id"] = span_id
        if parent_span_id:
            log_entry["parent_span_id"] = parent_span_id
        if day is not None:
            log_entry["day"] = day
        if data:
            log_entry["data"] = data

        try:
            log_str = json.dumps(log_entry, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            log_entry["data"] = str(data) if data else None
            log_str = json.dumps(log_entry, ensure_ascii=False)

        self._logger.log(level, log_str)


@contextmanager
def trace_span(
    step: str,
    day: Optional[int] = None,
    data: Optional[Dict[str, Any]] = None,
    parent_span_id: Optional[str] = None,
) -> Iterator[DecisionTracer]:
    """Context manager for creating a trace span.

    Usage:
        with trace_span("calculate_sma", day=5, data={"window": 20}):
            # do work
            tracer.log("info", "Calculation complete")

    Args:
        step: Name of the step.
        day: Optional simulation day.
        data: Optional additional data.
        parent_span_id: Optional explicit parent span (for cross-service).

    Yields:
        The DecisionTracer instance.
    """
    tracer = DecisionTracer.get_instance()
    span_id = tracer.start_span(step=step, day=day, data=data, parent_span_id=parent_span_id)
    try:
        yield tracer
    except Exception as e:
        tracer.log("error", f"Span failed with error: {e}", step=step, day=day, data={"error": str(e)})
        raise
    finally:
        tracer.end_span(span_id)


def get_tracer() -> DecisionTracer:
    """Convenience function to get the DecisionTracer instance.

    Returns:
        The singleton DecisionTracer instance.
    """
    return DecisionTracer.get_instance()
