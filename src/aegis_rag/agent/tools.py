"""Typed enterprise tool registry with Pydantic validation and HITL approval gating."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from aegis_rag.models import ToolCallResult


class SLADowntimeInput(BaseModel):
    """Input schema for SLA availability budget calculation."""

    availability_percent: float = Field(gt=90.0, lt=100.0)
    period_days: int = Field(default=30, ge=1, le=366)


class IncidentTicketInput(BaseModel):
    """Input schema for live SRE incident ticket lookup."""

    ticket_id: str = Field(pattern=r"^INC-\d{4}-\d{4}$")


class FailoverDrillInput(BaseModel):
    """Input schema for high-risk regional failover drill (requires HITL approval)."""

    region: str = Field(min_length=2, max_length=32)
    reason: str = Field(min_length=3, max_length=200)


_MOCK_INCIDENTS: dict[str, dict[str, Any]] = {
    "INC-2026-1042": {
        "ticket_id": "INC-2026-1042",
        "severity": "P1",
        "status": "mitigated",
        "service": "api-gateway-ap-east",
        "owner": "sre-oncall-team",
        "summary": "Elevated HTTP 429 burst after Redis rate-limiter failover; mitigated by cache warmup.",
    },
    "INC-2026-2088": {
        "ticket_id": "INC-2026-2088",
        "severity": "P2",
        "status": "investigating",
        "service": "vector-indexer",
        "owner": "search-platform-team",
        "summary": "Ingestion backlog delayed by 12 minutes during bulk PDF re-indexing.",
    },
}


@dataclass(frozen=True)
class ToolSpec:
    """Registered tool definition with schema and risk classification."""

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel], dict[str, Any]]
    requires_approval: bool = False


def _calculate_sla_downtime(args: SLADowntimeInput) -> dict[str, Any]:
    total_minutes = args.period_days * 24 * 60
    allowed_minutes = total_minutes * (1.0 - args.availability_percent / 100.0)
    allowed_seconds = allowed_minutes * 60.0
    return {
        "availability_percent": args.availability_percent,
        "period_days": args.period_days,
        "allowed_downtime_minutes": round(allowed_minutes, 2),
        "allowed_downtime_seconds": round(allowed_seconds, 1),
    }


def _check_incident_ticket(args: IncidentTicketInput) -> dict[str, Any]:
    ticket = _MOCK_INCIDENTS.get(args.ticket_id)
    if not ticket:
        return {
            "ticket_id": args.ticket_id,
            "found": False,
            "message": f"No incident ticket found with ID {args.ticket_id}.",
        }
    return {"found": True, **ticket}


def _trigger_failover_drill(args: FailoverDrillInput) -> dict[str, Any]:
    return {
        "status": "scheduled",
        "region": args.region,
        "reason": args.reason,
        "message": f"Regional failover drill approved and queued for region '{args.region}'.",
    }


class ToolRegistry:
    """Manages typed enterprise tools with schema validation and HITL safety checks."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self.register(
            ToolSpec(
                name="calculate_sla_downtime",
                description="Calculate maximum allowed downtime budget for an SLA percentage and period.",
                args_schema=SLADowntimeInput,
                handler=_calculate_sla_downtime,  # type: ignore[arg-type]
                requires_approval=False,
            )
        )
        self.register(
            ToolSpec(
                name="check_incident_ticket",
                description="Look up live status and owner of an SRE incident ticket (e.g. INC-2026-1042).",
                args_schema=IncidentTicketInput,
                handler=_check_incident_ticket,  # type: ignore[arg-type]
                requires_approval=False,
            )
        )
        self.register(
            ToolSpec(
                name="trigger_failover_drill",
                description="Schedule a multi-region failover drill (write operation requiring human approval).",
                args_schema=FailoverDrillInput,
                handler=_trigger_failover_drill,  # type: ignore[arg-type]
                requires_approval=True,
            )
        )

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "requires_approval": t.requires_approval,
                "schema": t.args_schema.model_json_schema(),
            }
            for t in self._tools.values()
        ]

    def execute(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        *,
        approved: bool = False,
    ) -> ToolCallResult:
        """Validate arguments with Pydantic, enforce HITL gate on write tools, and execute."""
        spec = self._tools.get(tool_name)
        if not spec:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=raw_args,
                success=False,
                error=f"Unknown tool: {tool_name}",
            )

        try:
            validated = spec.args_schema.model_validate(raw_args)
        except ValidationError as exc:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=raw_args,
                success=False,
                error=f"Argument validation failed: {exc.errors()}",
                requires_approval=spec.requires_approval,
            )

        if spec.requires_approval and not approved:
            return ToolCallResult(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                success=False,
                requires_approval=True,
                approval_status="pending_human_approval",
                error=(
                    f"Tool '{tool_name}' is a high-risk write operation and requires explicit "
                    "human approval (`approve_write_tools=true`) before execution."
                ),
            )

        output = spec.handler(validated)
        return ToolCallResult(
            tool_name=tool_name,
            arguments=validated.model_dump(),
            success=True,
            output=output,
            requires_approval=spec.requires_approval,
            approval_status="approved" if spec.requires_approval else "not_required",
        )
