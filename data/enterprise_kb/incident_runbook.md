# SRE Incident Response Runbook

## Severity Classification Matrix

- **P0 (Critical Outage)**: Complete loss of production traffic, payment processing failure, or confirmed data breach. Initial acknowledgement SLA is 5 minutes, and an Incident Commander must open a war room immediately.
- **P1 (Major Degradation)**: Regional latency above 1,500 ms P95 or error rate exceeding 2% for more than 5 minutes. Acknowledgement SLA is 15 minutes.
- **P2 (Minor Impact)**: Non-critical background job backlog, delayed ingestion indexing, or single-tenant dashboard errors. Acknowledgement SLA is 2 hours during business hours.

## Escalation and War Room Protocol

For P0 and P1 incidents, on-call engineers must post status updates to the internal status page every 15 minutes until mitigation is verified. If root cause is not isolated within 30 minutes, the Incident Commander escalates to the Principal SRE and VP of Engineering.

## Postmortem Requirements

Every P0 and P1 incident requires a blameless postmortem published within 48 hours of resolution. The postmortem must document timeline, root cause, detection gap, and at least two tracked preventive action items with owner and due date.
