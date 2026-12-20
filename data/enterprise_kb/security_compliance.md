# Enterprise Security and Compliance Policy

## Encryption Standards and KMS Key Rotation

All customer data at rest is encrypted using AES-256-GCM with envelope encryption managed by the centralized Key Management Service (KMS). Data in transit enforces TLS 1.3 with mutual TLS (mTLS) required for all internal service-to-service traffic.

Customer Master Keys (CMKs) undergo mandatory automated rotation every 90 days. Emergency key revocation completes across all edge gateways within 120 seconds.

## Authentication, JWT Lifetimes, and RBAC

External API clients authenticate via OAuth 2.1 / OIDC using short-lived JSON Web Tokens (JWT) signed with ES256. Access tokens expire after 15 minutes, while refresh tokens rotate on every use and expire after 7 days of inactivity.

Multi-tenant authorization enforces strict row-level and namespace-level isolation using signed `tenant_id` claims. Cross-tenant queries are rejected at the retrieval filter layer before any chunk enters LLM context.

## Audit Logging and Retention

All administrative mutations, secret accesses, and high-risk tool executions write immutable audit records to WORM object storage. Audit logs are retained for 365 days in hot searchable storage and archived for 7 years to satisfy SOC 2 Type II and ISO 27001 controls.
