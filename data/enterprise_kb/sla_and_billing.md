# Enterprise SLA and Billing Policy

## Availability Tiers and Service Credits

Aegis Cloud provides tiered monthly uptime commitments measured across all core API endpoints:

- **Standard Plan**: 99.9% monthly availability (up to 43.2 minutes allowed downtime per 30-day month).
- **Business Plan**: 99.95% monthly availability (up to 21.6 minutes allowed downtime per 30-day month).
- **Enterprise Plan**: 99.99% monthly availability (up to 4.32 minutes allowed downtime per 30-day month).

If monthly availability drops below the committed SLA, eligible customers receive automatic service credits: 10% credit for uptime between 99.0% and the SLA threshold, 25% credit for uptime between 95.0% and 99.0%, and 50% credit if uptime falls below 95.0%.

## Usage Metering and Cost Controls

Token usage and vector storage are metered hourly. Enterprise administrators can configure soft budget alerts at 80% monthly spend and hard spend caps at 100% to prevent runaway agent loops.
