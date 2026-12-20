# Cloud Platform Architecture

## Multi-Region Active-Active Topology

Aegis Cloud operates an active-active control plane across three primary regions: `us-east-1`, `eu-central-1`, and `ap-east-1`. Global traffic is routed through Anycast DNS with health-checked failover probes executing every 5 seconds.

Stateless microservices run on Kubernetes 1.31 with Horizontal Pod Autoscaling (HPA) triggered at 65% CPU utilization or when P95 request latency exceeds 180 ms for 2 consecutive minutes.

## Multi-Region Failover Targets (RPO and RTO)

Tier-0 core transaction services enforce a Recovery Point Objective (RPO) of under 5 seconds via synchronous Raft consensus within each availability zone and asynchronous cross-region WAL streaming.

The Recovery Time Objective (RTO) for full regional evacuation is 4 minutes for Tier-0 workloads and 15 minutes for Tier-1 analytical services. Automated DNS drain shifts 100% of ingress traffic away from an unhealthy region once three consecutive regional probes fail.

## Data Storage and Caching Layer

Primary transactional records are stored in PostgreSQL 16 with read replicas in every region. Hot session state, distributed rate-limit counters, and idempotency keys live in Redis Cluster 7.2 with AOF persistence enabled (`appendfsync everysec`).
