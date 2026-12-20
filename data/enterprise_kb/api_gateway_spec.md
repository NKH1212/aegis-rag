# API Gateway and Rate Limiting Specification

## Rate Limiting Algorithm and Tier Quotas

The edge API Gateway enforces distributed rate limiting using a Redis-backed Token Bucket algorithm. Quotas are applied per API key and per `tenant_id`:

- **Free Tier**: 60 requests per minute (RPM), burst capacity 15 requests.
- **Pro Tier**: 600 requests per minute (RPM), burst capacity 100 requests.
- **Enterprise Tier**: 6,000 requests per minute (RPM), burst capacity 1,000 requests, with custom dedicated pools available.

## Handling HTTP 429 Responses and Retries

When a client exceeds its quota, the gateway returns `HTTP 429 Too Many Requests` along with `X-RateLimit-Remaining: 0` and a `Retry-After` header in seconds.

Clients must implement exponential backoff with full jitter starting at 500 ms and capped at 30 seconds, with a maximum of 5 retry attempts for idempotent `GET` and `PUT` requests.

## Streaming Endpoints and Timeouts

Server-Sent Events (SSE) endpoints such as `/api/v1/query/stream` emit heartbeat comments every 15 seconds to keep reverse proxies alive. Upstream LLM calls enforce a hard 30-second timeout with automatic circuit breaking after 5 consecutive failures.
