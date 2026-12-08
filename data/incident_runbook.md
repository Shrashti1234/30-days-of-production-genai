## INC-101: Redis Cache Eviction & API Latency Spike
Symptom: p99 API latency exceeds 800ms during peak traffic while CPU stays normal.
Cause: Redis maxmemory limit reached, triggering aggressive allkeys-lru evictions and cache misses.
Fix: Scale Redis memory tier immediately, inspect top key prefixes with `redis-cli --bigkeys`, and set explicit TTLs on session keys.

## INC-102: Auth Service JWT Refresh HTTP 500
Symptom: Users randomly logged out with HTTP 500 on `/v1/auth/refresh`.
Cause: NTP clock skew exceeding 30 seconds between auth pods invalidates `iat` and `nbf` JWT claims.
Fix: Restart chronyd/NTP daemon on affected nodes and verify pod time drift is under 500ms.

## INC-103: Checkout Gateway ERR_502_UPSTREAM
Symptom: Checkout API returns `ERR_502_UPSTREAM` with PostgreSQL code `PG-53300`.
Cause: Connection pool exhausted due to idle-in-transaction queries holding PgBouncer slots.
Fix: Run `SELECT pg_terminate_backend(pid)` on idle transactions older than 60s and raise `max_client_conn` in PgBouncer.

## INC-104: Checkout Gateway ERR_504_TIMEOUT
Symptom: Checkout API returns `ERR_504_TIMEOUT` during card authorization.
Cause: Upstream payment processor webhook latency exceeded the 10-second gateway timeout.
Fix: Enable circuit breaker fallback to secondary payment gateway and verify Stripe/Adyen status page.

## INC-105: Kubernetes Worker OOMKilled Restarts
Symptom: Batch processing pods enter CrashLoopBackOff with exit code 137 (`OOMKilled`).
Cause: Pandas/embedding worker loads full CSV into RAM exceeding the 2Gi container memory limit.
Fix: Switch ingestion to streaming chunks (`chunksize=5000`) and bump deployment memory limit to 4Gi.

## INC-106: Kafka Consumer Lag Growth
Symptom: Real-time analytics pipeline falls 15+ minutes behind live events.
Cause: Active consumer instances exceed topic partition count, leaving extra pods idle, or slow downstream DB writes.
Fix: Increase topic partitions to match peak consumer replicas and batch database inserts every 500 messages.