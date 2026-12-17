# Local monitoring stack

This directory contains the local Docker Compose stack for AIOps experiments.

- Loki: `http://localhost:3100`
- Alloy UI: `http://localhost:12345`
- Grafana: `http://localhost:3000` (default login: `admin` / `admin`)

Start the stack:

```bash
docker compose up -d
```

Check service health:

```bash
curl http://localhost:3100/ready
```

Append a test log line:

```bash
printf '%s ERROR Database connection timeout\n' "$(date '+%F %T')" >> logs/app.log
```

Query the test log:

```bash
curl -G 'http://localhost:3100/loki/api/v1/query_range' \
  --data-urlencode 'query={job="aiops-agent"} |= "ERROR"' \
  --data-urlencode 'limit=20' \
  --data-urlencode 'since=10m'
```

The Agent reads log configuration from `LOKI_URL` in `src/aiops_agent/.env`.
