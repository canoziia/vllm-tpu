#!/bin/sh
# Render prometheus.yml + file_sd target files from env, then exec Prometheus.
set -eu

OUT=${PROM_GENERATED_DIR:-/prometheus/generated}
mkdir -p "$OUT/targets"
rm -f "$OUT"/targets/*.json

render() {
	printf '%s' "$2" | awk -v job="$1" -v servers="${VLLM_SERVER_NAMES:-}" '
	function trim(s) { gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", s); return s }
	BEGIN {
		n = split(servers, sv, ",")
		for (i = 1; i <= n; i++) {
			s = trim(sv[i]); if (s == "") continue
			p = index(s, "="); if (p == 0) continue
			map[trim(substr(s, 1, p - 1))] = trim(substr(s, p + 1))
		}
		RS = "\001"
	}
	{
		n = split($0, items, ","); first = 1
		printf "["
		for (i = 1; i <= n; i++) {
			it = trim(items[i]); if (it == "") continue
			m = split(it, f, ";")
			p = index(f[1], "=")
			if (p == 0) { print "bad target entry (want NAME=HOST:PORT): " it > "/dev/stderr"; exit 2 }
			name = trim(substr(f[1], 1, p - 1)); addr = trim(substr(f[1], p + 1))
			host = addr; sub(/:[0-9]+$/, "", host)
			server = (host in map) ? map[host] : host
			role = "unified"
			model = name
			path = "/metrics"
			for (j = 2; j <= m; j++) {
				kv = trim(f[j]); q = index(kv, "="); if (q == 0) continue
				k = trim(substr(kv, 1, q - 1)); v = trim(substr(kv, q + 1))
				if (k == "server") server = v
				else if (k == "model") model = v
				else if (k == "role") role = v
				else if (k == "path") path = v
			}
			if (!first) printf ","
			first = 0
			printf "{\"targets\":[\"%s\"],\"labels\":{\"instance\":\"%s\",\"server\":\"%s\",\"model\":\"%s\",\"role\":\"%s\",\"address\":\"%s\",\"__metrics_path__\":\"%s\"}}", addr, name, server, model, role, addr, path
		}
		print "]"
	}' >"$OUT/targets/$1.json.tmp"
	mv "$OUT/targets/$1.json.tmp" "$OUT/targets/$1.json"
}

render vllm "${VLLM_METRICS_TARGETS:-}"
render tpu "${TPU_METRICS_TARGETS:-}"

TOKEN_FILE=${VLLM_METRICS_BEARER_TOKEN_FILE:-/run/secrets/vllm_metrics_token}
AUTH=""
if [ -s "$TOKEN_FILE" ]; then
	AUTH="    authorization:
      type: Bearer
      credentials_file: $TOKEN_FILE"
fi

job() {
	cat <<EOF
  - job_name: $1
    scrape_interval: $2
    scrape_timeout: $3
    honor_labels: false
    file_sd_configs:
      - files: ['$OUT/targets/$1.json']
        refresh_interval: 30s
${4:-}
EOF
}

{
	cat <<EOF
global:
  scrape_interval: ${PROM_SCRAPE_INTERVAL:-5s}
  evaluation_interval: ${PROM_SCRAPE_INTERVAL:-5s}
  external_labels:
    monitor: ${PROM_MONITOR_NAME:-vllm-tpu}
scrape_configs:
  - job_name: prometheus
    static_configs:
      - targets: ['127.0.0.1:${PROM_PORT:-19090}']
        labels: {instance: prometheus, server: monitor}
EOF
	job vllm "${PROM_SCRAPE_INTERVAL:-5s}" 4s "$AUTH"
	job tpu "${PROM_SCRAPE_INTERVAL:-5s}" 4s
} >"$OUT/prometheus.yml"

promtool check config "$OUT/prometheus.yml" >&2
exec /bin/prometheus \
	--config.file="$OUT/prometheus.yml" \
	--storage.tsdb.path=/prometheus \
	--storage.tsdb.retention.time="${PROM_RETENTION:-90d}" \
	--storage.tsdb.retention.size="${PROM_RETENTION_SIZE:-20GB}" \
	--web.listen-address="${PROM_LISTEN:-127.0.0.1}:${PROM_PORT:-19090}"
