# FiberSentinel

**Physics-based OTDR Digital Twin & Automated Optical Fiber Fault Diagnostics**

FiberSentinel is a lightweight, Python-based Optical Time-Domain Reflectometer (OTDR) digital twin, Telcordia SR-4731 (`.sor`) parser/writer, and automated fiber-monitoring service. It simulates forward physical fiber links, detects and characterizes discrete and continuous optical events, compares live traces against baselines for fault alarming, and exposes a REST API and web UI ready for containerized deployment.

---

## Features

- **Physics-Based Forward Twin (`twin/`)** — Simulates realistic OTDR backscatter traces from declarative TOML route and scenario definitions (e.g., metro links, macrobends, fiber cuts).
- **Telcordia SR-4731 Support (`sor/`)** — Reads and writes binary `.sor` trace files with CRC metadata visibility.
- **Event Detection & Analysis (`analysis/`)** — Identifies and measures splices, connectors, bends, and fiber breaks with JSON export support.
- **Baseline Monitoring (`monitor/`)** — Compares live traces against a reference baseline with scriptable exit codes for CI/CD and alerting pipelines.
- **Monte-Carlo Benchmarking (`validate/`)** — Built-in synthetic validation harness to evaluate detection and estimation performance across randomized trials.
- **Container-Ready Web Service** — Serves a built-in UI and REST API with health checks, memory limits, non-root execution, and read-only filesystem compatibility.

---

## Quick Start

### Local Development

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
fibersentinel serve                                   # [http://127.0.0.1:8000](http://127.0.0.1:8000)
```

> **Note:** Requires Python `>= 3.10`. Core runtime dependencies are `numpy` and `scipy` (`tomli` on Python `< 3.11`).

### Docker Deployment

```bash
docker compose up -d --build
```

Verify the service is healthy:

```bash
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

- **Network Binding:** The Compose file binds strictly to `127.0.0.1:8000` (localhost only).
- **Security Notice:** The service does **not** include built-in authentication or TLS. Place it behind a reverse proxy (e.g., **Caddy** or **Nginx**) before exposing it to any external network.
- **Port Configuration:** Container platforms can override the listening port via the `PORT` environment variable (default: `8000`).
- **Hardening:** Runs as a non-root system user (`app`) with a `read_only: true` root filesystem and a `1g` memory limit.

---

## CLI Reference

```bash
# Generate synthetic baseline, macrobend, and fiber-cut traces
fibersentinel simulate examples/routes/metro.toml -o base.sor
fibersentinel simulate examples/scenarios/macrobend.toml -o bent.sor --seed 1
fibersentinel simulate examples/routes/metro.toml -o cut.sor --cut 7000

# Analyze a single SOR trace (human-readable or JSON output)
fibersentinel analyze base.sor
fibersentinel analyze base.sor --json

# Compare a live trace against a baseline
# Exit codes: 0 = Healthy | 2 = Alarm | 1 = Error
fibersentinel monitor base.sor cut.sor

# Run the Monte-Carlo benchmark suite
fibersentinel bench --trials 100
```

---

## HTTP API

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check returning status and version JSON. |
| `POST` | `/api/analyze` | Accepts a raw `.sor` file as the request body (max **2 MB**) and returns the diagnostic analysis. |

---

## Project Architecture

```text
src/fibersentinel/
├── twin/        # Forward physical OTDR simulation model
├── sor/         # Telcordia SR-4731 (.sor) binary reader and writer
├── analysis/    # Event detection, characterization, and measurement
├── monitor/     # Baseline-vs-live trace comparison and alarm logic
└── validate/    # Monte-Carlo validation and benchmarking harness
```

---

## Known Limitations

- **Synthetic Validation Only:** Accuracy metrics are currently benchmarked solely against the internal simulator and have not yet been validated against field captures from physical OTDR hardware.
- **Unidirectional Analysis:** Bidirectional trace averaging and dual-wavelength (`1310 nm` / `1550 nm`) comparison (used to distinguish macrobends from fusion splices) are not currently implemented.
- **Saturated Peak Reflectance:** Clipped/saturated reflective peaks underestimate true reflectance, which can affect Optical Return Loss (ORL) estimates.
- **Uncalibrated Uncertainty:** Uncertainty constants are not yet empirically calibrated; treat `*_sigma` fields as approximate.
- **Permissive CRC Handling:** Invalid CRC checksums are tolerated during parsing and surfaced in the trace `meta` dictionary.

---

## Author

**Islam Emad Ismail** — [GitHub](https://github.com/islam-8/fibersentinel)
