# ==============================================================================
# MarketPulse — Multi-Stage Production Dockerfile
# ==============================================================================

# Stage 1: Build stage with compiler toolchain
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system build dependencies for C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment to isolate installed wheels
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip wheel && \
    pip install --no-cache-dir -r requirements.txt


# Stage 2: Minimalist runtime stage
FROM python:3.11-slim AS runtime

LABEL maintainer="MarketPulse Team" \
      description="MarketPulse: Event-Driven Financial Data Platform for Indian IT Stocks" \
      version="1.0.0"

# Install runtime dependencies for PostgreSQL and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Configure environment variables
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH="/app/src" \
    ENVIRONMENT="production" \
    APP_HOME="/app"

# Create unprivileged system user for container security
RUN groupadd -g 10001 marketpulse && \
    useradd -u 10001 -g marketpulse -s /bin/bash -m marketpulse

WORKDIR /app

# Create application data and logs directories with proper permissions
RUN mkdir -p /app/data /app/logs /app/models && \
    chown -R marketpulse:marketpulse /app

# Copy application source code and configuration
COPY --chown=marketpulse:marketpulse src /app/src
COPY --chown=marketpulse:marketpulse README.md /app/README.md

# Switch to non-root user
USER marketpulse

# Expose ports: 8000 (FastAPI REST API), 8501 (Streamlit Dashboard)
EXPOSE 8000 8501

# Healthcheck for FastAPI backend
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: launch FastAPI REST API
CMD ["python", "-m", "marketpulse.main", "--api", "--api-host", "0.0.0.0", "--api-port", "8000"]
