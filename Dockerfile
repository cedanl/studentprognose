# Container voor de gehoste studentprognose-GUI (issue #350).
#
# Draait de GUI in hostmodus: inloggen verplicht, eigen opslagplek per
# gebruiker, wachtrij voor runs. Servergegevens en geheimen staan niet in dit
# image; die geef je mee als omgevingsvariabelen (zie docs/gui.md, "Beheer").
#
#   docker build --build-arg VERSION=$(git describe --tags) -t studentprognose-gui .
#   docker run -p 8080:8080 -v sp-data:/data \
#     -e STUDENTPROGNOSE_GUI_STORAGE_SECRET=... \
#     -e STUDENTPROGNOSE_GUI_USERS_FILE=/data/users.txt \
#     studentprognose-gui

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# Versienummer voor het pakket: er is geen .git in de build-context.
ARG VERSION=0.0.0+container

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION} \
    PYTHONUNBUFFERED=1

# libgomp: OpenMP-runtime voor XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Eerst alleen de afhankelijkheden (goed te cachen), dan de code.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra gui --no-install-project
COPY src ./src
COPY gui ./gui
RUN uv sync --frozen --no-dev --extra gui

# Niet als root draaien; alle data in /data (volume).
RUN useradd --create-home --uid 10001 studentprognose \
    && mkdir -p /data \
    && chown studentprognose /data
USER studentprognose

ENV PATH="/app/.venv/bin:${PATH}" \
    STUDENTPROGNOSE_GUI_MODE=hosted \
    STUDENTPROGNOSE_GUI_DATA_DIR=/data \
    NICEGUI_STORAGE_PATH=/data/.nicegui

EXPOSE 8080
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"]

CMD ["python", "-m", "gui"]
