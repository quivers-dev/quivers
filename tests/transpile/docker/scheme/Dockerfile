# Same Chez interpreter as the native Ubuntu runner, isolated from the browser.
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends chezscheme \
    && rm -rf /var/lib/apt/lists/*
ENTRYPOINT ["scheme", "--script"]
