# The command-line compilers used by native syntax and renderer tests.
FROM julia:1.11-bookworm
COPY --from=node:22-bookworm-slim /usr/local/bin/node /usr/local/bin/node
RUN apt-get update && apt-get install -y --no-install-recommends chezscheme jags \
    && rm -rf /var/lib/apt/lists/* && chezscheme --version
