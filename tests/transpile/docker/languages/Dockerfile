# The command-line compilers used by native syntax and renderer tests.
FROM node:22-bookworm-slim AS webppl
RUN npm install --global webppl@0.9.15

FROM julia:1.11-bookworm
COPY --from=webppl /usr/local/lib/node_modules/webppl /opt/webppl
COPY --from=webppl /usr/local/bin/node /usr/local/bin/node
RUN apt-get update && apt-get install -y --no-install-recommends chezscheme jags \
    && rm -rf /var/lib/apt/lists/* && chezscheme --version
