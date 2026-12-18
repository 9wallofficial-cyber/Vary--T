#!/usr/bin/env bash
set -euo pipefail
mkdir -p app
printf 'FROM python:3.11-slim\nCMD ["python","-c","print(1)"]\n' > app/Dockerfile
sha256sum app/Dockerfile > .dockerfile.sha
