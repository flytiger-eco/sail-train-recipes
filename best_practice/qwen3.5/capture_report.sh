#!/usr/bin/env bash

exec bash "$(dirname "${BASH_SOURCE[0]}")/internal/capture_report.sh" "$@"
