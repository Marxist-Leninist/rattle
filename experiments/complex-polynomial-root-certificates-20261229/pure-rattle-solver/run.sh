#!/bin/sh
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
set -eu
exec python3 -B "$2" --target linux-x86_64 "$1"
