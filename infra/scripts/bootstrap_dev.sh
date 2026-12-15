#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo " AutoOpt Environment Bootstrap (Phase 0)"
echo "=========================================="
echo ""

# OS
echo "--- Operating System ---"
if [ -f /etc/os-release ]; then
    . /etc/os-release
    echo "OS: $NAME"
else
    echo "OS: $(uname -a)"
fi

# Python
echo ""
echo "--- Python ---"
if command -v python3 &>/dev/null; then
    python3 --version
    echo "Path: $(which python3)"
else
    echo "ERROR: python3 not found"
    exit 1
fi

if command -v python3.10 &>/dev/null; then
    echo "Python 3.10 available: $(python3.10 --version)"
fi

# pip
echo ""
echo "--- pip ---"
if command -v pip &>/dev/null; then
    pip --version
fi

# Node
echo ""
echo "--- Node.js ---"
if command -v node &>/dev/null; then
    node --version
else
    echo "ERROR: node not found"
    exit 1
fi

if command -v npm &>/dev/null; then
    npm --version
fi

if command -v pnpm &>/dev/null; then
    echo "pnpm: $(pnpm --version)"
fi

# Git
echo ""
echo "--- Git ---"
git --version 2>/dev/null || echo "WARNING: git not found"

# CPU
echo ""
echo "--- CPU ---"
if [ -f /proc/cpuinfo ]; then
    model=$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2- | xargs)
    cores=$(grep -c "processor" /proc/cpuinfo)
    echo "Model: $model"
    echo "Logical cores: $cores"

    # AVX flags
    avx_flags=$(grep -o "avx[^ ]*" /proc/cpuinfo | sort -u | tr '\n' ' ')
    echo "AVX flags: $avx_flags"
    if echo "$avx_flags" | grep -q "avx512"; then
        echo "  -> AVX-512: SUPPORTED"
    fi
    if echo "$avx_flags" | grep -q "avx2"; then
        echo "  -> AVX2: SUPPORTED"
    fi
fi

# RAM
echo ""
echo "--- Memory ---"
free -h 2>/dev/null || echo "free not available"

# Disk
echo ""
echo "--- Disk ---"
df -h . 2>/dev/null | tail -1

# GPU
echo ""
echo "--- GPU ---"
if command -v lspci &>/dev/null; then
    lspci 2>/dev/null | grep -i vga || echo "No VGA device found via lspci"
fi

# Docker
echo ""
echo "--- Docker ---"
if command -v docker &>/dev/null; then
    docker --version
    docker compose version 2>/dev/null || echo "docker compose plugin not found"
else
    echo "Docker: NOT INSTALLED"
    echo "  -> Will use local-developer mode (no Docker required)"
fi

# Redis (optional)
echo ""
echo "--- Redis ---"
if command -v redis-server &>/dev/null; then
    redis-server --version 2>/dev/null || echo "redis-server found but version check failed"
else
    echo "Redis server: NOT INSTALLED (will need to install or use Docker)"
fi

# PostgreSQL (optional)
echo ""
echo "--- PostgreSQL ---"
if command -v psql &>/dev/null; then
    psql --version 2>/dev/null
else
    echo "psql: NOT INSTALLED (will need to install or use Docker)"
fi

echo ""
echo "=========================================="
echo " Bootstrap complete."
echo " See docs/environment_report.md for summary."
echo "=========================================="
