# .NET (Roslyn + RyuJIT) fuzzing environment.
#
# Ubuntu 24.04: dotnet/runtime builds with the distro's clang/cmake (3.28)
# here, which 22.04's cmake (3.22) is too old for. setup.py builds a
# Checked CoreCLR (JIT asserts on) with Release libraries inside this
# image; the runtime repo downloads its own SDK into runtime-src/.dotnet,
# and that SDK's Roslyn is the C# compiler under test.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential clang lld llvm lldb cmake ninja-build cpio pigz \
    curl wget git ca-certificates file unzip zip \
    libicu-dev libkrb5-dev liblttng-ust-dev libssl-dev zlib1g-dev \
    python3 python-is-python3 python3-pip python3-yaml python3-pytest \
    sqlite3 tmux vim sudo procps \
 && rm -rf /var/lib/apt/lists/*

# uid 1000 so files written into the mounted repository stay the host
# user's. ubuntu:24.04 ships an `ubuntu` user with that uid; reuse the slot.
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && useradd -m -u 1000 -s /bin/bash fuzz \
 && echo "fuzz:fuzz" | chpasswd && usermod -aG sudo fuzz

USER fuzz
ENV DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1
WORKDIR /home/fuzz/WorkSpace
