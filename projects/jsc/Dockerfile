# JavaScriptCore fuzzing environment.
#
# Ubuntu 24.04 for a recent enough cmake (22.04's 3.22 is too old), and
# clang-20 from its archive rather than the default clang-18: WebKit's
# headers use attributes clang-18 warns about, and the build is -Werror.
# setup.py builds the JSCOnly port's
# `jsc` shell inside this image. Ruby and Perl are build tools here, not
# test dependencies: the offlineasm interpreter generator is Ruby, and
# the code generators under Source/JavaScriptCore are Perl and Python.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential clang-20 lld-20 llvm-20 cmake ninja-build \
    ruby perl python3 python-is-python3 python3-yaml python3-pytest \
    libicu-dev \
    curl wget git ca-certificates file unzip \
    sqlite3 tmux vim sudo procps \
 && rm -rf /var/lib/apt/lists/*

# uid 1000 so files written into the mounted repository stay the host
# user's. ubuntu:24.04 ships an `ubuntu` user with that uid; reuse the slot.
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && useradd -m -u 1000 -s /bin/bash fuzz \
 && echo "fuzz:fuzz" | chpasswd && usermod -aG sudo fuzz

USER fuzz
WORKDIR /home/fuzz/WorkSpace
