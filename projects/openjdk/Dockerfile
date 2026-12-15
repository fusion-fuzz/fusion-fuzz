# OpenJDK (javac + the HotSpot JVM) is built from source; see setup.py.
# The boot JDK the build needs is not installed here: setup.py downloads
# the exact one the checkout names in make/conf/github-actions.conf, so the
# image does not have to change when OpenJDK moves to a new release.
FROM ubuntu:24.04

LABEL maintainer="yuancheng@comp.nus.edu.sg"

ARG DEBIAN_FRONTEND=noninteractive

# A C++ toolchain (clang, per core/toolchain.py) and the libraries
# OpenJDK's configure checks for. The X11, CUPS, ALSA and fontconfig
# headers are needed even for a headless build: java.desktop's native
# code still includes them.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    clang \
    lld \
    llvm \
    autoconf \
    make \
    zip \
    unzip \
    file \
    git \
    curl \
    wget \
    ca-certificates \
    python3 \
    python3-pip \
    python3-yaml python3-pytest \
    libasound2-dev \
    libcups2-dev \
    libfontconfig1-dev \
    libfreetype-dev \
    libx11-dev \
    libxext-dev \
    libxrender-dev \
    libxrandr-dev \
    libxtst-dev \
    libxt-dev \
    sqlite3 \
    tmux \
    vim \
    sudo \
    procps \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 24.04 ships a default uid-1000 `ubuntu` user; remove it so `fuzz` can
# take uid 1000 and match the host user that owns the bind-mounted repo.
RUN userdel -r ubuntu 2>/dev/null || true; \
    useradd -m -u 1000 fuzz && \
    echo "fuzz:fuzz" | chpasswd && \
    usermod -aG sudo fuzz

USER fuzz
WORKDIR /home/fuzz/WorkSpace

CMD ["/bin/bash"]
