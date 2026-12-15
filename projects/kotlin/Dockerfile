# Kotlin (K2) fuzzing environment.
#
# The Kotlin build is Gradle, and it compiles parts of the compiler and
# stdlib against JDK 1.8, 17 and 21 toolchains, which it finds through the
# JDK_1_8 / JDK_17_0 / JDK_21_0 variables; all three are Ubuntu packages
# on 24.04. JDK 21 also runs Gradle, kotlinc, and the compiled tests.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-8-jdk-headless openjdk-17-jdk-headless openjdk-21-jdk-headless \
    git ca-certificates curl wget unzip file \
    python3 python-is-python3 python3-yaml python3-pytest \
    sqlite3 tmux vim sudo procps \
 && rm -rf /var/lib/apt/lists/*

ENV JDK_1_8=/usr/lib/jvm/java-8-openjdk-amd64 \
    JDK_17_0=/usr/lib/jvm/java-17-openjdk-amd64 \
    JDK_21_0=/usr/lib/jvm/java-21-openjdk-amd64 \
    JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

# uid 1000 so files written into the mounted repository stay the host
# user's. ubuntu:24.04 ships an `ubuntu` user with that uid; reuse the slot.
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && useradd -m -u 1000 -s /bin/bash fuzz \
 && echo "fuzz:fuzz" | chpasswd && usermod -aG sudo fuzz

USER fuzz
WORKDIR /home/fuzz/WorkSpace
