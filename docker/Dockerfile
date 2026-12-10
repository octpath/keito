FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    UV_LINK_MODE=copy

# 基本開発ツール + Headless Blender起動・OpenGL/OptiX描画に必要な共有ライブラリ群
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    sudo \
    xz-utils \
    build-essential \
    # Blender headless 必須ライブラリ
    libx11-6 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxrender1 \
    libxrandr2 \
    libxinerama1 \
    libxcursor1 \
    libxkbcommon0 \
    libsm6 \
    libice6 \
    libgl1 \
    libegl1 \
    libopengl0 \
    libglu1-mesa \
    libgomp1 \
    libfontconfig1 \
    # 日本語レシピ PDF 生成用 TrueType フォント
    fonts-ipafont-gothic \
    && rm -rf /var/lib/apt/lists/*

# 公式 Blender 4.2 LTS の導入（Principled BSDF 新Sheen・Draco圧縮対応）
ARG BLENDER_MAJOR_MINOR=4.2
ARG BLENDER_VERSION=4.2.4
RUN curl -fsSL "https://download.blender.org/release/Blender${BLENDER_MAJOR_MINOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    -o /tmp/blender.tar.xz \
    && mkdir -p /opt/blender \
    && tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && rm -f /tmp/blender.tar.xz

# uv の導入（高速なPython・パッケージ管理用）
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Node.js 22 LTS の導入（KEITO-Mobile: Vite / TypeScript / Three.js / Vitest 用）
ARG NODE_VERSION=22.24.0
RUN ARCH="$(dpkg --print-architecture)" \
    && case "${ARCH}" in \
        amd64) NODE_ARCH="x64" ;; \
        arm64) NODE_ARCH="arm64" ;; \
        *) echo "Unsupported arch: ${ARCH}" && exit 1 ;; \
       esac \
    && curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${NODE_ARCH}.tar.xz" \
        -o /tmp/node.tar.xz \
    && tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1 \
    && rm -f /tmp/node.tar.xz \
    && node --version && npm --version

# ホストのユーザーとUID/GIDを揃えた開発用ユーザー作成（エージェント作業時のroot権限汚染防止）
ARG USERNAME=developer
ARG USER_UID=1000
ARG USER_GID=1000
RUN groupadd --gid ${USER_GID} ${USERNAME} \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME}

USER ${USERNAME}
RUN mkdir -p /home/${USERNAME}/.cache/uv
WORKDIR /workspace