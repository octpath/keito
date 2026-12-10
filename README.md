# KEITO — 3D 編み地＆ニット帽シミュレータ

*Yarn-level 3D knitting topology, PyTorch physical relaxation, and Blender Cycles rendering studio for hand-knitting charts.*

**KEITO（Knit Editable Image & Texture Orchestrator）** は、棒針・輪針による手編みの編み図と毛糸設定（色・段染め・太さ・標準ゲージ・素材混率・質感）から、1本の連続した糸の 3D トポロジー構築・PyTorch による糸レベル物理緩和・Headless Blender 4.2 Cycles レンダリングを行い、高精細画像（`.webp`）と 360° 回転可能な軽量 3D モデル（`.glb`）を生成するシミュレータ＆ Web Studio です。

---

## 主な機能

### 1. マイ糸帳（Yarn Library）
- **4 種類のカラー表現**:
  - **単色 (`solid`)**: 天然繊維の微細な明暗ムラ付き単色表現
  - **杢・メランジ (`melange`)**: 2〜4 色の配合比と粒度（霜降り〜引き揃え風）
  - **ツイード (`tweed`)**: 地色＋ネップ粒の色・粒径・頻度
  - **段染め・グラデーション (`gradient`)**: 2〜10 色・区間長指定、Oklab 知覚色空間補間＋プライ位相ジッター、繰り返し方式（循環 / 折り返し / 片道1玉完結）、0ms 配色リボン、およびロングピッチ（最大数百m）を自動縮小して軽快に確認できる **「1サイクル・メリヤス3Dプレビュー」**
- **完全排他の 3 モード太さ・ゲージ・物性設定**:
  - **市販ラベルから (`label`)**: 10cm ゲージ・玉の重さ (g)・糸長 (m)・素材混率 (%)・紡績タイプから線密度 (tex)・純繊維径・空気含有率（空隙率）・柔らかさ（潰れやすさ・弾性）を自動逆算（モード内での有効太さ微調整・質感初期値セットにも対応）
  - **かんたんゲージ (`simple`)**: 日本の市販太さ区分（中細〜極太）＋10cm 目×段＋3段階の風合い（すっきり強撚／標準／ふっくらバルキー）
  - **カスタム手動 (`manual`)**: 0.01mm 単位の有効太さ、10cm 目×段／太さ自動比例／無次元比率 ($\lambda, \alpha$)、連続物性スライダーを直接指定
- **表面質感・リアルタイム確認**:
  - プライ本数・S/Z 撚り・撚りピッチ・凹凸、低密度ストレートから 2 レイヤー合成の起毛ハロー（モヘア／アルパカ風）までの毛羽立ち、スラブ（太細ムラ）
  - Blender を起動せず数十ミリ秒で描画する **1 本糸リアルタイムプレビュー**（段染め時は 1 サイクル凝縮表示）

### 2. JIS 準拠 編み図エディタ（Chart Editor）
- **JIS L 0201 準拠の SVG 編み目記号フルセット**:
  - 基本目（表目・裏目・ねじり目・裏ねじり目・すべり目・浮き目・玉編み）
  - 交差編み（表×表・表×裏・中央固定束を含む 2〜6 目幅の左上／右上交差）
  - 減らし目 10 種（表目・裏目の左上／右上 2 目一度、中上／左上／右上 3 目一度）
  - 増し目・透かし目 10 種（かけ目、右／左ねじり増し目、巻き増し目、右／左増し目、1 目から 2〜5 目編み出し）
  - **目なし（`.` グレーアウト）の方向別自動整列** ＆ 段追加時の引き継ぎ
- **大判編集・リピート支援**:
  - 最大 **120 目 × 100 段** まで対応、ズームスライダー＆全体フィット、差分 SVG 描画による軽快なドラッグ塗り
  - 複数段の上方向リピート複製／貼付、複数列の左方向リピート複製／貼付（交差スパン境界の自動保護）
- **形状・端処理モード**:
  - **平編み（往復編み）** / **輪編み（円筒 360°）**
  - 下端：**切りっぱなし** / **作り目 (`cast_on`)**
  - 上端：**切りっぱなし** / **伏せ目 (`bind_off`)** / **上部をしぼる (`crown_gather`・ニット帽トップ成形)**

### 3. 3D 物理シミュレーション＆レンダリング
- **実物準拠の Ω キーホールループトポロジー**: 正立 V 字の噛み合い構造、裏表 Z 前後関係、平編み／輪編み・増減目・端処理の 1 本連続中心線を自動生成。
- **PyTorch GPU/CPU 物理緩和 ＆ 高速着せ替えキャッシュ**: 伸縮・曲げ・非隣接線分接触反発・ブロッキング拘束をエネルギー最小化。同じ編み図×同じ物理キー（太さ・ゲージ・物性）であれば物理緩和をスキップし、色・段染め・毛羽・光沢だけを数秒で着せ替え再描画できます。
- **実測消費糸長（m）の算出**: 非表示ダミー余白を除いた可視 3D 中心線長から消費糸長（`estimated_yarn_length_m`）を算出し、マイ糸帳・編み図エディタ・CLI・比較カタログすべてで確認できます。
- **Headless Blender 4.2 Cycles 多視点レンダリング＆出力**: 平編み 3 視点（表・斜め・裏）／輪編み 4 視点（正面・斜め・背面・真上）のカメラ追従ライティング一括撮影（`.webp`）と、Draco 圧縮＋撚りノーマルマップ＋頂点カラー（`COLOR_0`）入りの軽量 3D モデル（`.glb`）を出力。
- **タブレット閲覧向け編み物レシピ PDF 出力（`keito pdf`）**: 多視点 3D 完成予想図・毛糸スペック・推定消費糸長・記号凡例と、ピンチズームでも劣化しない 1 ページ全体収めベクター JIS 編み図を 1 冊の PDF として出力。

### 4. KEITO-Mobile（ブラウザ完結・完全オフライン PWA）
- **`mobile/` サブプロジェクト（Vite + TypeScript + Three.js）**: PyTorch と Blender に依存せず、スマートフォン／iPad／PC のブラウザ単体で動作する静的 PWA。
- **脱 PyTorch 物理緩和ソルバー**: 全エネルギー項の解析勾配＋$O(M)$ 3D 空間ハッシュによる **WebGPU Compute Shader (WGSL)** ＆ **CPU Web Worker** デュアルバックエンドと、60fps インプレース緩和アニメーション・0ms LRU 物理キャッシュを搭載。
- **脱 Blender リアルタイム毛糸シェーダー**: 実寸（mm）プロシージャル撚り溝・濃色白浮き防止ウール Sheen・2 層起毛モヘアハロー＆接線微細毛羽、Canvas 2D 単糸プレビュー、高解像度 PNG スナップショット出力。
- **タッチ最適化 UI ＆ オフライン永続化**: スマホ縦 3 タブ ⇄ iPad 横／PC 2 ペイン自動切替、3 モード誤操作防止 JIS 編み図エディタ（**編み進み段定規＆ランレングス読み上げガイド**・2 本指ピンチズーム・範囲リピート複製）、4 カード排他 3 モードマイ糸帳、`IndexedDB` 保存、デスクトップ版と 100% 互換の `.yaml` / `.csv` / 印刷用ベクター `.svg` 入出力。

---

## 動作要件

- **OS**: Linux 推奨（Ubuntu 22.04 動作確認済み。Docker Compose 利用時はホスト OS を問いません）
- **Python**: 3.11 以上 ＋ [`uv`](https://docs.astral.sh/uv/)
- **Blender**: **Blender 4.2 LTS**（`/usr/local/bin/blender` または `PATH` 上に配置。`.venv` 内の `bpy` は使用せずサブプロセス連携）
- **GPU**: NVIDIA CUDA 対応 GPU 推奨（PyTorch 物理緩和および Blender Cycles OptiX/CUDA を高速化。GPU 非搭載環境では CPU フォールバックで動作）
- Docker 利用時: Docker Compose ＋ NVIDIA Container Toolkit（GPU 使用時）

---

## セットアップ & 起動手順

### 方法 A: Docker Compose / Dev Container（推奨・Blender 4.2 同梱）

リポジトリ同梱の `docker/Dockerfile` と `compose.yaml` で CUDA 12.2 + Blender 4.2.4 LTS + `uv` 環境を一括構築できます。

```bash
git clone https://github.com/octpath/keito.git
cd keito

# コンテナをビルド・起動（ポート 8000 を公開）
docker compose up -d --build
docker compose exec keito-dev bash

# コンテナ内で依存関係を同期し、KEITO Studio を起動
uv sync
uv run keito serve --host 0.0.0.0 --port 8000
```

ブラウザで `http://localhost:8000` を開くと KEITO Studio（マイ糸帳 ＆ 編み図エディタ）が利用できます。VS Code の Dev Containers 拡張で開く場合は `.devcontainer/devcontainer.json` がそのまま使用できます。

### 方法 B: ローカル環境に直接セットアップ

Blender 4.2 LTS と `uv` がインストール済みの環境では、ローカルで直接実行できます。

```bash
git clone https://github.com/octpath/keito.git
cd keito

uv sync
uv run keito serve --host 127.0.0.1 --port 8000
```

※Blender が標準パス（`/usr/local/bin/blender`）以外にある場合は `--blender /path/to/blender` を指定してください。

### 方法 C: KEITO-Mobile（ブラウザ完結・オフライン PWA）をローカル起動

Python / PyTorch / Blender なしで、Node.js 22 だけで起動できます（`examples/` のプリセット糸・編み図を直接共有します）。

```bash
cd mobile
npm install
npm run dev
```

ブラウザで `http://localhost:5173` を開くと KEITO-Mobile が起動します。本番静的ビルド（`npm run build`）は `mobile/dist/` に完全オフライン動作する PWA（Service Worker 同梱）を出力します。

---

## CLI コマンド一覧

すべてのサブコマンドは `-v` / `--debug` オプションでタイムスタンプ付きの詳細進捗ログを標準エラーへ出力できます。

| コマンド | 用途 | 実行例 |
|---|---|---|
| `keito serve` | Web Studio（マイ糸帳＆編み図エディタ）を起動 | `uv run keito serve --port 8000` |
| `keito validate` | パッチ CSV・糸 YAML の構文と整合性を検証 | `uv run keito validate --patch examples/patches/aran_diamond_15x12.csv --yarn examples/yarns/wool_solid_aran.yaml` |
| `keito relax` | PyTorch 物理緩和を実行し JSON キャッシュ＆デバッグ HTML を出力 | `uv run keito relax --patch examples/patches/aran_cable_8x6.csv --yarn examples/yarns/wool_solid_aran.yaml` |
| `keito render` | 物理緩和＋Blender 4.2 レンダリング（`.webp` / `.glb`）を実行 | `uv run keito render --patch examples/patches/beanie_rib_crown_hat.csv --yarn examples/yarns/variegated_autumn_dk.yaml` |
| `keito preview` | 既存緩和キャッシュ JSON から糸の色・質感だけ高速着せ替え描画 | `uv run keito preview --cache outputs/cache/patch__yarn.json --yarn examples/yarns/wool_solid_aran_crimson.yaml` |
| `keito batch` | 1 つの編み図に対し複数糸を一括シミュレートし比較カタログ HTML を生成 | `uv run keito batch --patch examples/patches/aran_twin_cables_14x18.csv --yarn-dir examples/yarns` |
| `keito pdf` | 多視点 3D 画像＋1 ページ全体収めベクター JIS 編み図のレシピ PDF を生成 | `uv run keito pdf --patch examples/patches/beanie_rib_crown_hat.csv --yarn examples/yarns/variegated_autumn_dk.yaml` |

---

## ディレクトリ構成

```text
keito/
├── src/keito/
│   ├── models/          # パッチ・糸設定（Pydantic）・ゲージ換算・ラベル物性逆算
│   ├── parsers/         # CSV/TSV 編み図パーサー＆糸 YAML ローダー
│   ├── topology/        # 平編み・増減目・輪編み・端処理の 3D 中心線トポロジー生成
│   ├── solver/          # アーク長リサンプリング・PyTorch 物理緩和・JSON キャッシュ
│   ├── render/          # テクスチャ生成・Blender サブプロセス制御・比較カタログ
│   ├── services/        # UI 非依存サービス層（糸帳・編み図・単糸・スウォッチ）
│   ├── web/             # FastAPI アダプタ・SSE ジョブ管理・Studio フロントエンド
│   └── cli.py           # CLI エントリポイント (`keito`)
├── examples/            # 同梱のサンプル編み図 (`patches/`) ＆ プリセット糸 (`yarns/`)
├── mobile/              # ブラウザ完結・オフライン PWA 版 KEITO-Mobile (Vite + TS + Three.js + WebGPU)
├── library/             # ユーザーが Studio で保存するローカル領域（Git 管理対象外）
├── outputs/             # レンダリング・キャッシュ出力先（Git 管理対象外）
├── tests/               # 単体・結合テストスイート (`pytest`)
├── docker/              # CUDA + Blender 4.2 LTS 開発用 Dockerfile
├── compose.yaml         # Docker Compose 設定
└── SPEC.md              # Phase 1 初期設計時のアーキテクチャ仕様メモ
```

---

## 開発・テスト

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v
```

---

## ライセンス

[MIT License](./LICENSE) — Copyright (c) 2026 octpath
