# KEITO — 3D 編み地＆ニット帽シミュレータ

*Yarn-level 3D knitting topology, PyTorch / WebGPU physical relaxation, and Blender Cycles / Three.js rendering studio for hand-knitting charts.*

**KEITO（Knit Editable Image & Texture Orchestrator）** は、棒針・輪針による手編みの編み図と毛糸設定（色・段染め・太さ・標準ゲージ・素材混率・質感）から、1 本の連続した糸の 3D トポロジー構築・糸レベル物理緩和・レンダリングを行うシミュレータです。

- **Live Demo — KEITO-Mobile (WebGPU / Three.js Offline PWA)**: https://octpath.github.io/keito/
  - Python / PyTorch / Blender をインストールせず、スマートフォン・タブレット・PC のブラウザ単体で編み図編集・3D 物理緩和・リアルタイム描画を実行できます。
- **技術アーキテクチャ解説**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 編み図 DAG・多様体トポロジー・力学エネルギー定式化・WebGPU 並列実装・毛糸 PBR／2 層起毛描画の詳細仕様。

| ![アラン・ツインケーブル模様](docs/images/showcase_twin_cables.webp) | ![フルサイズ輪編み模様ニット帽](docs/images/showcase_beanie_hat.webp) | ![アラン・ダイヤ＆ボッブル模様](docs/images/showcase_diamond_bobbles.webp) |
| :---: | :---: | :---: |
| **`[極太] 無染色原毛杢ウール（ブラウン杢）` × `アラン・ツインケーブル模様 (14目×10段)`**<br>極太杢の撚り目、4 目交差ケーブル、指でかける作り目 (`cast_on`) と 2 本脚 PSSO 伏せ目 (`bind_off`) | **`[合太] ロングピッチ・グラデケーキ（1玉完結375m）` × `輪編みケーブル模様ニット帽（フルサイズ 96目×56段）`**<br>輪編み 360° 円筒トポロジー、ゴム編み作り目・ねじり目・3×3 ケーブル模様・クラウン放射減らし目 (`crown_gather`)、ロングピッチ段染め | **`[並太] ショートピッチ段染めウール（3m周期）` × `アラン・ダイヤ＆ボッブル模様 (15目×12段)`**<br>4 プライ撚り目、ダイヤ交差、立体玉編み (`mb`)、3m 周期ショートピッチ多色変化 |

---

## KEITO-Mobile（ブラウザ完結・オフライン PWA）

`mobile/` サブプロジェクトは、Desktop 版と同一のトポロジー・物理緩和モデルを TypeScript / WebGPU へ移植した静的 PWA です。GitHub Pages（https://octpath.github.io/keito/）からそのまま利用できるほか、ホーム画面へ追加することでフルスクリーンかつオフラインで動作します。

### モバイル実機での PWA インストール手順

- **Android (Chrome)**: https://octpath.github.io/keito/ を開き、右上のメニュー（`⋮`）→「ホーム画面に追加」→「インストール」
- **iOS / iPadOS (Safari)**: https://octpath.github.io/keito/ を開き、共有ボタン（`↑`）→「ホーム画面に追加」

### 主な技術仕様

- **物理緩和ソルバー（脱 PyTorch）**: 全エネルギー項の解析勾配と $O(M)$ 3D 空間ハッシュによる **WebGPU Compute Shader (WGSL)** バックエンドを搭載し、非対応環境では **CPU Web Worker** へ自動フォールバック。インプレース緩和アニメーションおよび物理キー別 LRU キャッシュに対応。
- **リアルタイム描画（脱 Blender）**: 実寸（mm）ベースのプロシージャル撚り溝・異方性 Sheen・ネップ／杢／段染めシェーダーと 2 層起毛モヘアハローを実装。操作停止時のマルチサンプル **静止ソフトシャドウ蓄積表示** と **3D 回転表示** をシームレスに切り替え可能。
- **タッチ編集 UI・オフライン永続化**: スマホ縦 3 タブ ⇄ iPad 横／PC 2 ペインの自動切替、JIS 編み目記号タッチ編集（編み進み段定規・ピンチズーム・範囲リピート複製）、`IndexedDB` によるローカル保存、Desktop 版と完全互換の `.yaml` / `.csv` 入出力および印刷用ベクター `.svg` エクスポートに対応。

### ローカル開発・テスト・ビルド（Node.js 22）

```bash
cd mobile
npm install
npm run dev      # 開発サーバー起動 (http://localhost:5173)
npm test         # ユニット・解析勾配・Python パリティテスト実行
npm run build    # TypeScript 型検査 ＋ PWA 静的ビルド (mobile/dist/)
```

---

## 主な機能（Desktop Studio & CLI）

### 1. マイ糸帳（Yarn Library）
- **4 種類のカラー表現**:
  - **単色 (`solid`)**: 天然繊維の微細な明暗ムラ付き単色表現
  - **杢・メランジ (`melange`)**: 2〜4 色の配合比と粒度（霜降り〜引き揃え風）
  - **ツイード (`tweed`)**: 地色＋ネップ粒の色・粒径・頻度
  - **段染め・グラデーション (`gradient`)**: 2〜10 色・区間長指定、Oklab 知覚色空間補間＋プライ位相ジッター、繰り返し方式（循環 / 折り返し / 片道 1 玉完結）、配色リボン、およびロングピッチ（最大数百 m）を自動縮小して確認できる **「1 サイクル・メリヤス 3D プレビュー」**
- **完全排他の 3 モード太さ・ゲージ・物性設定**:
  - **市販ラベルから (`label`)**: 10cm ゲージ・玉の重さ (g)・糸長 (m)・素材混率 (%)・紡績タイプから線密度 (tex)・純繊維径・空隙率・柔らかさ（潰れやすさ・弾性）を自動逆算
  - **かんたんゲージ (`simple`)**: 日本の市販太さ区分（中細〜極太）＋ 10cm 目×段＋ 3 段階の風合い（すっきり強撚／標準／ふっくらバルキー）
  - **カスタム手動 (`manual`)**: 0.01mm 単位の有効太さ、10cm 目×段／太さ自動比例／無次元比率（ $\lambda, \alpha$ ）、連続物性スライダーを直接指定
- **表面質感・リアルタイム確認**:
  - プライ本数・S/Z 撚り・撚りピッチ・凹凸、低密度ストレートから 2 レイヤー合成の起毛ハローまでの毛羽立ち、スラブ（太細ムラ）
  - Blender を起動せず描画する **1 本糸リアルタイムプレビュー**

### 2. JIS 準拠 編み図エディタ（Chart Editor）
- **JIS L 0201 準拠の SVG 編み目記号フルセット**:
  - 基本目（表目・裏目・ねじり目・裏ねじり目・すべり目・浮き目・玉編み）
  - 交差編み（表×表・表×裏・中央固定束を含む 2〜6 目幅の左上／右上交差）
  - 減らし目 10 種（表目・裏目の左上／右上 2 目一度、中上／左上／右上 3 目一度）
  - 増し目・透かし目 10 種（かけ目、右／左ねじり増し目、巻き増し目、右／左増し目、1 目から 2〜5 目編み出し）
  - **目なし（`.` グレーアウト）の方向別自動整列** ＆ 段追加時の引き継ぎ
- **大判編集・リピート支援**:
  - 最大 **120 目 × 100 段** 対応、ズームスライダー＆全体フィット、差分 SVG 描画によるドラッグ塗り
  - 複数段の上方向リピート複製／貼付、複数列の左方向リピート複製／貼付（交差スパン境界の自動保護）
- **形状・端処理モード**:
  - **平編み（往復編み）** / **輪編み（円筒 360°）**
  - 下端：**切りっぱなし** / **作り目 (`cast_on`・指でかける作り目)**
  - 上端：**切りっぱなし** / **伏せ目 (`bind_off`・2 本脚 PSSO 鎖止め)** / **上部をしぼる (`crown_gather`・ニット帽トップ成形)**

### 3. 3D 物理シミュレーション＆レンダリング
- **実物準拠の Ω キーホールループトポロジー**: 正立 V 字の噛み合い構造、裏表 Z 前後関係、平編み／輪編み・増減目・端処理の 1 本連続中心線を自動生成。
- **PyTorch GPU/CPU 物理緩和 ＆ 高速着せ替えキャッシュ**: 伸縮・曲げ・非隣接線分接触反発・ブロッキング拘束をエネルギー最小化。同じ編み図×同じ物理キー（太さ・ゲージ・物性）であれば物理緩和をスキップし、色・段染め・毛羽・光沢のみを再描画可能。
- **推定消費糸長（m）の算出**: 非表示ダミー余白を除いた可視 3D 中心線長から消費糸長（`estimated_yarn_length_m`）を算出し、Studio・CLI・比較カタログで確認可能。
- **Headless Blender 4.2 Cycles 多視点レンダリング＆出力**: 平編み 3 視点（表・斜め・裏）／輪編み 4 視点（正面・斜め・背面・真上）の一括撮影（`.webp`）と、Draco 圧縮＋撚りノーマルマップ＋頂点カラー（`COLOR_0`）入り軽量 3D モデル（`.glb`）を出力。
- **編み物レシピ PDF 出力（`keito pdf`）**: 多視点 3D 画像・毛糸スペック・推定消費糸長・記号凡例と、1 ページ全体収めベクター JIS 編み図を 1 冊の PDF として出力。

---

## 同梱プリセット（`examples/`）

初期ファーストビューは **`[極太] 無染色原毛杢ウール（ブラウン杢）` (`undyed_heather_bulky.yaml`) × `アラン・ツインケーブル模様 (14目×10段)` (`aran_twin_cables_14x10.csv`)** に設定されています。

### プリセット毛糸（全 10 種：`examples/yarns/`）

| ファイル名 | 名称 | パターン | 有効径 |
|---|---|---|---|
| `undyed_wool_fingering.yaml` | `[中細] 無染色ナチュラルウール（生成り）` | `solid` | `1.80 mm` |
| `long_gradient_cake_dk.yaml` | `[合太] ロングピッチ・グラデケーキ（1玉完結375m）` | `gradient` | `2.50 mm` |
| `variegated_autumn_dk.yaml` | `[合太] オータム段染めウール（14m周期）` | `gradient` | `2.55 mm` |
| `worsted_wool_solid.yaml` | `[並太] 定番ストレートウール（ブラウン）` | `solid` | `2.89 mm` |
| `short_gradient_worsted.yaml` | `[並太] ショートピッチ段染めウール（3m周期）` | `gradient` | `2.89 mm` |
| `wool_solid_aran.yaml` | `[アラン] ナチュラルメリノウール（単色・生成り）` | `solid` | `2.60 mm` |
| `brushed_alpaca_mohair_aran.yaml` | `[アラン] 起毛アルパカモヘア（深プラム杢）` | `melange` | `2.60 mm` |
| `handspun_slub_aran.yaml` | `[アラン] 手紡ぎ風インディゴスラブ（太細ムラ）` | `melange` | `2.80 mm` |
| `donegal_tweed_slub.yaml` | `[アラン] ドネガル風ネップツイード（オートミール）` | `tweed` | `3.00 mm` |
| `undyed_heather_bulky.yaml` | `[極太] 無染色原毛杢ウール（ブラウン杢）` | `melange` | `4.00 mm` |

### プリセット編み図（全 12 種：`examples/patches/`）

| ファイル名 | 名称 | サイズ | 編み方 / 端処理 |
|---|---|---|---|
| `aran_twin_cables_14x10.csv` | `アラン・ツインケーブル模様 (14目×10段)` | `14×10` | 平編み (`cast_on` / `bind_off`) |
| `beanie_rib_crown_hat.csv` | `輪編みリブ＆放射減らし目ニット帽 (48目×30段)` | `48×30` | 輪編み (`cast_on` / `crown_gather`) |
| `cabled_beanie_96x56.csv` | `輪編みケーブル模様ニット帽（フルサイズ 96目×56段）` | `96×56` | 輪編み (`cast_on` / `crown_gather`) |
| `lace_eyelets_motif.csv` | `ダイヤ透かし編みレース模様 (13目×12段)` | `13×12` | 平編み (`open` / `open`) |
| `seed_swatch_10x10.csv` | `かのこ編みスウォッチ（作り目・伏せ目 10目×10段）` | `10×10` | 平編み (`cast_on` / `bind_off`) |
| `twisted_rib_10x10.csv` | `ねじり1目ゴム編み（作り目・伏せ目 10目×10段）` | `10×10` | 平編み (`cast_on` / `bind_off`) |
| `aran_diamond_15x12.csv` | `アラン・ダイヤ＆ボッブル模様 (15目×12段)` | `15×12` | 平編み (`open` / `open`) |
| `aran_cable_8x6.csv` | `基本の2×2ケーブル交差 (8目×6段)` | `8×6` | 平編み (`open` / `open`) |
| `basic_stockinette.csv` | `基本のメリヤス編み (12目×10段)` | `12×10` | 平編み (`open` / `open`) |
| `basic_garter.csv` | `基本のガーター編み (12目×10段)` | `12×10` | 平編み (`open` / `open`) |
| `basic_rib_1x1.csv` | `基本の1目ゴム編み (12目×10段)` | `12×10` | 平編み (`open` / `open`) |
| `basic_rib_2x2.csv` | `基本の2目ゴム編み (12目×10段)` | `12×10` | 平編み (`open` / `open`) |

---

## 動作要件（Desktop 版）

- **OS**: Linux 推奨（Ubuntu 22.04 動作確認済み。Docker Compose 利用時はホスト OS を問いません）
- **Python**: 3.11 以上 ＋ [`uv`](https://docs.astral.sh/uv/)
- **Blender**: **Blender 4.2 LTS**（`/usr/local/bin/blender` または `PATH` 上に配置。`.venv` 内の `bpy` は使用せずサブプロセス連携）
- **GPU**: NVIDIA CUDA 対応 GPU 推奨（PyTorch 物理緩和および Blender Cycles OptiX/CUDA を高速化。GPU 非搭載環境では CPU フォールバックで動作）
- Docker 利用時: Docker Compose ＋ NVIDIA Container Toolkit（GPU 使用時）

---

## セットアップ & 起動手順（Desktop 版）

### 方法 A: Docker Compose / Dev Container（推奨・Blender 4.2 / Node.js 22 同梱）

リポジトリ同梱の `docker/Dockerfile` と `compose.yaml` で CUDA 12.2 + Blender 4.2.4 LTS + Node.js 22 + `uv` 環境を一括構築できます。

```bash
git clone https://github.com/octpath/keito.git
cd keito

# コンテナをビルド・起動（ポート 8000 / 5173 を公開）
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

---

## CLI コマンド一覧

すべてのサブコマンドは `-v` / `--debug` オプションでタイムスタンプ付きの詳細進捗ログを標準エラーへ出力できます。

| コマンド | 用途 | 実行例 |
|---|---|---|
| `keito serve` | Web Studio（マイ糸帳＆編み図エディタ）を起動 | `uv run keito serve --port 8000` |
| `keito validate` | パッチ CSV・糸 YAML の構文と整合性を検証 | `uv run keito validate --patch examples/patches/aran_twin_cables_14x10.csv --yarn examples/yarns/undyed_heather_bulky.yaml` |
| `keito relax` | PyTorch 物理緩和を実行し JSON キャッシュ＆デバッグ HTML を出力 | `uv run keito relax --patch examples/patches/aran_twin_cables_14x10.csv --yarn examples/yarns/undyed_heather_bulky.yaml` |
| `keito render` | 物理緩和＋Blender 4.2 レンダリング（`.webp` / `.glb`）を実行 | `uv run keito render --patch examples/patches/beanie_rib_crown_hat.csv --yarn examples/yarns/variegated_autumn_dk.yaml` |
| `keito preview` | 既存緩和キャッシュ JSON から糸の色・質感だけ高速着せ替え描画 | `uv run keito preview --cache outputs/cache/patch__yarn.json --yarn examples/yarns/short_gradient_worsted.yaml` |
| `keito batch` | 1 つの編み図に対し複数糸を一括シミュレートし比較カタログ HTML を生成 | `uv run keito batch --patch examples/patches/aran_twin_cables_14x10.csv --yarn-dir examples/yarns` |
| `keito pdf` | 多視点 3D 画像＋ 1 ページ全体収めベクター JIS 編み図のレシピ PDF を生成 | `uv run keito pdf --patch examples/patches/beanie_rib_crown_hat.csv --yarn examples/yarns/variegated_autumn_dk.yaml` |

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
│   ├── services/        # UI 非依存サービス層（糸帳・編み図・単糸・スウォッチ・PDF）
│   ├── web/             # FastAPI アダプタ・SSE ジョブ管理・Studio フロントエンド
│   └── cli.py           # CLI エントリポイント (`keito`)
├── docs/images/         # README 用ショーケース画像 (`.webp`)
├── examples/            # 同梱のサンプル編み図 (`patches/`) ＆ プリセット糸 (`yarns/`)
├── mobile/              # ブラウザ完結・オフライン PWA 版 KEITO-Mobile (Vite + TS + Three.js + WebGPU)
├── library/             # ユーザーが Studio で保存するローカル領域（Git 管理対象外）
├── outputs/             # レンダリング・キャッシュ出力先（Git 管理対象外）
├── tests/               # 単体・結合テストスイート (`pytest`)
├── docker/              # CUDA + Blender 4.2 LTS + Node.js 22 開発用 Dockerfile
├── compose.yaml         # Docker Compose 設定
└── SPEC.md              # Phase 1 初期設計時のアーキテクチャ仕様メモ
```

---

## 開発・テスト

```bash
# Desktop (Python)
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -v

# KEITO-Mobile (TypeScript / Vitest)
cd mobile && npm test && npm run build
```

---

## ライセンス

[MIT License](./LICENSE) — Copyright (c) 2026 octpath
