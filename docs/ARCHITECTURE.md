# KEITO 技術アーキテクチャ解説

本ドキュメントは、3D 編み地＆ニット帽シミュレータ **KEITO**（Desktop Studio / CLI 版 `src/keito/` およびブラウザ完結 PWA 版 `mobile/src/`）の内部アルゴリズム、数理定式化、毛糸物性モデル、およびレンダリング設計をまとめた技術リファレンスである。

---

## 1. システム全体像とアーキテクチャ

KEITO は、JIS L 0201 準拠の編み図 CSV と実寸毛糸物性 YAML を入力とし、1 本の連続した糸の 3D 中心線トポロジー構築から物理緩和、多視点レンダリング・リアルタイム 3D 描画までを 5 段階のパイプラインで処理する。

```mermaid
flowchart TD
    IN["入力: JIS編み目記号 CSV + 実寸毛糸物性 YAML"]
    S1["① 編み図パース & 編み目依存グラフ (DAG) 構築<br/>patch_parser.py / models/patch.ts"]
    S2["② 多様体サーフェス写像 & 一筆書き 3D 中心線生成<br/>topology/builder.py, shaped.py / core/topology/"]
    S3["③ 均一弧長リサンプリング & 役割別自然長割当<br/>solver/resample.py / core/topology/resample.ts"]
    S4["④ O(M) 空間ハッシュ接触 & 非線形エネルギー最小化<br/>solver/relax.py / core/solver/ (WebGPU / CPU Worker)"]
    S5D["⑤-A Desktop レンダリング<br/>Headless Blender 4.2 Cycles (.webp) & 直立 glTF (.glb)"]
    S5M["⑤-B KEITO-Mobile 描画<br/>Three.js WebGL2 プロシージャル毛糸 + 14灯静止蓄積"]

    IN --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S5D
    S4 --> S5M
```

### Desktop Studio (`src/keito/`) と `KEITO-Mobile` (`mobile/src/`) の対比

| 項目 | Desktop Studio / CLI (`src/keito/`) | `KEITO-Mobile` (`mobile/src/`) |
|---|---|---|
| **入出力フォーマット** | 編み図 CSV・毛糸 YAML を共通利用（`examples/` 共有） | Desktop 版と完全互換の CSV / YAML 入出力、印刷用ベクター `.svg` |
| **トポロジー＆リサンプリング** | Python + NumPy (`builder.py`, `shaped.py`, `resample.py`) | TypeScript 1:1 移植 (`core/topology/`)。`golden_parity_compact.json` およびライブ比較テストで全頂点・自然長・半径誤差 `< 1e-5 mm` を自動検証 |
| **物理緩和バックエンド** | PyTorch（CUDA GPU / CPU 自動切替、自動微分 + Adam） | 全エネルギー項の解析勾配（中心差分誤差 `< 1e-5` F64 / `< 1e-3` F32 検証済）＋ **WebGPU Compute Shader (WGSL)** / **CPU Web Worker** 自動フォールバック |
| **物理キャッシュ管理** | ディスク JSON キャッシュ（`SIMULATION_CACHE_VERSION = 8`、`physics_cache_key` による色・質感変更時の緩和スキップ） | インメモリ LRU キャッシュ（`computePhysicsCacheKey` 世代 `"v9"`、色・質感変更時の 0ms 再着せ替え） |
| **レンダリング方式** | Headless Blender 4.2 LTS サブプロセス（Cycles パストレーシング多視点 `.webp` ＋ Draco 圧縮 `.glb`） | Three.js WebGL2 実寸 mm プロシージャル PBR シェーダー、2 層モヘアハロー、14 灯ソフトシャドウ静止蓄積表示 |
| **配布・実行形態** | FastAPI Web Studio (`keito serve`)、CLI (`keito`)、タブレット向け PDF レシピ出力 (`keito pdf`) | Vite 静的ビルド＋Service Worker 同梱の完全オフライン PWA（`IndexedDB` 永続化） |

---

## 2. 編み図（CSV）から編み目依存グラフ（DAG）への変換

### 生きた目（Live Stitches）のキュー走査と段間目数収支

KEITO の編み図 CSV は日本の編み図記法に従い、 **表面（RS: Right Side）視点・最下行が 1 段目・最上行が最終段** （編み始め＝下、編み終わり＝上）として記述される。`parsers/patch_parser.py` および `topology/shaped.py`（`_build_live_courses`）は、下段（`r = 1`）から上段（`r = H`）へ向かって各段を左から右へ走査し、前段が生成した生きた目（`_LiveNode`）の配列から消費親目インデックス `src` を順次割り当てる [7, 8, 9]。

各記号 $g$ は「下段から消費する親ループ数 $c_{\text{in}}$ （`consume`）」「当段で生成する子ループ数 $c_{\text{out}}$ （`produce`）」「グリッド占有列幅 `span_width`」「RS 表裏符号 `rs_sign`」を持つ統一仕様 `StitchSpec` で定義される。任意の段 $r \ge 2$ に対して、以下の段間目数収支不変条件がパース時に厳密検証される。

$$
\sum_{c} c_{\text{in}}(r, c) = \sum_{c} c_{\text{out}}(r - 1, c) = N_{r-1}, \qquad N_r = \sum_{c} c_{\text{out}}(r, c) \ge 1
$$

### JIS 編み目記号と DAG 入出次数・空間交差属性

| 分類 | CSV トークン | 日本式呼称 | $c_{\text{in}} \to c_{\text{out}}$ | 幅 (`span`) | 表裏符号 / 空間重なり順（RS 視点 `+n`＝表, `-n`＝裏） |
|---|---|---|---:|---:|---|
| **基本目** | `k` / `p` | 表目 / 裏目 | `1 → 1` | 1 | `k`: `+1`（V 脚が `+n`） / `p`: `-1`（コブ・シンカーが `+n`） |
| **ねじり目** | `kt` / `pt` | ねじり目 / 裏ねじり目 | `1 → 1` | 1 | `kt`: `+1`, `pt`: `-1`。基部首元で左右脚を `±twist_z_scale * depth_z` で交差 |
| **すべり目・浮き目** | `sl` / `fl` | すべり目 / 浮き目 | `1 → 1` | 1 | 下段の親ループを上段へ縦延長し、当段の横渡り糸を `sl`: `-n`（裏）, `fl`: `+n`（表）に配置 |
| **玉編み** | `mb` | 玉編み（ボッブル） | `1 → 1` | 1 | `+1`。中腹ループを `bobble_z_scale * depth_z` へ前面突出し `BobbleMarker` を記録 |
| **目なし** | `.` | 目なし（グレーアウト） | `0 → 0` | 1 | 生きた目を消費・生成しない成形用プレースホルダ（交差継続用 `_` とは区別） |
| **2 目一度（表）** | `k2tog` / `skp` (`ssk`) | 左上 2 目一度 / 右上 2 目一度 | `2 → 1` | 1 | `k2tog`: 左親=`+n` (FRONT), 右親=`-n` (BACK) / `skp`: 右親=`+n`, 左親=`-n` |
| **3 目一度（表）** | `cdd` / `k3tog` / `sk2p` | 中上 / 左上 / 右上 3 目一度 | `3 → 1` | 1 | `cdd`: 中央=`+n`, 左右=`-n`（左右間に `sub_z` 段差） / `k3tog`: 左＞中＞右 / `sk2p`: 右＞中＞左 |
| **減らし目（裏）** | `p2tog`, `ssp`, `p3tog_c`, `p3tog`, `sssp` | 裏目の 2 目・3 目一度 | `2→1`, `3→1` | 1 | `-1`。親ループの前後重なり順は表目減らし目と同一規則 |
| **0→1 増し目** | `yo` | かけ目 | `0 → 1` | 1 | `+1`。親を持たず首元の絞りを省いた広幅アーチでレース透かし穴を形成 |
| **0→1 閉増し目** | `m1r`, `m1l`, `m1rp`, `m1lp`, `m1_loop` | 右／左ねじり増し目・巻き増し目 | `0 → 1` | 1 | 親を持たず、渡り糸位置まで脚を下げ（`v_foot_dip = -0.26`）首元をねじって穴を閉じる |
| **多列増し目** | `inc_r`, `inc_l`, `pinc_r`, `pinc_l`, `inc3` | 右／左増し目・3 目編み出し | `1→2`, `1→3` | 2, 3 | 1 つの親ループ頭頂を 2〜3 つの兄弟子ノードへ扇状接続（後続列は `_` で占有） |
| **ケーブル交差** | `CL(A/B)`, `CR(A/B)`, `CL(A/M/B)`, `CR(A/M/B)` | 左上／右上交差（2 束・3 束） | $w \to w$ | $w$ | `CL`: 右束 B を手前（FRONT `+n`）へ左移動、左束 A を奥（BACK `-n`）へ右移動。`CR` は逆。3 束は中央 M を MIDDLE 層に配置（後続 $w-1$ 列は `_`） |

### DAG 構築パターンの構造図

```mermaid
flowchart TB
    subgraph R0["前段 (r - 1) の生きた親ループ列"]
        P0["親 0"]
        P1["親 1"]
        P2["親 2"]
        P3["親 3"]
        P4["親 4"]
        P5["親 5"]
        P6["親 6"]
        P7["親 7"]
        P8["親 8"]
    end

    subgraph R1["現段 (r) の編み目ノード群"]
        C0["通常目 k (1→1)"]
        C1["かけ目 yo (0→1)"]
        C2["左上2目一度 k2tog (2→1)"]
        C3["中上3目一度 cdd (3→1)"]
        C4["CL(kk/kk) 左側 2目 (FRONT +n)"]
        C5["CL(kk/kk) 右側 2目 (BACK -n)"]
    end

    P0 --> C0
    P1 -->|"FRONT (+n)"| C2
    P2 -->|"BACK (-n)"| C2
    P3 -->|"BACK (-n)"| C3
    P4 -->|"FRONT (+n)"| C3
    P5 -->|"BACK (-n, sub_z)"| C3
    P6 -->|"BACK (-n) 右へ移動"| C5
    P7 -->|"FRONT (+n) 左へ移動"| C4
    P8 -->|"FRONT (+n) 左へ移動"| C4
```

上向き接続 `_compute_shaped_forward_links` は各親ループの直上にある子ノードを解決し、`sl` / `fl` が介在する場合は次の非すべり目まで段をまたいで連結する。これにより、前段のループ頭（クラウン）が上段のどの列・どの前後層へ伸びるかが確定する。

---

## 3. 多様体サーフェス写像と一筆書き 3D 中心線トポロジー生成

### ローカル編み地座標 `(u, v, n)` から 3D 空間 `(X, Y, Z)` への多様体写像

`topology/shaped.py` の `_SurfaceMapper`（Mobile 版 `SurfaceMapper`）は、すべてのループ制御点を編み地固有のローカル座標 $(u, v, n)$ （目方向 $u$ 、段方向 $v$ 、表裏法線方向 $n$ ）で記述した上で、編み方モードに応じた滑らかな 3D 多様体へ写像する [4, 6]。

#### 1. 平編み（`knitting_mode == "flat"`）
1 目幅を `pitch_x`、1 段高さを `pitch_y`、基準糸半径を $r_0$ 、前後オフセット基準を `depth_z = depth_z_radius_scale * r_0` として、偶数段・奇数段を往復走査（奇数段 LTR / 偶数段 RTL）しながら平面多様体へ写像する。

$$
(X, Y, Z) = (u, \quad v \cdot \text{pitch}_y, \quad n)
$$

切りっぱなし端（`open`）の場合は外周にダミー余白（既定：上下左右各 2 目・2 段）を自動付与してピン留め境界とし、仕上げ端（`cast_on` または `bind_off`）が有効な場合は左右ダミー余白を 0 として実端セルベッジを生成する。

#### 2. 輪編み（`knitting_mode == "circular"`）
すべての段を一定方向（LTR、周方向角 $u = \theta \in [-\pi, \pi)$ ）で水平閉リング ($v = r$) として生成し、段の切替ステップのみ背面 BOR（Beginning-of-Round, $\theta = \pi$ ）の内壁 ($-1.55 \cdot \text{depth}_z$) に収めることで、1 段目の裾縁に螺旋段差（ジョグ）が生じるのを防ぐ。

各段 $r$ の生きた目数 $N_r$ から自然半径 $R_{\text{nat}}[r] = \max(N_r \cdot \text{pitch}_x / (2\pi), r_{\text{apex}})$ を算出し、3 タップ平滑化 `[0.20, 0.60, 0.20]` を適用する。`top_edge == "crown_gather"` の場合は、減らし目の有無にかかわらず頂点半径

$$
r_{\text{apex}} = \max(2.15 r_0, \quad 0.075 N_{\text{top}} r_0)
$$

へ収束する余弦クォータードーム包絡線 ($\cos(\frac{\pi}{2} t^{1.12})$) を重ね、子午線に沿った段高さ $Y[r]$ を勾配補正付きで積分する。

$$
Y[r] = Y[r - 1] + \sqrt{\max\left(\text{pitch}_y^2 - 0.88 (\Delta R_r)^2, \quad (0.32 \cdot \text{pitch}_y)^2\right)}
$$

子午線接線 $(t_r, t_y) = (\Delta R, \Delta Y) / \sqrt{\Delta R^2 + \Delta Y^2}$ に直交する外向き法線 $(n_r, n_y) = (t_y, -t_r)$ を用い、ローカル座標 $(u, v, n)$ を次式で 3D 空間へ写像する（未減目絞り領域の周方向パッキング比 $\text{pack}(v) \lt 0.78$ では穏やかなプリーツ変調 $p(u, v)$ を加算）。

$$
R_{\text{tot}} = \max\left(0.45 r_0, \quad R(v) + (n + p(u, v)) n_r\right), \qquad
(X, Y, Z) = \left(R_{\text{tot}}\sin u, \quad Y(v) + (n + p(u, v)) n_y, \quad R_{\text{tot}}\cos u\right)
$$

### 初期クリアランス保証と本体・端処理の空間構造

物理緩和前の初期配置で糸同士が串刺し貫通（初期クリアランス不足）を起こすと、接触反発力が逆向きに働いて絡まりが固定化される。KEITO では各構造を「親の広い頭（`±0.29..0.32 du`）の内側を、子の狭い根元（`±0.155 du`）が表裏法線 `±depth_z` を挟んで通過する」幾何双対性で統一設計している。

#### 本体 Ω ループの親子インターロック（横断面：`+Z` 表 / `-Z` 裏）

```text
  +Y (上段方向)
   ^
   |     Row r+1 V字脚 (+s*dz, +-0.155 du)
   |          \   /
   |    ---(=========)---  Row r 頭頂アーチ (-s*dz, v=r+1.28, +-0.29 du)
   |          /   \        ← 上段の狭いV字根元(+-0.155 du)の裏側を通過
   |    ===+         +===  Row r+1 足元・シンカー (-s*dz, v=r+0.84..-0.12)
   |       |         |     ← 下段の広い肩(+-0.32 du, +s*dz)の裏側を通過
   |     Row r 肩 (+s*dz, +-0.32 du)
   +-----------------------------> +X (目方向)
```

- **玉編み (`mb`)**: 中心線自体を `bobble_z_scale * depth_z` へ前面突出させると同時に、緩和後の位置へ自動追従する `BobbleMarker`（`_update_bobble_markers`）を保持し、Blender ではテクスチャ付き玉編みタフト、Mobile では対応 3D マーカーとして描画する。
- **ケーブル立体交差 (`CL` / `CR`)**: `_cable_plane_z` により前面束（FRONT）・中央束（MIDDLE）・背面束（BACK）の Z 通過面を明確に分離し、移動列幅に応じた中間分割点（`cable_cross`）を挿入する。
- **平編み端セルベッジ (`_build_selvedge_turn`)**: 段折り返し点を外側シルエットの内側寄りへ丸く収め、後述の自然長引き締め係数（`0.58`）と合わせて端の膨らみを防ぐ。

#### 下端：指でかける作り目（Long-Tail `cast_on` ＆ `cast_on_join`）

```text
  Row 1 根元:     |  (u - 0.155 du)   |  (u + 0.155 du)    [+s*dz 脚 / -s*dz 足元]
                  |        ___        |
  上向きアーチ:   |      /     \      |  v=+0.18, -0.95*s*dz (Row 1 のV字根元を裏から保持)
                  |   /           \   |  肩: +-0.31 du, v=-0.14, +0.85*s*dz (Row 1 外側を包む)
  水平コード(表): =====================  v=-0.40, +0.88*dz  (s 非依存・全列で +Z 連続)
  水平コード(裏): ---------------------  v=-0.40, -0.88*dz  (s 非依存・全列で -Z 連続)
  目間リム折返:              o           v=-0.45,  0.00*dz  (裏→表へ滑らかに接続)
```

- **表裏符号 `s` 非依存の水平ファンデーション鎖**: 下端コード（表 `+0.88*depth_z`・裏 `-0.88*depth_z`・目間折り返し `0`）を 1 段目の `k`/`p` 符号から分離することで、裏目列下での表面欠落やケーブル下の縦垂れカール（`∪ ∪ ∪`）を解消している。
- **初期クリアランスと四隅収容**: 上向きアーチ肩幅を `±0.31 du`（最終平編み目のみ外側 `0.29 du`）として 1 段目脚（`±0.155 du`）との初期クリアランス `>= 0.53 r0` を確保。平編み開始端（右下）は `u + 0.30 du, v = -0.38, n = +0.62*depth_z`、終端接続 `cast_on_join`（左下）は `u_0 - 0.41 du, v = -0.33` へ収容し、L 字突起や角の穴を排除している。

#### 上端：2 本脚 PSSO 引き抜き伏せ止め（`bind_off`）

```text
  水平鎖リム (v_bo = v_top + 0.46):
     [表脚 +n_bo]   ================\       ================\
                                     )  ← B_k アイレットが B_{k+1} の根元を包囲
     [裏脚 -n_bo]   ----------------/       ----------------/
                          ^   v                   ^   v
  2本脚立ち上がり:        |   |                   |   |   (+-0.145 du, Row H 頭頂内を通過)
  Row H 頭頂:       ---(=========)---       ---(=========)---  (v_top + 0.28, -s*dz)
```

- 各伏せ目リンク $B_k$ （17 制御点、平編み最終目のみ 13 制御点）は最終段ループ $L_k$ の内側（`±0.145 du`）および前目アイレット $B_{k-1}$ の中心を 2 本脚で貫通し、表脚（`+0.96*depth_z`）と裏脚（`-0.96*depth_z`）を水平に寝かせて隣目 $u_{\text{next}} + 0.27 d \cdot \text{du}$ 先で U ターンする。
- リンク中心 Z を `0.42 * s * depth_z` として `u → u_next` 間で滑らかに線形補間することで、ゴム編み・ケーブルの凹凸に追従しつつ `k/p` 境界での急激な Z ジャンプを防ぐ。平編み最終目の糸端は `(u - 0.16*d*du, v_top - 0.22, -1.50*depth_z)` へ裏面内側に引き込む。

---

## 4. 弧長リサンプリングと O(M) 力学エネルギー最小化ソルバー

### 均一弧長リサンプリングと構造別自然長（Rest Length）

`solver/resample.py`（Mobile 版 `core/topology/resample.ts`）は、初期トポロジーの各線分を元の制御点をすべて保持したまま最大刻み幅（`spacing_radius_scale = 0.80`）

$$
\Delta s_{\text{target}} = \text{spacing-radius-scale} \cdot r_0 = 0.80 r_0
$$

以下へ均等細分化し、長い線分間のすり抜けを防止する。同時に、ダミー余白を除いた可視セグメントのみの累積 3D 弧長 $s_i$ （`compute_visible_arc_lengths_mm`）を算出し、推定消費糸長 `estimated_yarn_length_m` [m] と段染めカラー評価の基準座標を確定する。

各線分の自然長 $l_{0,e}$ は構造役割（`seg_groups`）ごとに下表の規則でキャリブレーションされる（下限は通常 `0.15 r0`、端処理・絞り系は `0.18..0.20 r0`）。

| 構造グループ (`g_kind`) | 自然長キャリブレーション規則 | 物理的役割 |
|---|---|---|
| `stitch` / `eyelet` | ゲージ由来ループ長 $(L_{\text{loop}} - 0.20 \cdot \text{pitch}_x) \times \text{rest-length-scale}$ に、かけ目余裕（`1.12`）、ケーブル横飛び余裕（`+0.11 / col`、上限 4 列）、すべり目縦伸び余裕（`+0.30 / row`）を乗じてグループ内初期長比で配分（既定 `rest_length_scale = 0.90`） | 標準メリヤス編みで目標ゲージと自然な張力を再現しつつ、ケーブルや透かし目の過緊張を防ぐ |
| `sinker` | $\min(L_{\text{group}}, 0.20 \cdot \text{pitch}_x)$ | 隣接目間の渡り糸を適度に引き締める |
| `float` | $0.92 \cdot \text{pitch}_x$ | すべり目・浮き目の横渡りフロート張力を制御 |
| `cast_on` / `cast_on_join` | `0.965 * l_init` / `0.88 * l_init` | Long-Tail 作り目コードが本体幅と一致し、左下角が丸く密着する張力へ調整 |
| `bind_off` | `1.00 * l_init` | 2 本脚 PSSO 鎖止めが横に広がりすぎず縮みすぎない中立張力を維持 |
| `selvedge` | 可視端（仕上げ端モード）: `0.58 * l_init` / ダミー端: `0.92 * l_init` | 平編み仕上げ端の耳ループが外側へ膨らむのを抑え、直線的な側面シルエットを保つ |
| `crown_gather` / `crown_gather_lead` | `0.90 * l_init` / `0.96 * l_init` | 帽子トップの絞り糸を緩みなく締める |
| `bor_step` | `1.12 * l_init` | 輪編み背面 BOR 段切替部での上下引きつりを防止 |

### 全ポテンシャルエネルギー E(X) の数理定式化

`solver/relax.py` および `mobile/src/core/solver/energy.ts`・`webgpuSolver.ts` は、全頂点座標 $\mathbf{X} \in \mathbb{R}^{N \times 3}$ に対して次の総ポテンシャルエネルギー $E(\mathbf{X})$ を Adam（ $\beta_1 = 0.8, \beta_2 = 0.95$ 、余弦学習率減衰、`max_disp = 0.12 r0` の頂点移動量クランプ、ウォームアップ期間 35% の半径アニーリング $\beta: 0.25 \to 1.0$ ）で最小化する [1, 2, 3]。

$$
E(\mathbf{X}) = E_{\text{stretch}} + E_{\text{bend}} + E_{\text{contact}} + E_{\text{bound}}
$$

#### 1. 軸方向伸縮項と離散曲げ剛性項
軸方向伸縮項 $E_{\text{stretch}}$ と離散曲げ剛性項 $E_{\text{bend}}$ は、セグメント長 $l_e = \sqrt{\lVert \mathbf{x}_{e+1} - \mathbf{x}_e \rVert^2 + \varepsilon}$ 、単位接線 $\mathbf{t}_e = (\mathbf{x}_{e+1} - \mathbf{x}_e) / l_e$ 、双対長 $\bar{l}_i = \frac{1}{2}(l_{0,i-1} + l_{0,i})$ に対して次式で定義される（輪編み時は `cast_on` / `bind_off` / `crown_gather` リングの始終端を閉じる追加伸縮バネ `edge_ring_closures` を加算）。既定係数は $k_{\text{stretch}} = 140.0, k_{\text{bend}} = 0.22$ である。

$$
E_{\text{stretch}} = \frac{1}{2} k_{\text{stretch}} \sum_{e=0}^{M-1} \frac{(l_e - l_{0,e})^2}{l_{0,e}}, \qquad
E_{\text{bend}} = \frac{1}{2} \left(k_{\text{bend}} r_0^2\right) \sum_{i=1}^{M-1} \frac{\lVert \mathbf{t}_i - \mathbf{t}_{i-1} \rVert^2}{\bar{l}_i}
$$

#### 2. O(M) 空間ハッシュ近傍探索と 2 層楕円接触反発項
接触反発項 $E_{\text{contact}}$ の計算では、弧長距離が $\lvert s_{\text{mid},i} - s_{\text{mid},j} \rvert \ge 2.8 r_0$ かつ膨張 AABB が重なる非隣接線分ペア $(i, j)$ を `neighbor_update_interval = 10` ステップごとに再構築する。Mobile 版（`spatialHash.ts`）では最大半幅の 2 倍強をセル幅とする 3D 均一ハッシュテーブル（27 近傍セル走査・ゼロアロケーション）により $O(M)$ で全ペアを漏れなく抽出する。

各ペアに対して平編み時は楕円計量 $\mathbf{M} = \mathrm{diag}(1, 1, s_z)$ （輪編み時は等方 $s_z = 1$ ）の下で線分間最近接距離 $d_{ij} = \lVert \mathbf{c}_i - \mathbf{c}_j \rVert$ を求め、外層ソフトクッション（`contact_compression = 0.85`）と高剛性内層コア（`core_compression = 0.77`, 倍率 $m_{\text{core}} = 16.0$ ）の 2 層ペナルティを離散化不変な二重弧長重み $w_{ij} = l_{0,i} l_{0,j} / r_0^2$ で積分する（既定 $k_{\text{contact}} = 42.0$ ）。

$$
d_{\text{out},ij} = \beta c_{\text{out}} (r_{\text{col},i} + r_{\text{col},j}), \qquad
d_{\text{core},ij} = \beta c_{\text{core}} (r_{\text{col},i} + r_{\text{col},j})
$$

$$
E_{\text{contact}} = \frac{k_{\text{contact}}}{2 r_0} \sum_{(i,j)} \frac{l_{0,i} l_{0,j}}{r_0^2}
\left(
  \max(0, d_{\text{out},ij} - d_{ij})^2
  + m_{\text{core}} \max(0, d_{\text{core},ij} - d_{ij})^2
\right)
$$

ここで接触コア半径 $r_{\text{col},i}$ にはピッチ比ソフトキャップ（`max_contact_xy_pitch_x_ratio = 0.185` 等、`knee = 0.85` の滑らかな $\tanh$ 上限）が適用され、見かけの太い毛糸径と物理衝突コア径を分離している。この 2 層接触と張力 $E_{\text{stretch}}$ の釣り合いにより、ケーブル交差部の横縮み（Draw-in）、ゴム編みの蛇腹収縮、かのこ編みの立体凹凸が外部からの形状指定なしに自律的に創発する。

#### 3. 端インターロック・支持・水平化・矩形ブロッキング拘束
境界・構造保持エネルギー $E_{\text{bound}}$ に含まれるすべての項は、 $r_0$ によるスケール不変性のため $\frac{1}{2 r_0}$ で正規化される。

**3-1. 端インターロック結合項** ($E_{\text{interlock}}$): ウォームアップ中に作り目・伏せ目・帽子絞り糸が本体の目からすり抜けるのを防ぐため、`cast_on` アーチ頂点と 1 段目左右両脚、`bind_off` 左右立ち上がり脚と最終段頭頂（`k_edge_interlock` $k_{\text{edge-interlock}} = 80.0$ ）、および `crown_gather` アイレットと最終段頭頂（`k_crown_eyelet` $k_{\text{crown-eyelet}} = 95.0$ ）を初期距離 $d_{ab}^0$ （安全な下限・上限へクリップ）で双方向結合する。

$$
E_{\text{interlock}} = \frac{k_{\text{interlock}}}{2 r_0} \sum_{(a,b)} \left(\lVert \mathbf{x}_a - \mathbf{x}_b \rVert - d_{ab}^0\right)^2
$$

**3-2. 下端支持と面外座屈抑制**: 平編み仕上げ端では `cast_on` に $k_{\text{edge-y}} = 7.0$ （`k_edge_y`）の高さ支持を置く一方、無模様の表目／裏目領域のみにセル平均 Z のマット支持（ $k_{\text{block-mat-z}} = 1.0$ ）、同符号隣接セル間の平坦化結合（ $k_{\text{same-stitch-z}} = 6.5$ ）、および 4 象限左右対称アンチロール項（ $k_{\text{stitch-roll-z}} = 48.0$ ）を作用させ、ゴム編みやケーブルの立体感を損なわずに均一メリヤス編みの面外座屈・片流れを抑制する。輪編みでは BOR 段差水平化（ $k_{\text{bor-level}} = 10.0$ ）と帽子絞り半径拘束（ $k_{\text{crown-gather}} = 2.2$ ）が働く。

**3-3. 並進不変な伏せ目水平化項** ($E_{\text{bo-level-y}}$): 伏せ目頂点集合 $\mathcal{B}$ に対し、絶対高さへのピン留めをほぼ廃し（ $0.02 k_{\text{edge-y}}$ ）、初期位置からの Y 変位 $\Delta y_i = y_i - y_{i,0}$ とその集合平均 $\overline{\Delta y}_{\mathcal{B}}$ の偏差のみを罰する（`k_bo_level_y` $k_{\text{bo-level-y}} = 5.5$ ）。

$$
E_{\text{bo-level-y}} = \frac{k_{\text{bo-level-y}}}{2 r_0} \sum_{i \in \mathcal{B}} \left(\Delta y_i - \overline{\Delta y}_{\mathcal{B}}\right)^2, \qquad
\sum_{i \in \mathcal{B}} \frac{\partial E_{\text{bo-level-y}}}{\partial y_i} = 0
$$

鉛直方向の総和力が恒等的に 0 となるため、本体 1 〜 $H$ 段目が自然に縦収縮しても伏せ目全体が抵抗なく沈下追従し、最上段の縦引き伸ばし（ハシゴ穴）が発生しない。

**3-4. 横縮み（Draw-in）不変な矩形ブロッキング列整列項** ($E_{\text{edge-col-x}}$): 等幅平編み仕上げ端（`orig_rows >= 4`）において、上下端の境界段（1〜2 段目および $H-1 \sim H$ 段目）の各列 $c$ の平均 X 座標 $\bar{x}_{A,c}$ を、中央段（`mid_pr`）の同列平均 X 座標 $\bar{x}_{B,c}$ へ結合する（重み $w_g \in \lbrace 24, 36, 48, 64 \rbrace$ ）。

$$
E_{\text{edge-col-x}} = \frac{1}{2 r_0} \sum_{g} w_g \left(\bar{x}_{A,g} - \bar{x}_{B,g}\right)^2
$$

絶対 X 座標を一切拘束しないため中央本体の自然な横縮みを妨げず、上下端だけが元の広い初期幅で突っ張る逆台形歪みを防止する。

### WebGPU Compute Shader (WGSL) 並列実装の要点

`mobile/src/core/solver/compiler.ts` は `ResampledCenterline` と `YarnConfig` からオブジェクト参照や文字列判定を排除し、すべての拘束インデックス・重み・パラメータをフラットな `Float32Array` / `Int32Array`（`CompiledRelaxationProblem`）へ事前コンパイルする。

`mobile/src/core/solver/webgpuSolver.ts` の計算パイプラインは以下の設計で iPad Safari / Android Chrome / Desktop WebGPU すべてで動作する。

- **ストレージバインディング上限適合**: 全コンピュートパイプラインのストレージバッファ数を最大 7 個以内（WebGPU 共通最小上限 8 以内）に抑え、256 バイト整列の動的ユニフォームオフセットで複数ステップを 1 回の `queue.submit()` へバッチ化する。
- **競合フリー勾配加算と 2 パス並列リダクション**: 並列線分・接触ペアからの勾配加算は `atomic<u32>` 上の IEEE-754 CAS ループ（`atomicCompareExchangeWeak`）で排他蓄積する。セル平均や列平均を必要とする項（`plain` / `roll` / `bor` / `edge_col` / `bo_level` / `globalCenter`）は「Accum（グループ和の並列蓄積）→ Scatter（平均差分から各頂点勾配への書き戻し）」の 2 パスカーネルで実装している。
- **超大型メッシュ向けチャンク分割＆2D ディスパッチ**: 96 目×56 段フルサイズ帽子のように候補ペア数が 2,300 万〜3,300 万組に達する場合に備え、`WGSL_CONTACT` は 2D ワークグループディスパッチ（`dispatchCount2D`＋`@builtin(num_workgroups)`、`65,535` 次元上限回避）と `min(maxStorageBufferBindingSize, 64MB)` 単位のチャンク分割アップロードを行う。また $N \gt 80{,}000$ 時は 1 回の GPU サブミットを最大 2 ステップへ分割してモバイル GPU の TDR タイムアウトを回避し、CPU Worker フォールバック時も 1〜2 ステップごとに進捗通知＆キャンセル応答を返す。

---

## 5. 毛糸の実寸物性モデルと設定仕様（YAML）

### 実コード準拠の YAML スキーマ構成

以下は同梱プリセット `examples/yarns/undyed_heather_bulky.yaml` の実ファイル構造に基づく注釈付き仕様である（モデル定義：`src/keito/models/yarn.py` / `mobile/src/core/models/yarn.ts`）。

```yaml
schema_version: 1
id: undyed_heather_bulky
name: "[極太] 無染色原毛杢ウール（ブラウン杢）"
description: 原毛の濃淡2色を撚り合わせたふっくらボリュームのある極太ロービング調杢ウール。

color:
  pattern: melange        # solid | melange | tweed | gradient の判別共用体
  colors:
    - '#604F40'
    - '#DEDACD'
  weights:                # 配合比（合計 1.0 へ正規化）
    - 0.6471
    - 0.3529
  granularity: 0.9        # 0.0 (細かい霜降り) 〜 1.0 (粗い引き揃え杢)

thickness:
  diameter_mm: 4.0        # 見かけの有効太さ [mm]（半径 r0 = diameter_mm / 2）
  plump: true             # 嵩高フラグ（標準比 d/w=0.52 に対し plump=true で 0.58）
  compressibility: 0.72   # 断面潰れやすさ [0.0..1.0]（ベースライン 0.35）
  elasticity: 0.89        # 繊維クリンプ弾性 [0.0..1.0]（ベースライン 0.72）
  slub:                   # 弧長に沿った太細ムラ変調
    amplitude: 0.0
    pitch_mm: 30.0
    irregularity: 0.3
    affect_physics: false

gauge:
  mode: absolute          # absolute (10cm 目×段) | standard (太さ自動比例) | dimensionless (λ, α)
  stitches_per_10cm: 11.0 # pitch_x = 100 / 11.0 = 9.09 mm
  rows_per_10cm: 14.0     # pitch_y = 100 / 14.0 = 7.14 mm

surface:
  fuzz:
    density: 0.86         # 起毛密度 [0.0..1.0]（Cycles: >0.25 で2層合成 / Mobile: >=0.04 でハロー）
    length_mm: 3.4        # 毛羽長 [mm]
  luster:
    roughness: 0.79       # 表面粗さ [0.0..1.0]
    sheen: 0.52           # 羊毛ベルベット光沢強度 [0.0..1.0]
  twist:
    plies: 4              # プライ本数 [1..12]
    pitch_mm: 20.0        # 1 回転の撚りピッチ [mm]
    direction: S          # S 撚り (-1) | Z 撚り (+1)
    definition: 1.0       # 撚り溝の明瞭度 [0.0..1.0]

label_spec:               # 市販毛糸ラベル仕様（省略可：label モード時のみ保存）
  ball_weight_g: 40.0     # 玉の重さ [g]
  ball_length_m: 40.0     # 玉の糸長 [m]
  fibers:                 # 素材混率 [%]（wool/acrylic/cotton/alpaca/mohair/linen/silk/nylon）
    - fiber: wool
      percent: 100.0
  spinning_style: bulky   # crisp | standard | bulky
```

### 物性・撚り・カラーウェイ・起毛パラメータの作用

1. **市販ラベルからの空隙率・連続物性逆算**:
   `label_spec` が指定されると、各素材の乾燥真比重（例：`cotton = 1.54`, `wool/alpaca/mohair = 1.31`, `acrylic = 1.17`, `nylon = 1.14` $\text{g/cm}^3$ ）と線密度 $\text{tex} = 1000 \cdot W_g / L_m$ から純繊維断面径と空隙率（空気含有率）を算出し、`effective_compressibility` と `effective_elasticity` を決定する。
2. **連続物性の物理ソルバーへの反映（`relax_patch` / `resolveSolverConfigForYarn`）**:
   ベースライン（`comp = 0.35`, `elas = 0.72`）からの差分 $\Delta c, \Delta e$ に応じて、以下のようにソルバー定数を連続スケーリングする。
   - 潰れやすい糸 ($\Delta c \gt 0$) ：接触圧縮比と接触剛性を緩和（`comp_scale = clip(1 - 0.24 Δc, 0.84, 1.03)`、`k_contact_scale = clip(1 - 0.42 Δc, 0.70, 1.08)`）し、極太ロービングやバルキー糸が過密座屈せず自然に馴染む。
   - 弾性の高い糸 ($\Delta e \gt 0$) ：自然長をわずかに引き締め（`1 - 0.04 Δe`）、曲げ剛性を増加（`1 + 0.35 Δe`）、マット拘束を軽減（`1 - 0.22 Δe`）して羊毛らしい立体的な戻り・張りを表現する。
3. **撚り位相と圧縮軟化**:
   周方向 UV $u \in [0, 1)$ と実寸弧長 $s$ [mm] から螺旋位相 $\phi(u, s) = 2\pi \cdot \text{plies} \cdot (u \pm s / \text{pitch-mm})$ （`pitch_mm`）を評価する。`effective_compressibility` が高い糸ほどプライ溝の鋭さ指数 `ridgeExp` と有効溝明瞭度 `effDefinition` を自動的に柔らかく減衰させる（`textures.py` および `yarnMaterial.ts` で同一式を共有）。
4. **実測累積糸長が駆動する 4 種の染色モード** ($s$ [m]):
   - `solid`: 単色 `base_color` に繊維方向の微細な明暗ムラ（`variation`）を重畳。
   - `melange`: 2〜4 色を螺旋プライおよび繊維筋に沿って `weights`・`granularity` で混合。
   - `tweed`: 地色上に物理ミリ空間の楕円セルハッシュでカラーネップ（`nep_colors`, `nep_size_mm`, `nep_frequency`）を散在配置。
   - `gradient`: 各ストップの区間長 `length_m` [m] と境界ぼかし `transition`・繰り返し方式 `repeat_mode`（`cycle` / `pingpong` / `once`）に従い、Oklab 知覚色空間で滑らかに補間する。同じ構造でも `3m` ショートピッチ（数段ごとに多色変化）、`14m` 中周期（帽子でボーダー模様）、`375m` ロングピッチ（106m 消費のフルサイズ帽子で裾から頭頂まで片道グラデーション）という実物同様のスケール差がそのまま現れる。

---

## 6. レンダリングパイプラインにおける幾何・光学的工夫

### 急カーブ内側の自己交差（輪切り断面）と段差を同時根絶するチューブ微分幾何

太い毛糸（例： $r_0 = 2.0 \text{ mm}$ ）が裏目コブやケーブル折り返し部で急旋回するとき、中心線曲率 $\kappa$ が $r_0 \kappa \gt 1$ に達する。通常の一定半径チューブ掃引では、軸方向ヤコビアン $1 - r_0 (\mathbf{u} \cdot \boldsymbol{\kappa})$ が凹側で負に反転し、 **管状近傍のスワローテイル自己交差** （面の裏返りと輪切り断面の露出）が生じる。一方、急激な半径クランプや軸方向単調性強制を行うとリング間にフランジ状の段差が発生する。

```text
  [通常の一定半径チューブ (r0*kappa > 1)]        [KEITO 凹側 C^1 ソフト圧縮 + リプシッツ包絡]
        外側 (u·kappa <= 0): 正常                      外側 (u·kappa <= 0): 100% フル太さ (1.0 * r)
        /====================\                         /====================\
       /       中心線         \                       /       中心線         \
      |     /---------\        |                     |     /---------\        |
      |    |    \ /    |       |                     |    |   _____   |       |
      |    |     X     |  ← 凹側で面が裏返り         |    |  /     \  |  ← 凹側のみ r_eff*k < 0.60
      |    |   (断面)  |    輪切り断面が露出         |    |           |    かつ |dr_eff/ds| <= 0.048
```

`mobile/src/viewer/yarnMeshBuilder.ts` はゼロアロケーション構造体 `TubeScratch` 上で以下の 6 パス処理を実行し、 **外向き反転面 0・軸方向折り返し 0・急激な半径段差 0・外側 100% フル太さ維持** ($\lvert \partial_s r_{\text{eff}} \rvert \lt 0.08$) を同時に満たす。

**1. 前平滑化＋均一 3 次 B-spline 細分化＋Bishop フレーム**: 離散制御点に軽い `[0.15, 0.70, 0.15]` 平滑化を施した上で 3 次 B-spline 補間（既定 `subdiv = 3`）と Parallel-Transport（Bishop）フレーム $(\mathbf{T}, \mathbf{N}, \mathbf{B})$ を計算する。

**2. 外側不変・凹側限定の有理ソフト圧縮** ($C^1$): 各周方向単位ベクトル $\mathbf{u}(\theta)$ に対し、隣接区間も含めた正曲率射影 $k_+ = \max(0, \mathbf{u}\cdot\boldsymbol{\kappa}_{\text{mid}}, \mathbf{u}\cdot\boldsymbol{\kappa}_L, \mathbf{u}\cdot\boldsymbol{\kappa}_R)$ と無次元曲率 $x = r k_+$ を評価する。 $x \le 0.46$ （外側および通常ループの大部分）は `fReq = 1.0` で 100% フル太さを維持し、 $x \gt 0.46$ の極端な凹側のみ次式で滑らかに圧縮する。

$$
f_{\text{req}}(x) = \frac{0.46 + \dfrac{0.14 (x - 0.46)}{0.14 + (x - 0.46)}}{x} \lt \frac{0.60}{x} \implies r_{\text{eff}} k_+ \lt 0.60 \lt 1
$$

**3. 2 パス軸方向リプシッツ下包絡＋リプシッツ保存周方向平滑化**: 弧長 $s$ に沿って前後 2 パスの下包絡（最大勾配 `0.048 mm/mm`）を適用し、さらにその後に最小値型周方向平滑化 $h_j = \min(f_j, 0.20 f_{j-1} + 0.60 f_j + 0.20 f_{j+1})$ を 2 パス行う。凸結合と点ごとの $\min$ に対するリプシッツ閉性により、 $h_j \le f_{\text{req}}$ （自己交差ゼロ）と $\lvert \partial_s r_{\text{eff}} \rvert \le L$ （段差ゼロ）の双方を厳密に保持する。

**4. 変形後曲面の厳密法線と外向き CCW ワインディング**: 側面三角形インデックスを外向き反時計回り `(a, d, b)` / `(b, d, c)` （法線 $\mathbf{B} \times \mathbf{T} = +\mathbf{N}$ ）とし、始終端キャップも外向き閉鎖した上で、変形後メッシュの離散偏微分外積 $\mathrm{normalize}(\partial_\theta \mathbf{S} \times \partial_s \mathbf{S})$ を頂点法線として書き込む（`THREE.FrontSide` カリング下でも破綻ゼロ）。

**5. 超大型メッシュ保護（`> 50,000` 頂点）**: インデックスバッファは常に 32 bit（`Uint32Array`）を使用し、96 目×56 段フルサイズ帽子（物理頂点 約 19.4 万）のような $N \gt 50{,}000$ ケースのみ `subdiv = 1`・`radialSegs = 5` （ $N \gt 100{,}000$ ）へ自動スケールダウンして約 194 万三角形・約 89 MB へ抑える（ $N \le 50{,}000$ の既存プリセットには影響しない）。

### 脱プラスチック光沢・モアレ除去・多重散乱による羊毛 PBR シェーディング

- **モアレ縞の除去と法線勾配の有理クランプ（`yarnMaterial.ts`）**: プライ溝の高さ微分（谷底特異点を防ぐクッション `+0.10` 付き）および逆撚り微細繊維筋に、スクリーンスペース微分 `fwidth(phi)` に基づくナイキスト減衰（`1 - smoothstep(1.6, 4.0, fwidth(phi))`）を適用し、遠景でのレコード溝状モアレを除去している。さらに算出された法線勾配ベクトル $\mathbf{g}$ を $\mathbf{g}_{\text{safe}} = \mathbf{g} / (1 + \lVert\mathbf{g}\rVert / 0.42)$ で最大約 $23^\circ$ に有理クランプし、急角度での法線反転や黒い輪郭縞を防止する。
- **マット羊毛 PBR と GLB 光学補正**: Mobile 版では実効ラフネスを `0.84..0.96`、誘電体鏡面反射 `specularIntensity` を `0.05..0.11`（`ior = 1.22`）に抑え、ローカル拡散色で着色した異方性ベルベット Sheen を加えている [10, 11, 12]。Desktop 版の `.glb` 出力（`render_patch.py`）では、単一バウンス IBL ビューアでの白浮き・暗沈みを防ぐため、`KHR_materials_sheen`（Charlie 光沢）を無効化・`Roughness = 0.96..1.0`・`Specular IOR Level = 0.04` とし、テクスチャにカード混綿ブレンドと暗・中間調 GI リフトを事前焼成した `KEITO_Albedo_GLB` を使用する。
- **カード混綿と羊毛多重散乱トーンリフト**: `yarnMaterial.ts` の `LIGHTS_END_INJECT` では、視線角ベースの空洞可視率 `valleyVis`、暗〜中間調を選択的に持ち上げる非線形多重散乱リフト（`pow(softCol, 0.56)`、強度 `0.76`）、および高輝度部を抑える AgX 風ハイライトショルダー `1 / (1 + 0.38 * diff)` を組み合わせ、Blender Cycles パストレーシング静止画の輝度分位（`p15 / p50 / p85`）へ定量整合させている（例：`undyed_heather_bulky` `p50 = 0.598`、`p85 = 0.702` vs Cycles `0.708`）。

### 2 層起毛（モヘアハロー）合成とスタジオ背景設計

太い 3D 毛羽を 1 本ずつ直接描画すると硬いトゲや針金状に見える問題に対し、Desktop（Blender）と Mobile（Three.js）の双方で **「前景のシャープな糸芯＋極細接線ファイバー」と「背面の拡散起毛ハロー層」を分離合成する 2 層アーキテクチャ** を採用している。

- **Desktop 版（`render_patch.py`）**: `fuzz.density > 0.25` の起毛糸ではシーンを `BodyLayer`（糸本体＋背景＋`IndexOB` マスク）と `FuzzLayer`（`BodyCollection` を Holdout 化した透過レイヤー上の接線ストレイファイバー群）に分離し、Compositor で狭幅・広幅の 2 段階ガウスブラーを掛けて `BodyLayer` へ合成する。
- **Mobile 版（`haloComposer.ts` + `fuzzFibers.ts`）**: `fuzz.density >= 0.04 && fuzz.length_mm >= 0.15` のとき、半解像度オフスクリーンバッファへ法線方向へ膨張（`uInflateMm`）させた糸シルエットをプリマルチプライドアルファで描画し、9 タップ分離ガウスブラー（水平・垂直 2 パス）を適用した背面ハロー層を本体描画の直前に合成する。合成シェーダー（`COMPOSITE_FRAG`）では、低アルファ縁にガンマ補正を直接掛けて白発光する現象を防ぐため、 **リニア色空間でアンプリマルチプライ（`raw.rgb / max(raw.a, 1e-4)`）してからトーンマップ・sRGB 変換・再プリマルチプライ** を行う。前面には Bishop フレームの撚り接線方向へ浅い角度 ($6^\circ \sim 18^\circ$) で立ち上がるインスタンシング遊び毛（`FUZZ_MAX_INSTANCES`: 1,200〜4,000 本）を重畳する。背景は Desktop Cycles と統一したニュートラルスタジオグレー `#686b70` を使用している。

### カメラ正面追従スタジオ照明・14 灯ソフトシャドウ蓄積・座標系設計

- **対称 6 面ドーム IBL とカメラ基底追従ライト（`YarnStage.ts`）**: 天井 ($+Y$) に偏った一般的な環境マップの代わりに 6 面対称ソフトパネルを PMREM ベイクした均一スタジオドーム IBL（`createUniformStudioEnvironment`）を用い、Key・Fill・Rim・Hemisphere の全光源をカメラ基底 $(\mathbf{R}_{\text{cam}}, \mathbf{U}_{\text{cam}}, \mathbf{F}_{\text{cam}})$ に追従配置する。これにより、どの角度から回転閲覧しても正面法線と上面法線の輝度差を 8% 以内（実測 `+7.7%`）に収めている。
- **14 灯ソフトシャドウ＋Halton ジッター線形空間蓄積（`renderSoftShadowStill`）**: `🖼 静止` 表示およびスナップショット保存時は、カメラ前面半球 ($L \cdot \mathbf{F}_{\text{cam}} \gt 0.78$) に配置した 14 方向のソフトボックス光源サンプル（左上正面キー 10 点＋右正面フィル 4 点）と Halton 列 $(2, 3)$ によるサブピクセルカメラジッターをリニア浮動小数点レンダーターゲット上で 14 パス逐次平均蓄積し、最後に 1 回だけ `NeutralToneMapping`＋sRGB 出力を行う。
- **画角・座標系・動的接地シャドウ**: Desktop（65mm 相当・平編み正射影 / 輪編みパース）および Mobile（望遠マクロ `STUDIO_MACRO_FOV = 23°`）ともに周辺パース歪みの少ないスタジオ画角を採用し、glTF / Three.js ともに直立座標系（ $+Y$ 上、 $+Z$ 表）で統一している。Web Studio の `<model-viewer>` では平編みスウォッチ（`flat`）で `shadow-intensity="0"` として板状の床接地影を消し、立体的に自立する輪編み（`circular`）表示時のみ動的に `shadow-intensity="0.75"` を有効化する。

---

## 7. 先行研究・関連システムと KEITO の技術的位置づけ

KEITO は、コンピュータグラフィックス・HCI・デジタルファブリケーション分野で蓄積されてきた糸レベル力学シミュレーション [1, 2, 3]、編み目メッシュおよびグラフトポロジー表現 [4, 5, 6, 7, 8, 9]、繊維・プライ外観レンダリング [10, 11, 12]、ならびに対話型編成設計ツール・産業用ニット CAD [13, 14, 15, 16] の知見を基盤としつつ、**日本の手編み記号図（JIS L 0201）と市販手編み毛糸ラベルを扱う手編みユーザーの実用ワークフロー**に特化して設計されている。

### 7.1 アプローチの比較と KEITO の設計上の特徴

| 系譜・代表システム | 入力表現 | 境界・端処理と立体成形 | 物理緩和バックエンド | 糸物性・光学描画と実行形態 |
|---|---|---|---|---|
| **糸レベル布・周期パターン力学**（Kaldor et al. [1], Leaf et al. [2], Cirio et al. [3]） | 3D 糸スプライン初期配置、または単位パターン行列の周期タイリング [2] | 大規模衣服境界または周期境界条件（Periodic BC）による無限反復スウォッチ | C++ / CUDA ソルバー（3D 剛体接触・永続スリップ接触 [3]・GPU 周期緩和 [2]） | 均一径弾性ロッド中心、オフライン／ネイティブ GPU ワークステーション実行 |
| **Stitch Mesh・機械編みコンパイラ**（Yuksel et al. [4], McCann et al. [5], Wu et al. [6], TopoKnit [8], `knitout` [15]） | 3D ポリゴンメッシュ分割、または工業用横編機の針ベッド操作命令列（`knitout` [5, 15]） | 機械編みの増減目・チューブ移し変え・短段成形（端部は機械編成命令に依存） | メッシュ上でのループ緩和、または後段の外部糸レベル物理エンジン連携 | 製造可能性（machine-knittability）保証と編成命令生成が主目的 |
| **対話型 OSS 編成設計ツール**（KnitPick [7], KnitScape [13], Structural Knit Tool [14]） | KnitGraph プログラム [7]、2D カラーワーク格子＋`knitout` [13]、3D 構造編集グラフ [14] | 平編みスウォッチ（境界固定／glue constraint [13]）や立体構造メッシュ成形 [14] | Web 2D/2.5D ばね緩和 [13] または反復エッジ長ソルバー [14] | ブラウザ上で即時対話編集可能（簡易チューブまたはスケルトン描画が中心） |
| **産業用デジタルニット CAD**（SHIMA SEIKI `SDS-ONE APEX` / `APEXFiz`・`yarnbank` [16]） | 産業用編成パッケージ・意匠図データ（横編機生産データ直結） | アパレル製品全体の成形・編成シミュレーション | 商用ネイティブ専用エンジン | 実糸スキャン計測データベース（`yarnbank`）に基づく高精度フォトリアル外観（商用ライセンス環境） |
| **KEITO / KEITO-Mobile（本システム）** | 日本の手編み **JIS 編み目記号 2D CSV**（成形用「目なし `.`」・交差・増減目を含む）＋市販毛糸ラベル YAML | 平編み・輪編みの単一連続糸に加え、**指でかける作り目 (`cast_on`)・2 本脚 PSSO 伏せ目 (`bind_off`)・帽子トップ絞り (`crown_gather`)** を明示生成 | **Python (PyTorch)** と **ブラウザ WebGPU (WGSL) / CPU Worker** の 1:1 数値パリティ実装（ $O(M)$ 空間ハッシュ 2 層接触） | 市販ラベル（g・m・混率・ゲージ）からの空隙率・弾性逆算、実寸糸長駆動の段染め、Cycles 多視点＋モバイル耐折れチューブ＆2 層起毛ハロー（完全オフライン PWA） |

既存の系譜と比較した際の `KEITO` / `KEITO-Mobile` の設計上の特徴は以下の 4 点に集約される。

1. **日本の手編み JIS 編み目記号図からの直接 3D コンパイル**（成形プレースホルダ `.` を含む 2D CSV）: 工業用横編機の低レベル操作命令列（`knitout` [5, 15]）や周期タイリングブロック [2] を中間表現とせず、日本の手編みレシピで標準的な 2D 記号グリッド（表面 RS 視点・減らし目に伴う「目なし `.`」領域・多束ケーブル・玉編みを含む）から直接、生きた目の依存 DAG と多様体初期座標を構築する。これにより、10×10 の平編みスウォッチから 96 目×56 段の輪編みクラウン減らし目ニット帽までを単一のパイプラインで一筆書き生成できる。
2. **完結した編み地端の結び目トポロジーと不変ブロッキング**（指でかける作り目・2 本脚 PSSO 伏せ目）: 周期境界条件 [2] やスウォッチ外周の空間ピン固定（glue constraint [13]）では表現されない「編み始めと編み終わりの実際の端処理構造」を対象とし、表裏符号に依存しない水平ファンデーション鎖を持つ指でかける作り目（Long-Tail `cast_on`）および 2 本脚引き抜き伏せ止め（PSSO `bind_off`）の結び目トポロジーを明示的に生成する。さらに、並進不変な伏せ目水平化項（`bo_level_y`）と横縮み不変な列整列項（`edge_col_x`）を組み合わせることで、本体の自然な縦収縮・ケーブル横縮み（Draw-in）を妨げずに最上段のハシゴ穴や逆台形歪みを防いでいる。
3. **実寸累積糸長による力学形状と段染め周期・必要玉数換算の直結**（メートル単位の実測弧長）: 均一弧長リサンプリングで確定する可視領域のミリ／メートル単位の累積糸長（`estimated_yarn_length_m`）を、物理緩和後の消費糸長・必要玉数見積もりと段染めカラー評価（`gradient` モードの区間長 `length_m`）の双方の基準座標として共有する。これにより、同じ編み図でも 3m ショートピッチ糸と 375m ロングピッチケーキ糸の柄出方の違いが、幾何学的な糸消費量に基づいて一貫して再現される。
4. **Python（PyTorch）と WebGPU（WGSL オフライン PWA）の 1:1 数値パリティとリアルタイム耐折れチューブ描画**: デスクトップ版（PyTorch 自動微分）と誤差 $10^{-5}$ mm 未満で一致する解析勾配・物理コンパイラを TypeScript / WebGPU Compute Shader（WGSL）へ 1:1 移植し、サーバー通信なしの静的オフライン PWA としてスマートフォン・タブレット単体での物理緩和を実現している。描画層では、繊維・プライレベルの光学モデル [10, 11, 12] の知見をリアルタイム WebGL2 向けに簡潔化した実寸プロシージャル撚り溝・2 層起毛ハローに加え、極太糸の急カーブ内側で生じる管状自己交差（断面裏返り）を凹側限定の有理ソフト圧縮と軸方向リプシッツ下包絡で抑えた 3 次 B-spline チューブ、および 14 灯ソフトシャドウ線形蓄積表示を組み合わせている。

### 7.2 参考文献・関連プロジェクト（References）

#### 糸レベル力学シミュレーション（Yarn-Level Cloth Mechanics）

1. Jonathan M. Kaldor, Doug L. James, and Steve Marschner. 2008. **Simulating Knitted Cloth at the Yarn Level**. *ACM Transactions on Graphics (SIGGRAPH 2008)* 27, 3, Article 65. [DOI: 10.1145/1360612.1360664](https://doi.org/10.1145/1360612.1360664)
2. Jonathan Leaf, Rundong Wu, Eston Schweickart, Doug L. James, and Steve Marschner. 2018. **Interactive Design of Periodic Yarn-Level Cloth Patterns**. *ACM Transactions on Graphics (SIGGRAPH Asia 2018)* 37, 6, Article 202. [DOI: 10.1145/3272127.3275105](https://doi.org/10.1145/3272127.3275105) / [Project Page](https://graphics.stanford.edu/projects/yarnsim/)
3. Gabriel Cirio, Jorge Lopez-Moreno, and Miguel A. Otaduy. 2017. **Yarn-Level Cloth Simulation with Sliding Persistent Contacts**. *IEEE Transactions on Visualization and Computer Graphics* 23, 2, 1152–1162. [DOI: 10.1109/TVCG.2016.2592908](https://doi.org/10.1109/TVCG.2016.2592908)

#### 編み目メッシュ・グラフトポロジー・編成コンパイラ（Stitch Graphs & Knitting Compilers）

4. Cem Yuksel, Jonathan M. Kaldor, Doug L. James, and Steve Marschner. 2012. **Stitch Meshes for Modeling Knitted Clothing with Yarn-Level Detail**. *ACM Transactions on Graphics (SIGGRAPH 2012)* 31, 4, Article 37. [DOI: 10.1145/2185520.2185533](https://doi.org/10.1145/2185520.2185533)
5. James McCann, Lea Albaugh, Vidya Narayanan, April Grow, Wojciech Matusik, Jennifer Mankoff, and Jessica Hodgins. 2016. **A Compiler for 3D Machine Knitting**. *ACM Transactions on Graphics (SIGGRAPH 2016)* 35, 4, Article 49. [DOI: 10.1145/2897824.2925940](https://doi.org/10.1145/2897824.2925940)
6. Kui Wu, Xifeng Gao, Zachary Ferguson, Daniele Panozzo, and Cem Yuksel. 2018. **Stitch Meshing**. *ACM Transactions on Graphics (SIGGRAPH 2018)* 37, 4, Article 130. [DOI: 10.1145/3197517.3201360](https://doi.org/10.1145/3197517.3201360)
7. Megan Hofmann, Lea Albaugh, Ticha Sethapakadi, Jessica Hodgins, Scott E. Hudson, James McCann, and Jennifer Mankoff. 2019. **KnitPicking Textures: Programming and Modifying Complex Knitted Textures for Machine and Hand Knitting**. In *Proceedings of the 32nd Annual ACM Symposium on User Interface Software and Technology (UIST '19)*, 5–16. [DOI: 10.1145/3332165.3347886](https://doi.org/10.1145/3332165.3347886) / [CMU Textiles Lab Page](https://textiles.cs.cmu.edu/publications/2019-knitpick/)
8. Levi Kapllani, Chelsea Amanatides, Genevieve Dion, Randall D. Kamien, and David E. Breen. 2021. **TopoKnit: A Process-Oriented Representation for Modeling the Topology of Yarns in Weft-Knitted Textiles**. *Graphical Models* 118, 101114. [DOI: 10.1016/j.gmod.2021.101114](https://doi.org/10.1016/j.gmod.2021.101114) / [arXiv:2101.04560](https://arxiv.org/abs/2101.04560)
9. Kathryn Gray, Brian Bell, Diana Sieper, Stephen Kobourov, Falk Schreiber, Karsten Klein, and Seok-Hee Hong. 2024. **Wooly Graphs: A Mathematical Framework For Knitting**. [arXiv:2407.00511](https://arxiv.org/abs/2407.00511)

#### 繊維・プライレベルの光学外観モデル（Fiber & Ply-Level Appearance Rendering）

10. Pramook Khungurn, Daniel Schroeder, Shuang Zhao, Kavita Bala, and Steve Marschner. 2015. **Matching Real Fabrics with Micro-Appearance Models**. *ACM Transactions on Graphics (SIGGRAPH Asia 2015)* 34, 6, Article 183. [DOI: 10.1145/2818648](https://doi.org/10.1145/2818648)
11. Carlos Aliaga, Carlos Castillo, Diego Gutierrez, Miguel A. Otaduy, Jorge Lopez-Moreno, and Adrian Jarabo. 2017. **An Appearance Model for Textile Fibers**. *Computer Graphics Forum (EGSR 2017)* 36, 4, 35–45. [DOI: 10.1111/cgf.13222](https://doi.org/10.1111/cgf.13222)
12. Zahra Montazeri, Søren B. Gammelmark, Shuang Zhao, and Henrik Wann Jensen. 2020. **A Practical Ply-Based Appearance Model of Woven Fabrics**. *ACM Transactions on Graphics (SIGGRAPH Asia 2020)* 39, 6, Article 251. [DOI: 10.1145/3414685.3417777](https://doi.org/10.1145/3414685.3417777)

#### 対話型 OSS 設計ツール・産業用デジタルニットシステム（Interactive OSS & Industrial CAD）

13. Hannah Twigg-Smith, Emily Whiting, and Nadya Peek. 2024. **KnitScape: Computational Design and Yarn-Level Simulation of Slip and Tuck Colorwork Knitting Patterns**. In *Proceedings of the CHI Conference on Human Factors in Computing Systems (CHI '24)*. [DOI: 10.1145/3613904.3642799](https://doi.org/10.1145/3613904.3642799) / [GitHub (`knitscape/knitscape`)](https://github.com/knitscape/knitscape)
14. Angelica M. Bonilla Fominaya, Aren E. Davey, Andrew Spielberg, and James McCann. 2026. **Design, Fabrication, and Simulation of Structural Knits**. In *Proceedings of the 11th ACM Symposium on Computational Fabrication (SCF '26)*. [DOI: 10.1145/3828611.3845648](https://doi.org/10.1145/3828611.3845648) / [GitHub (`textiles-lab/structural-knit-tool`)](https://github.com/textiles-lab/structural-knit-tool)
15. **Carnegie Mellon Textiles Lab** — `knitout` format specification & open machine-knitting toolchains. [GitHub (`textiles-lab`)](https://github.com/textiles-lab)
16. **株式会社島精機製作所（SHIMA SEIKI MFG., LTD.）** — 産業用ニットデザインシステム `SDS-ONE APEX` / `APEXFiz` およびデジタル糸ライブラリ [`yarnbank`](https://yarnbank.shimaseiki.com/)
