# OneStar の乱数探索・CUDA・UI 診断

対象はコミット `3f0093b`、診断日は 2026-11-28。最優先は、起動直後の GPU 検索が停止する問題、再抽選数 21 で共通の行列計算が配列外に進む問題、正しい観測から seed を取りこぼす問題である。いずれも通常の画面から該当する条件を指定できる。高速化では、CPU の6個体値探索に対する小さな変換表が、測定区間を約 123 ms から 52 ms に短縮した。

文中の「5値」は「3Vから」で使う連続5個体値、「6値」は「2Vから」で使う連続6個体値を指す。「内部 seed」は検索器の検査時点の値で、★3～5の画面はそれを3日分戻した初期巣穴 seed を表示する。

## 最優先の不具合

### 1. 初回の通常 GPU 検索が性格抽選から抜け出せない

新規プロセスで GPU を有効にし、最初に★3～5の通常検索を行うと、フォームは `CudaInitialize()` で性格表を GPU に転送し、その後の `new SeedSearcher(...)` で CPU 側の表を初期化する。実機でこの呼び順を再現し、転送済みの3表の候補数を読み戻すと **0、0、0** だった。逆順では **25、13、12**。候補数がゼロの場合、性格判定に到達したスレッドは棄却ループを終了できない。内蔵 GPU テストを先に行うと正しい順序で初期化され、通常検索の問題が隠れる。テーブル転送と初期化を同じネイティブ操作にまとめ、初回の通常経路を新規プロセスでテストする。ハングするカーネルの実行は避け、転送値とループ条件で確認した。 [通常検索](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L779)・[コンストラクター](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L94)・[GPU 転送](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess.cu#L35)・[性格抽選](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L249)・[内蔵テスト](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1920)

### 2. 再抽選数 21 で行列の消去処理が64列の外へ進む

「2Vから」で再抽選の上下限をともに 21 に設定すると、6値の係数行列は60行に対して **階数59** になる。定数行列と行の選択を独立した GF(2) 計算で再現した。31、47 などでも同じ欠損があり、★1～2でも特性ビットを用いる再抽選155で 57 行に対し階数56となる。既定の 0～3 ではこの欠損を確認していない。

共通の消去ループは全行のピボットが見つかるまで続き、64列を使い切った後に負のシフトと `g_FreeBit[64]` 以降への書き込みに進む。CPU・CUDA とも候補を探索する前に影響する。列数で消去を終了し、実階数、矛盾した方程式、自由変数を扱う必要がある。6値のこの例では自由変数は5ビット・32通りで、現在の CUDA 6値用の16通り固定も同時に修正する。暫定的には該当する行列を検出し、未対応条件を画面へ返せる。 [共通の消去処理](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Data.cpp#L157)・[CPU の前処理](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L141)・[CUDA の前処理](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaCalculator.cpp#L158)・[16通り固定](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L125)

### 3. ★3～5のフォームが未確定の個体値を 0 として探索する

「個体値チェック」は任意で、検索ボタンは確定した値の数を検証しない。内部 seed `2`、再抽選0、1匹目が2V、同日の2匹目が3Vの例では、必要な列は `15,1,3,20,2,19`。フォームは最後を初期値の `0` として渡す。同一候補 `SearchSix(0x3EC9505F)` が、正しい列なら `2`、フォームの列なら未発見を返すことを現行 C++ DLL で確認した。2匹目を選ぶ段階で不足を伝え、検索開始時にも同じ判定を使う。未確定位置を探索する仕様にする場合は、値と確定フラグを別々に持つ。 [個体値チェック](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L524)・[条件列の組み立て](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L840)・[6値の引き渡し](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L879)

再現用の3個体を下に示す。すべて通常の性格表、性別固定、特性フラグ3。個体値の順は H・A・B・C・D・S。特性・性格・個性はネイティブ API の番号。

| 観測 | 個体値 | 特性 | 性格 | 個性 | 固定V |
| --- | --- | ---: | ---: | ---: | ---: |
| 4日目・1匹目 | 31,15,31,1,3,20 | 0 | 19 | 0 | 2 |
| 4日目・2匹目 | 31,31,31,3,20,2 | 1 | 19 | 0 | 3 |
| 5日目 | 7,31,31,31,9,11 | 0 | 16 | 4 | 3 |

### 4. CUDA 5値探索が2匹目の隠れ特性固定で正解を落とす

2匹目の `abilityFlag == 2` で特性を固定した直後に、独立した次の `if/else` が抽選を実行し、固定値を上書きして乱数も消費する。CUI の既知 seed `0x123` を基に、2匹目を隠れ特性固定の観測（特性2、性格18、ローの姿）にすると、CPU は内部 seed `87E8145F67D84034`、GPU は同じ候補を含む区画で0件。比較対照の通常条件では両者とも同じ seed を返した。5値側の分岐を排他的にし、5値・6値・CPU で同一の特性ルールを使う。 [CUDA 5値の分岐](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L381)・[CPU の分岐](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L492)・[CUI の元データ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCUI/Program.cs#L51)

### 5. CUDA は指定範囲外の再抽選数でも一致と判定する

CUDA は前処理の行列を指定回数に合わせるが、復元した候補を順方向に検査するときに最初の個体の実際の再抽選数を照合しない。5値の初期巣穴 seed `9CCA3B7F7434F0FE`、条件列 `13,10,24,13,10`、候補 `0x1A2EB45` で実機再現した。実際の再抽選数0では CPU・GPU とも一致し、3だけを指定すると CPU は0件、GPU は同じ seed を返した。全件検索で 0 と3の双方を含めると同じ seed が重複し得る。CPU と同じ位置で消費数を検証する。結果の重複排除だけでは、範囲外の誤一致が残る。 [CPU の回数照合](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L361)・[CUDA 5値](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L279)・[CUDA 6値](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L275)

### 6. 通常検索中に GPU テストを起動でき、進行中の計算状態を上書きする

通常検索が無効化するのは検索ボタンだけで、GPU テストは別の検索を開始できる。CPU・GPU の前処理は同じグローバル行列を使い、GPU 同士ではホスト・デバイスのポインタや結果件数も共有する。先行する検索が後発検索の条件を使う、あるいは相手が使用中の領域を終了処理で解放する経路がある。重複起動時の実機クラッシュは誘発していない。まず条件設定から終了までを含む単一実行のガードを両入口で共有し、UI は例外時も `finally` で復帰させる。並列検索をサポートするならネイティブ状態を検索ごとのハンドルに分離する。 [通常検索](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L932)・[GPU テスト](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1913)・[共有行列](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Data.cpp#L9)・[GPU ポインタ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess.cu#L5)

## CUDA と C# 境界の安定性

| 優先度 | 条件と影響 | 改善と根拠 |
| --- | --- | --- |
| 高 | CUDA メモリ確保・起動・コピーの戻り値を捨てる。ホスト確保の直後にポインタを参照し、起動や同期転送の失敗が画面で「見つからない」になり得る。デバイス数取得にも失敗を返す契約がない。 | 各 API の結果、起動直後と同期時のエラーを検査し、処理名・CUDA エラーを C# に返す。部分確保済みの領域も解放し、0件と実行失敗を区別する。[確保と参照](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess.cu#L24)・[カーネルと転送](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L490)・[デバイス検出](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaCalculator.cpp#L13)・[NVIDIA のエラー処理仕様](https://docs.nvidia.com/cuda/archive/10.2/cuda-runtime-api/group__CUDART__ERROR.html) |
| 高 | GPU の1区画の結果領域は32件。33件目以降も `atomicAdd` の値を添字に書き込み、ホスト側も32件しか転送していない配列を実件数まで読む。境界の欠落はコードで確認。通常の観測が33件に達する例は未確認。 | 書き込み容量と必要件数を別管理し、超過区画を再分割・再取得する。単純に32件で切ると全件検索の結果を失う。[確保](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess.cu#L18)・[5値の書き込み](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L438)・[6値の書き込み](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L434)・[ホスト側列挙](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L131) |
| 高 | GPU テストが4匹目の `index=3` を設定する。条件構造体のポケモンは4匹分だが個性マスクは3行で、設定時に4行目に書く。カーネルが照合するのは最初の3匹。 | サポートする観測数を UI・構造体・検査で統一する。現在の3観測仕様なら、余分な登録を除き境界で拒否する。[テストデータ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1925)・[条件設定](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaCalculator.cpp#L73)・[構造体](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess.cuh#L65) |
| 高 | CPU の複数の `Parallel.For` ワーカーが同じ `List<ulong>` に同期なしで追加する。同時ヒットでは欠落や件数不整合が起こり得る。早期終了の `Stop()` でも既に走っているワーカーは残る。 | 全件はワーカー別に収集して結合し、最初の1件は単一の勝者を確定させる。結果を書き込む単体テストは複数同時ヒットを生成する。[★1～2](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L199)・[★3～5](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L310) |
| 中 | 公開 `CudaLoopPartition` の初期値0を6値で使うと `1 << (partitionBit - 1)` が負のシフトになる。通常フォームは6値に1を加えるが、ライブラリ直呼びでは再現条件を満たす。反対に分割しすぎると5値では16組の自由変数区画を網羅できず、6値ではグリッドが空になる。現在の起動方式で網羅できる分割ビットは5値が0～15、6値が1～20。公開 `CudaFinalize()` も DLL のエクスポートに存在しない（ビルドした DLL で確認）。 | モード別の有効な分割値を初期化・検証し、設定と解放をひとつの所有者にまとめる。[分割計算](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaCalculator.cpp#L175)・[公開 API](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L85) |
| 中 | Windows x86 の P/Invoke は既定で stdcall、C++ の公開関数は既定の cdecl で、引数の後始末の規約が異なる。C# の既定の bool マーシャリングと C++ の bool の幅も明示されていない。x64 の成功例では x86 固有の不一致を検出できない。 | DLL の境界で呼び出し規約と引数幅を確定し、引数の多い条件設定と64ビット戻り値を x86 でも検査する。x86 用に CPU ソースを直接リンクした DLL で、検索器生成と1回の条件設定は成功した。実際のスタック破損は未確認。[C# 宣言](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L27)・[C++ 宣言](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Calculator.h#L6)・[Microsoft の呼び出し規約](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/calling-conventions) |

大きな再抽選数にはもう一つ表現上の制約がある。5値・再抽選17,398では係数行列の階数は正常な50だが、独立計算で自由変数にビット32が含まれた。CUDA は64ビットの自由変数パターンを32ビットに切って転送するため、このビットを表せない。通常の小さな再抽選数での障害とは影響範囲が異なる。サポート範囲を決め、ネイティブ API で検証するか、パターンの上位側も保持する。[パターン転送](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L474)・[候補構築](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L131)

## 計算と表示で結果が変わる条件

| 現象 | 確認した条件と対処 |
| --- | --- |
| ★1～2でストリンダーの性格が一致しない | 抽選した表の添字を性格 ID と直接比較する。seed `0x123` の2匹目で添字8に対し、ハイの正しい ID 13、ローの正しい ID 18はいずれも不一致。誤った ID 8でのみ同じ seed を回収した。★3～5と同じ変換表を通す。[★1～2の照合](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Calculator.cpp#L349)・[性格表](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Data.cpp#L34) |
| 個性と矛盾する seed が一致する | ★1～2は個性を保存するだけで照合せず、2匹目の個性だけを変えても同じ seed が返った。★3～5でも選択された能力が31かを確認せず EC の許可表を作る。上記の内部 seed `2` の例で1匹目を素早さの個性（実際の素早さ IV は20）に変えても CPU は `2` を返す。順方向計算した個性を照合し、少なくとも31と矛盾する入力を事前に検出する。[★1～2](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Calculator.cpp#L64)・[★3～5 CPU](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L78)・[CUDA](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaCalculator.cpp#L73) |
| 表示上同じ特性を選んでも正解を落とす | `20200309_Sw` の★1ゴースは通常・隠れの全枠が「ふゆう」（PKHeX.Core 20.10.11で特性 ID 26）。UI は同名の通常枠と隠れ枠を別々に並べ、既定の通常枠を選ぶと内部抽選が隠れ枠だった正解を除外する。観測された特性名に対応する全スロットを許可する。[UI の選択肢](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L2098)・[ネイティブ側の判定](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Calculator.cpp#L238) |
| CPU が内部 seed 0 を返せない | 未発見と有効な64ビット値の0を同じ戻り値で表す。★3～5では内部0が初期巣穴 seed `7817EBA09827C0EF` に対応する。また全件検索でも、同一引数の自由変数ループは最初のヒットで return するため、引数ごとの複数解を格納する契約がない。複数解の実例は未確認。発見フラグと値を分け、全件用 API は列挙できる形にする。[CPU 戻り値](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L532)・[C# のフィルター](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L313) |
| EC・OTID・PID の境界で乱数消費がずれる | 初期 seed `00000000DD6295A4` のフレーム0では、現行一覧の EC は `FFFFFFFF`、同梱 Raid Plugin の乱数器で上限を除いて再抽選すると `F8572EBE`。PokéFinder のレイド生成も上限を除く。逆算の固定消費、EC 下位ビットによる枝刈りにも影響するので、一覧と検索を同じ境界ベクトルで検証する。ゲーム機上では未照合。[一覧の3抽選](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/ListGenerator.cs#L71)・[CPU 探索](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L240)・[PokéFinder のレイド生成](https://github.com/Admiral-Fish/PokeFinder/blob/master/Core/Gen8/Generators/RaidGenerator.cpp#L40-L43)・[上限の実装](https://github.com/Admiral-Fish/PokeFinder/blob/master/Core/RNG/Xoroshiro.hpp#L88-L104) |
| イベントの色違い設定が一覧から消える | 同梱イベントの `ShinyType=1` は6行。例として `20211119_Sw` の★5イーブイには 2% 枠（値1）と 5% 枠（値0）がある。画面は同じ表示名で重複を除き、一覧は通常の色違い抽選だけで出力する。さらに変換器は CSV の非空値を1にするが、同梱 DLL の強制色違い分岐は2。元の配信データで符号とスロットを確認してから、モデル・選択肢・出力に保持する。[イーブイの2枠](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/Data/EventDen.json#L2453)・[表示名による統合](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1597)・[色違い判定](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/ListGenerator.cs#L75)・[変換器](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/DenListConverter/Program.cs#L174) |
| 正しいステータスから個体値を計算できない | ★1カジッチュ、Lv15、いじっぱり、「イタズラがすき」、H・A・B・C・D・S が `37/18/29/18/17/11`。IV `0/0/0/31/0/0` で成立するが、実コードで `ArgumentOutOfRangeException`。候補 `[21,26,31]` を短縮した後、元の要素数で次を読む。候補のフィルターを一度だけ適用し、空かどうかを添字参照の前に検査する。[候補の短縮](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/IVCalcNetFramework/Program.cs#L269)・[UI の例外処理](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1441) |

## UI・配布データ・ビルド

- **該当個体がいない巣穴で操作できる。** 巨人の寝床D（巣穴204）のレア `CT014_R` は剣・盾とも★3～5の初手に選べる2V・3Vがいない。フォームは3Vモードを強制し、選択が空でも「情報」から null を参照する。検索も入力検証を通ると同様。モードの成立を候補一覧から決め、利用できないボタンに理由を表示する。繁体字データには同一名の巣穴が重複し、実際の JSON 読み込み後に ID 189 が欠ける。言語間で巣穴 ID 集合を突き合わせると検出できる。[レアのデータ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/Data/AdditionalDen.json#L2542)・[モード決定](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1621)・[情報表示](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1742)・[繁体字の重複](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/Data/LanguageZh_TW.json#L861)
- **再抽選範囲とフレーム上限の異常値を許す。** 再抽選欄の変換失敗を黙って通し、下限が上限を超える場合は未発見として終わる。`int.MaxValue` を含む終端の `++i` は折り返し得る。リストでは負数でも既存の `list.txt` をヘッダーだけで上書きし、最大の正整数ではフレームが折り返す。長いリスト生成も UI スレッドを占有する。両端をまとめて検証し、件数・進捗には十分な幅を使い、リスト出力とキャンセルをバックグラウンドで扱う。[再抽選入力](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L923)・[CPU ループ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L267)・[リスト出力](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/ListGenerator.cs#L43)・[フレームループ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/ListGenerator.cs#L66)
- **イベント更新の中断で次回起動に影響する。** UI で同期 HTTP を行い、配布ファイルを直接切り詰めてから受信データを書き、検証前に成功を表示する。欠損状態での次回起動は `EventList` が null のまま `.Keys` を参照する。異常な JSON や行数・項目の不足も事前検証し、同じディレクトリの一時ファイルを検証後に置換する。現行選択中の巣穴も成功後に再構築する。[更新](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Form1.cs#L1854)・[読み込み](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/EventDenList.cs#L72)・[起動時の列挙](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/RaidData.cs#L206)
- **設定とデータパスが起動ディレクトリに依存する。** 言語・巣穴データ、設定、一覧の相対パスが同じ基準を使う。別の作業ディレクトリから起動すると言語読み込みに失敗し、書き込み不可の場合は設定保存失敗が見えない。配布データを実行ファイル基準、設定を利用者の保存先基準にし、出力先と失敗理由を明示する。[言語読み込み](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Messages.cs#L46)・[設定保存](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/Preferences.cs#L182)
- **通常のクリーンビルドを再現できない。** NuGet は指定の Newtonsoft.Json 13.0.2、PKHeX.Core 20.10.11 を復元した。GUI と個体値計算のプロジェクトは Newtonsoft.Json 12.0.3 を参照し、個体値計算は復元対象外の PKHeX.Core 20.2.9 も参照する。Release x64 ビルドで `MSB3245` と `CS0246` を確認。ネイティブ側は CUDA 10.2 の MSBuild 統合を固定し、本機の11.5では `MSB4019`。作業用コピーで参照先を復元版、CUDA import を11.5に合わせるとソリューションの Release x64 ビルドが完了した。変換器には .NET Framework 4.7.2 から4.8への参照警告が残る。x86 のソリューションビルドはこの環境の PDB リンカーエラー `LNK1101` で完了せず、x86 の確認には別途直接リンクした CPU DLL を使用した。依存関係の一元化、対応ツールチェーンの明記、クリーン環境でのビルドを行う。[GUI の参照](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStar/OneStar.csproj#L78)・[個体値計算の参照](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/IVCalcNetFramework/IVCalcNetFramework.csproj#L76)・[復元設定](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/IVCalcNetFramework/packages.config#L3)・[CUDA import](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/OneStarCalculatorLib.vcxproj#L56)・[変換器の参照](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/DenListConverter/DenListConverter.csproj#L60)
- **変換器は途中までのデータを完成品として残せる。** 入力中の空行で処理を打ち切り、未知のポケモン名を種族番号 `-1` として出力する。数値の変換失敗も出力ファイルを開いた後に起きる。まず全行を型付きデータとして検証し、行番号と項目を返す。読み取り可能な完成データだけを保存し、巣穴・言語ともに配布前のスキーマ検査を加える。[空行・列数](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/DenListConverter/Program.cs#L32)・[種族番号の出力](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/DenListConverter/Program.cs#L135)

## 性能測定

### CPU

Core i7-11700K、MSVC x64 `/O2`。探索本体は C++ から直接呼び出した同一区間、1スレッド、再抽選0、各7回の中央値。試作は係数との AND・パリティ計算を候補ごとに64行繰り返す箇所を、事前計算した 8×256 個の64ビット値（16 KiB）の参照と XOR に置き換えたもの。既知 seed `2`、`0x123` の陽性・陰性は現行と一致した。[★3～5の計算箇所](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L212)・[★1～2の計算箇所](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Calculator.cpp#L181)

| モード | 候補引数の件数 | 現行 | 試作 |
| --- | ---: | ---: | ---: |
| ★3～5・6値 | 500,000 | 122.734 ms | 52.272 ms |
| ★1～2・特性ビットあり | 65,536 | 181.254 ms | 164.439 ms |
| ★3～5・5値 | 1,024 | 85.064 ms | 84.310 ms |

6値では約2.35倍。5値では引数ごとに最大16,384通りの自由変数を調べるため、この変更の効果は1%未満だった。5値は順方向検査の棄却段階別の件数を測り、最も安価な制約で早く絞る方が優先される。C# 側では再抽選1回につき最大約10.7億回の P/Invoke と共有進捗カウンター更新がある。連続区間を一度にネイティブ側に渡し、進捗と結果を区間単位で返す設計は、別途比較する価値がある。上表はこの C# 側の負荷を含まない。[5値の内側ループ](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/SixivCalculator.cpp#L222)・[C# 探索と進捗](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculator/SeedSearcher.cs#L310)

前処理の `ProceedTransformationMatrix` も別に測定した。各ビットを列ごとに調べる行列積を、選択された行の64ビット XOR でまとめる試作では、再抽選0の6値準備が **10.438 → 0.275 ms**、5値は **14.300 → 3.657 ms**、★1～2は **12.058 → 0.155 ms**。各7回の中央値。3モードの再抽選0・3で、生成された行列・解マスク・有効な係数表・自由変数パターンをバイト単位で照合した。この改善が効くのは再抽選ごとの準備時間である。[行列積](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/Data.cpp#L78)

### GPU

GeForce RTX 5070 Ti、ドライバー 621.24、CUDA 11.5・VS 2019 x64、`compute_80` PTX。現行のカーネルを使用。性格表を先に初期化し、3匹の観測と再抽選0を設定した。区画時間は3回のウォームアップ後15回の中央値で、`SearchCuda` の同期転送を含む。「全区画」は1回の全走査で、前処理・初回 JIT を除き、すべての区画の結果回収を含む。候補数は早期棄却前の seed 候補数。

| 既知条件 | 分割 | 1区画の候補数 | 既知 seed のある区画 | 全区画 | 回収した初期巣穴 seed |
| --- | ---: | ---: | ---: | ---: | --- |
| CUI の5値 | 256区画 | 2,147,483,648 | 39.91 ms | 8.389 s | `0000000000000123` 1件 |
| GUI テスト由来の6値 | 512区画 | 33,554,432 | 0.985 ms | 0.490 s | `FA13E146EABEE283` 1件 |

5値の初期設定（分割ビット0）ではこれを1回の巨大なカーネルにまとめる。実機はカーネル実行タイムアウトが有効だった。表示用 GPU で長い単一起動を避けるには、最初を短い区画にし、実測時間から次の区画を決める。区画境界をキャンセル・進捗・エラー回収にも使える。1区画の中央値から他機種や単一起動の所要時間は推定していない。[GPU 分割](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaCalculator.cpp#L175)・[5値のグリッド](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L12)

6値 GPU でも行列積のパリティをまとめる効果を実測した。`parity(a) ^ parity(b)` を等価な `__popc(a ^ b) & 1u` に置き換えた一時ビルドを、同じ GPU、同じ区画で現行版と交互に実行した。各5回のウォームアップ後に各40回を測定し、6値（分割ビット5、区画 `0x16`）は **12.345 → 8.945 ms**、5値（分割ビット8、区画 `0x12`）は **32.473 → 32.479 ms**。すべての試行で既知 seed が1件だけ得られた。約27.5%の短縮は6値のこの区画に対する値である。[6値の行列積](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L116)・[パリティ関数](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess.cuh#L7)

GPU 内では、共有メモリの同じ条件を1ブロック内で多数のスレッドが重複書き込みする。両カーネルは1024スレッド固定で、一部のコピーもこの幅を前提とする。まず各要素を1スレッドだけが初期化する形に直し、同じ結果集合を保つことを確認する。その上でブロック幅・レジスタ使用量・同期転送を測定する。単にブロック幅だけを変えると係数表の一部が未初期化になる。これらの変更による速度向上は未測定。[共有メモリの初期化](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess5.cu#L59)・[結果転送](https://github.com/rusted-coil/OneStar/blob/3f0093b74f7bc14fea5b045e35895ffa13c4b348/OneStarCalculatorLib/CudaProcess6.cu#L492)

## 回帰テストと修正順

1. **再現可能なビルドと基準データを確保する。** 復元したパッケージだけで Release x64 をビルドする。ネイティブ DLL のロード・公開関数・CPU の既知候補は GPU がない環境でも検証できるようにする。GPU 実機では新規プロセスで「通常検索を最初に行う」経路を通す。
2. **停止と配列外アクセスを解消する。** 性格表の転送順、再抽選21の非満階数行列、4匹目登録、結果領域の 0・1・32・33 件境界を固定ケースにする。確保・起動・転送の失敗はテスト用の戻り値で注入し、後始末と次の正常検索まで確認する。
3. **取りこぼしと誤一致を別々に検出する。** 独立した順方向生成から観測を作り、既知 seed の復元と、返った全候補の観測・再抽選範囲への一致を確認する。観測不足、隠れ特性固定、同名特性、ストリンダー両姿、内部 seed 0、EC 境界を含める。CPU・CUDA の集合一致、分割幅を変えた場合の一致、全件と最初の1件の契約も検証する。
4. **ユーザー操作とデータ更新を試験する。** 空の巣穴、言語切替、正しいカジッチュ入力、探索中の GPU テスト起動、キャンセル後の再検索、イベントファイルの途切れた更新と再起動を対象にする。小さなデータ検査で巣穴 ID の欠落、出現率配列、V数の範囲、色指定が異なる重複表示を検出する。
5. **正解集合を固定して高速化する。** 6値 CPU の変換表、行列の前処理、C# と DLL の間の一括処理を単独で比較する。CUDA は6値で実測したパリティの変更を先行し、5値は区画時間と棄却の内訳を測りながら変更する。測定条件として GPU・ドライバー・ビルド・分割・再抽選・早期終了の有無を残す。

本診断では6プロジェクト、同梱レイド・言語データ、C#／C++ 境界を対象にした。既知 GPU 2例は全区画、その他の誤判定は該当候補または小区画で照合した。CPU の全候補総当たり、ゲーム機での観測、他機種・CUDA 10.2 での追試は今回の検証範囲外。性能試作とビルド設定の変更は作業用コピーだけに適用した。
