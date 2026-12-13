# OneStar
ソードシールド乱数調整ツール

## 配布版の実行環境

v1.10 は GPU 対応の 64 ビット版を配布します。64 ビット Windows、.NET Framework 4.8 または 4.8.1、Microsoft Visual C++ v14 再頒布可能パッケージ（x64）が必要です。CPU 検索は NVIDIA GPU がない環境でも使えます。GPU で検索する場合は対応する NVIDIA GPU とドライバーを使用します。CUDA ランタイム DLL は配布物に含まれるので、利用者による CUDA Toolkit のインストールは不要です。

## Windows でのビルドと確認

Visual Studio の「C++ によるデスクトップ開発」、Windows SDK、.NET Framework 4.8 と 4.7.2 のターゲティングパックを使用します。CUDA 版には、Visual Studio に対応する NVIDIA CUDA Toolkit と、その Visual Studio Integration が必要です。最初のビルドでは NuGet パッケージを復元します。

プロジェクト直下の PowerShell で実行してください。

| コマンド | 作成するもの・実行するテスト |
| --- | --- |
| `.\build.ps1` | GPU 対応 64 ビット版の配布物をプロジェクト直下の `build\` に作成 |
| `.\build.ps1 -Test` | 配布物だけでフォーム・データと CPU 検索を検証してから `build\` を更新 |
| `.\build.ps1 -GpuTest` | さらに GPU 実機で既知の seed の全探索と回帰テストを実行してから `build\` を更新 |
| `.\build.ps1 -CpuOnly -Test` | CUDA Toolkit がない環境向けの Release x64 版と CPU・フォーム・データのテスト |
| `.\build.ps1 -CpuOnly -FullCpuTest` | 通常の回帰テストに加え、★1～2・5値・6値それぞれの既知例を CPU で全件検索（長時間） |
| `.\build.ps1 -Platform x86 -Test` | 32 ビット CPU 版と同じ回帰テスト |

配布するのは `build\` の中身です。フォルダー構成を保ったまま展開して `OneStar.exe` を起動してください。

```text
build/
  data/                     巣穴・イベント・言語の JSON 6 ファイル
  cudart64_110.dll          CUDA 11.5 でビルドした場合の名前
  OneStar.exe
  OneStarCalculatorLib.dll
```

CPU 専用・32 ビット・Debug は開発検証用です。これらの出力先は `OneStar\bin\<構成>\<プラットフォーム>\` です。デバッグ版には `-Configuration Debug`、複数の CUDA Toolkit から選ぶ場合は `-CudaVersion 11.5` のように指定できます。ビルドまたはテストの失敗時は終了コードが非ゼロになります。

乱数探索と CUDA の修正内容、測定条件、検証範囲は[改善記録](IMPROVEMENTS.ja.md)にまとめています。

### Untranslated Messages
Please edit Data/Language**.json and give a pull request.
* English: Data/LanguageEn.json
  * Please translate any unsuitable messages.
<!--* 簡体中文: Data/LanguageZh.json-->
<!--* 繁體中文: Data/LanguageZh_TW.json-->
