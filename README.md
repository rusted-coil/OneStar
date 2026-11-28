# OneStar
ソードシールド乱数調整ツール

## Windows でのビルドと確認

Visual Studio の「C++ によるデスクトップ開発」、Windows SDK、.NET Framework 4.8 と 4.7.2 のターゲティングパックを使用します。CUDA 版には、Visual Studio に対応する NVIDIA CUDA Toolkit と、その Visual Studio Integration が必要です。最初のビルドでは NuGet パッケージを復元します。

プロジェクト直下の PowerShell で実行してください。

| コマンド | 作成するもの・実行するテスト |
| --- | --- |
| `.\build.ps1` | Release x64 の CUDA 版 |
| `.\build.ps1 -GpuTest` | CUDA 版をビルドし、CPU・フォーム・データと GPU 実機の回帰テストを実行 |
| `.\build.ps1 -CpuOnly -Test` | CUDA Toolkit がない環境向けの Release x64 版と CPU・フォーム・データのテスト |
| `.\build.ps1 -CpuOnly -FullCpuTest` | 通常の回帰テストに加え、★1～2・5値・6値それぞれの既知例を CPU で全件検索（長時間） |
| `.\build.ps1 -Platform x86 -Test` | 32 ビット CPU 版と同じ回帰テスト |

GUI は `OneStar\bin\Release\x64\OneStar.exe` に出力します。CPU 専用 x64 版のサブディレクトリは `x64-cpu`、32 ビット版は `x86` です。デバッグ版には `-Configuration Debug`、複数の CUDA Toolkit から選ぶ場合は `-CudaVersion 11.5` のように指定できます。ビルドまたはテストの失敗時は終了コードが非ゼロになります。

乱数探索と CUDA の修正内容、測定条件、検証範囲は[改善記録](IMPROVEMENTS.ja.md)にまとめています。

### Untranslated Messages
Please edit Data/Language**.json and give a pull request.
* English: Data/LanguageEn.json
  * Please translate any unsuitable messages.
<!--* 簡体中文: Data/LanguageZh.json-->
<!--* 繁體中文: Data/LanguageZh_TW.json-->
