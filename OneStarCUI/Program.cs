using System;
using System.Diagnostics;
using OneStarCalculator;

namespace OneStarCUI
{
    internal static class Program
    {
        private static int Main()
        {
            try
            {
                if (SeedSearcher.GetCudaDeviceCount() == 0)
                {
                    Console.Error.WriteLine("このサンプルの実行には CUDA 対応 GPU が必要です。");
                    return 1;
                }

                // 既知の巣穴 seed 0x123。ストリンダー（ロー）の同日3V・4Vと翌日3V。
                var searcher = new SeedSearcher(SeedSearcher.Mode.Cuda35);
                searcher.SetCondition(0, 31,28,31,4,31,11, 2,10,2,2,false,4,3);
                searcher.SetCondition(1, 31,10,31,31,31,27, 0,16,2,2,false,4,4);
                searcher.SetCondition(2, 27,21,31,31,18,31, 0,7,2,2,false,4,3);
                searcher.SetTargetCondition(28, 4, 11, 10, 27);

                var timer = Stopwatch.StartNew();
                searcher.Calculate(false, 0, 0, null);
                Console.WriteLine($"{searcher.Result.Count} results ({timer.ElapsedMilliseconds} ms)");
                foreach (ulong seed in searcher.Result)
                    Console.WriteLine($"0x{seed:X16}");
                return searcher.Result.Count == 1 && searcher.Result[0] == 0x123 ? 0 : 1;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine(ex.Message);
                return 1;
            }
        }
    }
}
