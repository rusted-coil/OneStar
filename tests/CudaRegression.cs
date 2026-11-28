using System;
using System.Diagnostics;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using OneStarCalculator;

namespace OneStar.Tests
{
    internal static class CudaRegression
    {
        private delegate void Observe(int index, int hp, int atk, int def, int spa, int spd, int spe,
            int ability, int nature, int table, int characteristic, bool noGender, int abilityFlag, int guaranteed);

        public static void Run()
        {
            if (SeedSearcher.GetCudaDeviceCount() == 0)
                throw new InvalidOperationException("CUDA regression tests require a CUDA device.");

            CheckFullSearches(true);

            WithNativeSearch(() =>
            {
                SetFive(ObserveNative, true);
                Ok(NativeMethods.SetCudaTargetCondition5(28, 4, 11, 10, 27));
                Ok(NativeMethods.CudaCalcInitialize());
                CheckPartition(0, 0x243E79, 25, 0x87E8145F67D84034UL);
            });

            WithNativeSearch(() =>
            {
                ObserveNative(0, 13,10,31,24,31,31, 1,24,0,2,false,4,3);
                ObserveNative(1, 31,13,31,10,31,31, 0,10,0,0,false,4,4);
                ObserveNative(2, 31,31,11,30,31,4, 2,7,0,5,false,4,3);
                Ok(NativeMethods.SetCudaTargetCondition5(13, 10, 24, 13, 10));
                Ok(NativeMethods.CudaCalcInitialize());
                CheckPartition(0, 0x1A2EB45, 25, 0x24B24FDEDC0D300FUL);
                CheckPartition(3, 0x1A2EB45, 25, null);
            });

            // Rank 59, 60 equations: the reconstructed seed actually took 21 rejected draws.
            WithNativeSearch(() =>
            {
                ObserveNative(0, 24,31,25,31,19,18, 0,8,0,1,true,4,2);
                ObserveNative(1, 31,31,31,31,31,31, 0,8,0,5,true,4,4);
                ObserveNative(2, 31,14,31,31,22,12, 2,9,0,0,true,4,3);
                Ok(NativeMethods.SetCudaTargetCondition6(24, 25, 19, 18, 31, 31));
                Ok(NativeMethods.CudaCalcInitialize());
                CheckPartition(21, 0x2524A150, 30, 0x148CABA2UL);
                if (NativeMethods.SearchCuda(0, 31) == 0 || NativeMethods.GetResultCount() != 0)
                    throw new InvalidOperationException("Invalid CUDA partition accepted or stale results retained.");
            });

            WithNativeSearch(() =>
            {
                ObserveNative(0, 31,12,29,30,31,24, 0,9,0,5,true,3,2);
                ObserveNative(1, 31,30,24,10,31,31, 1,14,0,5,true,3,3);
                ObserveNative(2, 31,10,31,31,23,2, 1,13,0,0,true,3,3);
                Ok(NativeMethods.SetCudaTargetCondition6(12, 29, 30, 24, 10, 9));
                Ok(NativeMethods.CudaCalcInitialize());
                CheckPartition(1, 0xE9C0905, 30, 0xDD6295A4UL);
                Ok(NativeMethods.SearchCuda(0xE9C0906, 30));
                if (NativeMethods.GetResultCount() != 0)
                    throw new InvalidOperationException("A rejected EC match leaked into the next CUDA partition.");
            });

            WithNativeSearch(() =>
            {
                if (NativeMethods.SetCudaCondition(3, 31,31,31,31,31,31, 0,0,0,0,true,3,3) == 0 ||
                    NativeMethods.CudaCalcInitialize() == 0)
                    throw new InvalidOperationException("Invalid observation count accepted.");
            });

            // A later event raid can guarantee no perfect IVs. Its highest stat is 21 (Sp. Def).
            WithNativeSearch(() =>
            {
                ObserveNative(0, 31,22,31,12,30,25, 1,21,0,0,true,3,2);
                ObserveNative(1, 31,31,31,23,31,21, 1,3,1,5,false,3,4);
                ObserveNative(2, 12,17,20,18,21,4, 0,10,2,5,false,4,0);
                Ok(NativeMethods.SetCudaTargetCondition6(22,12,30,25,23,21));
                Ok(NativeMethods.CudaCalcInitialize());
                CheckPartition(0, 0x38ED4BC8, 30, 0x1CUL);
            });

            CheckResultBufferGrowth();
        }

        private static void CheckResultBufferGrowth()
        {
            // Two 6V observations allow 32 and 33 real seeds in these 128-parameter partitions.
            // Reading both in sequence forces the initially 32-slot device buffer to grow.
            uint[] partitions = { 0x40, 0xE8 };
            var gpu = new HashSet<ulong>[] { new HashSet<ulong>(), new HashSet<ulong>() };
            WithNativeSearch(() =>
            {
                SetCrowded(ObserveNative);
                Ok(NativeMethods.SetCudaTargetCondition5(28, 4, 11, 10, 27));
                Ok(NativeMethods.CudaCalcInitialize());
                Ok(NativeMethods.PrepareCuda(0));
                for (int i = 0; i < partitions.Length; ++i)
                {
                    Ok(NativeMethods.SearchCuda(partitions[i], 18));
                    int count = NativeMethods.GetResultCount();
                    if (count != 32 + i)
                        throw new InvalidOperationException($"CUDA result buffer returned {count} seeds, expected {32 + i}.");
                    for (int j = 0; j < count; ++j)
                        gpu[i].Add(unchecked(NativeMethods.GetResult(j) - 3 * 0x82A2B175229D6A5BUL));
                }
            });
            var cpu = new SeedSearcher(SeedSearcher.Mode.Star35_5);
            SetCrowded(cpu.SetCondition);
            cpu.SetTargetCondition(28, 4, 11, 10, 27);
            for (int i = 0; i < partitions.Length; ++i)
            {
                int begin = (int)partitions[i] << 7;
                cpu.CalculateWindow(false, 0, 0, null, CancellationToken.None, begin, begin + 128);
                if (gpu[i].Count != 32 + i || !gpu[i].SetEquals(cpu.Result))
                    throw new InvalidOperationException("CPU and CUDA result sets differ after CUDA buffer growth.");
            }
        }

        private static void SetCrowded(Observe set)
        {
            set(0, 31,28,31,4,31,11, 15,21,2,2,true,0,3);
            set(1, 31,31,31,31,31,31, 15,10,2,1,true,0,6);
            set(2, 31,31,31,31,31,31, 15,10,2,2,true,0,6);
        }

        private static void SetFive(Observe set, bool fixedHidden)
        {
            set(0, 31,28,31,4,31,11, 2,10,2,2,false,4,3);
            set(1, 31,10,31,31,31,27, fixedHidden ? 2 : 0, fixedHidden ? 18 : 16,
                2,2,false,fixedHidden ? 2 : 4,4);
            set(2, 27,21,31,31,18,31, 0,7,2,2,false,4,3);
        }

        internal static void CheckFullSearches(bool gpu)
        {
            if (!gpu)
            {
                var low = new SeedSearcher(SeedSearcher.Mode.Star12);
                low.SetCondition(0, 22,29,23,20,31,31, 0,1,0,3,false,4,1);
                low.SetCondition(1, 31,31,10,31,20,15, 0,23,2,4,true,3,3);
                low.SetCondition(2, 31,30,31,31,31,2, 2,24,0,4,false,2,4);
                CheckFull(low, 1, "CPU low-star");
            }
            var five = new SeedSearcher(gpu ? SeedSearcher.Mode.Cuda35 : SeedSearcher.Mode.Star35_5) { CudaLoopPartition = 8 };
            SetFive(five.SetCondition, false);
            five.SetTargetCondition(28, 4, 11, 10, 27);
            CheckFull(five, 0x123UL, gpu ? "CUDA five-IV" : "CPU five-IV");

            var six = new SeedSearcher(gpu ? SeedSearcher.Mode.Cuda35 : SeedSearcher.Mode.Star35_6) { CudaLoopPartition = 9 };
            six.SetCondition(0, 31,27,3,19,18,31, 1,15,0,3,false,3,2);
            six.SetCondition(1, 31,9,31,31,15,31, 1,18,0,2,false,3,4);
            six.SetCondition(2, 31,31,31,1,31,27, 1,6,0,2,true,4,4);
            six.SetTargetCondition(27, 3, 19, 18, 9, 15);
            CheckFull(six, 0xFA13E146EABEE283UL, gpu ? "CUDA six-IV" : "CPU six-IV");
        }

        private static void CheckFull(SeedSearcher searcher, ulong expected, string mode)
        {
            Console.WriteLine($"Scanning the full {mode} search space for {expected:X16}.");
            var elapsed = Stopwatch.StartNew();
            searcher.Calculate(false, 0, 0, null);
            if (searcher.Result.Count != 1 || searcher.Result[0] != expected)
                throw new InvalidOperationException($"Expected one {mode} den seed {expected:X16}.");
            Console.WriteLine($"Full {mode} search returned {expected:X16} in {elapsed.ElapsedMilliseconds} ms.");
        }

        private static void WithNativeSearch(Action run)
        {
            Ok(NativeMethods.CudaInitialize());
            try { run(); }
            finally { Ok(NativeMethods.CudaCalcFinalize()); }
        }

        private static void ObserveNative(int index, int hp, int atk, int def, int spa, int spd, int spe,
            int ability, int nature, int table, int characteristic, bool noGender, int abilityFlag, int guaranteed)
        {
            Ok(NativeMethods.SetCudaCondition(index, hp, atk, def, spa, spd, spe,
                ability, nature, table, characteristic, noGender, abilityFlag, guaranteed));
        }

        private static void CheckPartition(int rerolls, uint partition, int bits, ulong? expected)
        {
            Ok(NativeMethods.PrepareCuda(rerolls));
            Ok(NativeMethods.SearchCuda(partition, bits));
            if (NativeMethods.GetResultCount() != (expected.HasValue ? 1 : 0) ||
                (expected.HasValue && NativeMethods.GetResult(0) != expected.Value))
                throw new InvalidOperationException($"Unexpected CUDA matches at reroll {rerolls}, partition {partition:X}.");
        }

        private static void Ok(int status)
        {
            if (status != 0)
                throw new InvalidOperationException(Marshal.PtrToStringAnsi(NativeMethods.GetCudaErrorMessage()));
        }
    }
}
