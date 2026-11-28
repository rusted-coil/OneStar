using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace OneStarCalculator
{
    public partial class SeedSearcher
    {
        public enum Mode { Star12, Star35_5, Star35_6, Cuda35 }

        private const ulong DayStep = 0x82a2b175229d6a5bUL;
        private static readonly SemaphoreSlim NativeGate = new SemaphoreSlim(1, 1);
        private readonly Mode mode;
        private readonly object resultLock = new object();
        public List<ulong> Result { get; } = new List<ulong>();
        public int CudaLoopPartition { get; set; } = 8;

        public SeedSearcher(Mode mode)
        {
            if (!Enum.IsDefined(typeof(Mode), mode)) throw new ArgumentOutOfRangeException(nameof(mode));
            this.mode = mode;
        }

        private static void CheckCuda(int status)
        {
            if (status != 0)
                throw new InvalidOperationException(Marshal.PtrToStringAnsi(NativeMethods.GetCudaErrorMessage()) ?? "CUDA operation failed.");
        }

        public static int GetCudaDeviceCount()
        {
            int count = NativeMethods.GetCudaDeviceCount();
            if (count < 0) CheckCuda(count);
            return count;
        }

        public void Calculate(bool isEnableStop, int minRerolls, int maxRerolls, IProgress<int> p)
        {
            Calculate(isEnableStop, minRerolls, maxRerolls, p, CancellationToken.None);
        }

        public void Calculate(bool isEnableStop, int minRerolls, int maxRerolls, IProgress<int> p, CancellationToken cancellationToken)
        {
            CalculateWindow(isEnableStop, minRerolls, maxRerolls, p, cancellationToken, 0, CandidateLimit());
        }

        private int CandidateLimit()
        {
            if (mode == Mode.Star12) return 1 << 28;
            if (mode == Mode.Star35_5) return 1 << 25;
            return 1 << 30;
        }

        // A bounded CPU window also lets the regression suite exercise the normal pipeline
        // against a known candidate without scanning another billion candidates.
        internal void CalculateWindow(bool firstOnly, int minRerolls, int maxRerolls, IProgress<int> progress,
            CancellationToken token, int begin, int end)
        {
            if (minRerolls < 0 || maxRerolls < minRerolls) throw new ArgumentOutOfRangeException(nameof(minRerolls));
            if (begin < 0 || end < begin || end > CandidateLimit()) throw new ArgumentOutOfRangeException(nameof(begin));
            if (mode == Mode.Cuda35 && (begin != 0 || end != CandidateLimit()))
                throw new ArgumentException("CUDA windows are selected by partition.");

            var inputs = GetSearchSetup();
            try { NativeGate.Wait(token); }
            catch (OperationCanceledException)
            {
                // The search never acquired the gate. Discard results from its previous run.
                lock (resultLock) Result.Clear();
                throw;
            }
            try
            {
                lock (resultLock) Result.Clear();
                if (inputs == null) throw new InvalidOperationException("Missing search conditions.");
                var matches = new HashSet<ulong>();
                var reporter = new SearchProgress(progress);
                reporter.Report(0, 1);
                if (mode == Mode.Cuda35)
                    CalculateCuda(inputs, minRerolls, maxRerolls, firstOnly, matches, reporter, token);
                else
                    CalculateCpu(inputs, minRerolls, maxRerolls, firstOnly, matches, reporter, token, begin, end);

                token.ThrowIfCancellationRequested();
                lock (resultLock)
                {
                    foreach (ulong seed in matches)
                        Result.Add(mode == Mode.Star12 ? seed : unchecked(seed - 3 * DayStep));
                    Result.Sort();
                }
                reporter.Report(1, 1);
            }
            finally { NativeGate.Release(); }
        }

        private delegate int SearchRange(uint begin, uint end, ulong[] buffer, int capacity, int firstOnly);

        private void CalculateCpu(Setup inputs, int min, int max, bool firstOnly, HashSet<ulong> matches,
            SearchProgress progress, CancellationToken token, int begin, int end)
        {
            NativeMethods.InitializeConstData();
            inputs.Apply(mode);
            SearchRange search = NativeMethods.SearchSixRange;
            if (mode == Mode.Star12) search = NativeMethods.SearchRange;
            // Five-IV searches examine up to 16,384 free-variable patterns per argument.
            int chunkSize = mode == Mode.Star35_5 ? 64 : mode == Mode.Star12 ? 2048 : 8192;
            int chunks = (end - begin + chunkSize - 1) / chunkSize;
            long total = ((long)max - min + 1) * chunks;
            long completed = 0;
            var options = new ParallelOptions { CancellationToken = token };
            for (long rerolls = min; rerolls <= max; rerolls++)
            {
                token.ThrowIfCancellationRequested();
                if (mode == Mode.Star12) NativeMethods.Prepare((int)rerolls);
                else NativeMethods.PrepareSix((int)rerolls);

                Parallel.For(0, chunks, options, () => new ulong[8], (chunk, state, buffer) =>
                {
                    uint start = (uint)(begin + chunk * chunkSize);
                    uint stop = Math.Min((uint)end, start + (uint)chunkSize);
                    int count = search(start, stop, buffer, buffer.Length, firstOnly ? 1 : 0);
                    if (count > buffer.Length)
                    {
                        buffer = new ulong[count];
                        count = search(start, stop, buffer, buffer.Length, 0);
                    }
                    if (count < 0 || count > buffer.Length) throw new InvalidOperationException("Invalid native search result.");
                    if (count > 0)
                    {
                        lock (matches)
                        {
                            if (!firstOnly || matches.Count == 0)
                                for (int i = 0; i < count; ++i) matches.Add(buffer[i]);
                            if (firstOnly) state.Stop();
                        }
                    }
                    progress.Report(Interlocked.Increment(ref completed), total);
                    return buffer;
                }, _ => { });
                if (firstOnly && matches.Count != 0) break;
            }
        }

        private void CalculateCuda(Setup inputs, int min, int max, bool firstOnly, HashSet<ulong> matches,
            SearchProgress progress, CancellationToken token)
        {
            int bits = CudaLoopPartition;
            if (bits < 0 || bits > (inputs.Target?.Length ?? 0) * 5)
                throw new ArgumentOutOfRangeException(nameof(CudaLoopPartition));
            if (GetCudaDeviceCount() == 0) throw new InvalidOperationException("CUDA device unavailable.");
            int partitions = 1 << bits;
            long total = ((long)max - min + 1) * partitions;
            long completed = 0;
            NativeMethods.CancellationProbe cancelled = () => token.IsCancellationRequested ? 1 : 0;
            CheckCuda(NativeMethods.CudaInitialize());
            try
            {
                inputs.Apply(mode);
                CheckCuda(NativeMethods.CudaCalcInitialize());
                for (long rerolls = min; rerolls <= max; rerolls++)
                {
                    token.ThrowIfCancellationRequested();
                    CheckCuda(NativeMethods.PrepareCuda((int)rerolls));
                    for (int part = 0; part < partitions; part++)
                    {
                        token.ThrowIfCancellationRequested();
                        int status = token.CanBeCanceled
                            ? NativeMethods.SearchCudaCancelable((uint)part, bits, cancelled)
                            : NativeMethods.SearchCuda((uint)part, bits);
                        if (status == 1) token.ThrowIfCancellationRequested();
                        CheckCuda(status);
                        int count = NativeMethods.GetResultCount();
                        for (int i = 0; i < count; i++)
                        {
                            matches.Add(NativeMethods.GetResult(i));
                            if (firstOnly) break;
                        }
                        progress.Report(++completed, total);
                        if (firstOnly && matches.Count != 0) break;
                    }
                    if (firstOnly && matches.Count != 0) break;
                }
            }
            catch
            {
                NativeMethods.CudaCalcFinalize();
                throw;
            }
            CheckCuda(NativeMethods.CudaCalcFinalize());
        }

        private sealed class SearchProgress
        {
            private readonly IProgress<int> sink;
            private int last = -1;
            public SearchProgress(IProgress<int> sink) { this.sink = sink; }

            public void Report(long completed, long total)
            {
                if (sink == null || total == 0) return;
                int value = (int)(1000.0 * completed / total);
                if (value <= Volatile.Read(ref last)) return;
                lock (this)
                {
                    if (value <= last) return;
                    last = value;
                    sink.Report(value);
                }
            }
        }
    }
}
