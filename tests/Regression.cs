using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using IVCalcNetFramework;
using OneStarCalculator;

namespace OneStar.Tests
{
    internal static class Regression
    {
        private const int KnownArgument = 0x3EC9505F;
        private const ulong ExpectedSeed = unchecked(2UL - 3 * 0x82A2B175229D6A5BUL);

        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                if (args.Contains("--package")) Program.RegisterAssemblyResolver();
                RunTests(args);
                if (args.Contains("--package"))
                {
                    string runtime = Directory.GetFiles(AppDomain.CurrentDomain.BaseDirectory, "cudart64_*.dll").Single();
                    using (var process = Process.GetCurrentProcess())
                        Require(process.Modules.Cast<ProcessModule>().Any(module =>
                            string.Equals(module.FileName, runtime, StringComparison.OrdinalIgnoreCase)),
                            "The search did not load the CUDA runtime DLL from the package.");
                }
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine(ex);
                return 1;
            }
        }

        // Resolve embedded assemblies before the JIT loads any of the types used below.
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        private static void RunTests(string[] args)
        {
            // Exercise the first GPU search before any CPU search initializes native state.
            if (args.Contains("--gpu"))
            {
                CudaRegression.Run();
                CheckGpuCancellation();
                Console.WriteLine("CUDA search, partition and cancellation regression tests passed.");
            }
            CheckSearch();
            CheckObservations();
            CheckData();
            RaidRegression.Run();
            FormRegression.Run();
            var converter = args.FirstOrDefault(arg => !arg.StartsWith("--", StringComparison.Ordinal));
            if (converter != null) CheckConverter(converter);
            Console.WriteLine("Managed search, IV, WinForms and data regression tests passed.");
            if (args.Contains("--full-cpu")) CudaRegression.CheckFullSearches(false);
        }

        private static void Require(bool condition, string failure)
        {
            if (!condition) throw new InvalidOperationException(failure);
        }

        private static SeedSearcher Configure(int last)
        {
            var search = new SeedSearcher(SeedSearcher.Mode.Star35_6);
            search.SetCondition(0, 31,15,31,1,3,20, 0,19,0,0,true,3,2);
            search.SetCondition(1, 31,31,31,3,20,2, 1,19,0,0,true,3,3);
            search.SetCondition(2, 7,31,31,31,9,11, 0,16,0,4,true,3,3);
            search.SetTargetCondition(15,1,3,20,2,last);
            return search;
        }

        private sealed class ProgressLog : IProgress<int>
        {
            public readonly List<int> Values = new List<int>();
            public Action<int> OnReport;
            public void Report(int value)
            {
                Values.Add(value);
                OnReport?.Invoke(value);
            }
        }

        private static void CheckSearch()
        {
            CheckLegacyLowStarUpdates();
            CheckConcurrentConfiguration();
            var positive = Configure(19);
            var negative = Configure(0);
            var log = new ProgressLog();
            // Use multiple native batches. The two searches each require different native state.
            Task.WaitAll(
                Task.Run(() => positive.CalculateWindow(false, 0, 0, log, CancellationToken.None, KnownArgument - 10000, KnownArgument + 1)),
                Task.Run(() => negative.CalculateWindow(true, 0, 0, null, CancellationToken.None, KnownArgument, KnownArgument + 1)));
            Require(positive.Result.SequenceEqual(new[] { ExpectedSeed }), "Wrong CPU search result.");
            Require(negative.Result.Count == 0, "Wrong target accepted.");
            Require(log.Values.First() == 0 && log.Values.Last() == 1000 &&
                log.Values.SequenceEqual(log.Values.Distinct().OrderBy(v => v)), "Progress went backwards or missed completion.");

            using (var cancelled = new CancellationTokenSource())
            {
                cancelled.Cancel();
                try
                {
                    positive.Calculate(true, 0, 0, null, cancelled.Token);
                    throw new InvalidOperationException("Cancelled search ran.");
                }
                catch (OperationCanceledException) { }
                Require(positive.Result.Count == 0, "A pre-cancelled search exposed the previous search's seed.");
            }
            try
            {
                positive.Calculate(true, 1, 0, null);
                throw new InvalidOperationException("Inverted reroll range accepted.");
            }
            catch (ArgumentOutOfRangeException) { }
            using (var cancel = new CancellationTokenSource())
            {
                var midSearch = new ProgressLog { OnReport = v => { if (v > 0 && v < 1000) cancel.Cancel(); } };
                try
                {
                    positive.CalculateWindow(false, 0, 0, midSearch, cancel.Token, KnownArgument, KnownArgument + 100000);
                    throw new InvalidOperationException("CPU search ignored cancellation during processing.");
                }
                catch (OperationCanceledException) { }
                Require(positive.Result.Count == 0, "Cancelled search published partial matches.");
            }
            positive.CalculateWindow(true, 0, 1, null, CancellationToken.None, KnownArgument, KnownArgument + 1);
            Require(positive.Result.SequenceEqual(new[] { ExpectedSeed }), "First-match search failed after cancellation.");
        }

        private static void CheckLegacyLowStarUpdates()
        {
            const int argument = 0x27CA312;
            var search = new SeedSearcher(SeedSearcher.Mode.Star12);
            // The original API retained the other required observation when either was updated.
            // Setting the optional third observation last enabled three-day checking.
            Action first = () => SeedSearcher.Set12Condition(0, 31,9,29,29,30,16, 1,22,0,0,true,3,1);
            Action second = () => SeedSearcher.Set12Condition(1, 26,31,15,31,31,5, 1,13,1,5,true,3,3);
            Action wrongThird = () => SeedSearcher.Set12Condition(2, 31,31,4,16,31,31, 1,10,2,0,true,3,3);
            Action searchWindow = () => search.CalculateWindow(false, 0, 0, null, CancellationToken.None, argument, argument + 1);
            first();
            second();
            wrongThird();
            searchWindow();
            Require(search.Result.Count == 0, "Legacy low-star search ignored the optional third day.");
            Task.Run(second).GetAwaiter().GetResult();
            searchWindow();
            Require(search.Result.SequenceEqual(new[] { 0x123UL }), "A completed worker's update did not disable the third day.");
            wrongThird();
            first();
            searchWindow();
            Require(search.Result.SequenceEqual(new[] { 0x123UL }), "Updating the first day lost the second day.");

            // A worker can also read the parent's three observations and publish a corrected target.
            var six = new SeedSearcher(SeedSearcher.Mode.Star35_6);
            SeedSearcher.Set35Condition(0, 31,15,31,1,3,20, 0,19,0,0,true,3,2);
            SeedSearcher.Set35Condition(1, 31,31,31,3,20,2, 1,19,0,0,true,3,3);
            SeedSearcher.Set35Condition(2, 7,31,31,31,9,11, 0,16,0,4,true,3,3);
            SeedSearcher.SetTargetCondition6(15,1,3,20,2,0);
            Action searchSix = () => six.CalculateWindow(false, 0, 0, null, CancellationToken.None, KnownArgument, KnownArgument + 1);
            Task.Run(() =>
            {
                searchSix();
                Require(six.Result.Count == 0, "Worker ignored the parent's negative target.");
                SeedSearcher.SetTargetCondition6(15,1,3,20,2,19);
            }).GetAwaiter().GetResult();
            searchSix();
            Require(six.Result.SequenceEqual(new[] { ExpectedSeed }), "Parent ignored the worker's corrected six-IV target.");
        }

        private static void CheckConcurrentConfiguration()
        {
            var searches = Enumerable.Range(0, 24).Select(_ => new SeedSearcher(SeedSearcher.Mode.Star35_6)).ToArray();
            Action<SeedSearcher>[] setters = {
                s => s.SetCondition(0, 31,15,31,1,3,20, 0,19,0,0,true,3,2),
                s => s.SetCondition(1, 31,31,31,3,20,2, 1,19,0,0,true,3,3),
                s => s.SetCondition(2, 7,31,31,31,9,11, 0,16,0,4,true,3,3),
                s => s.SetTargetCondition(15,1,3,20,2,19)
            };
            using (var ready = new Barrier(setters.Length))
            {
                var workers = setters.Select(set => Task.Factory.StartNew(() =>
                {
                    foreach (var search in searches)
                    {
                        ready.SignalAndWait();
                        set(search);
                    }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
                Task.WaitAll(workers);
            }
            foreach (var search in searches)
            {
                search.CalculateWindow(true, 0, 0, null, CancellationToken.None, KnownArgument, KnownArgument + 1);
                Require(search.Result.SequenceEqual(new[] { ExpectedSeed }), "Lost an observation configured by another task.");
            }
        }

        private static void CheckGpuCancellation()
        {
            var searcher = new SeedSearcher(SeedSearcher.Mode.Cuda35) { CudaLoopPartition = 0 };
            searcher.SetCondition(0, 31,28,31,4,31,11, 2,10,2,2,false,4,3);
            searcher.SetCondition(1, 31,10,31,31,31,27, 0,16,2,2,false,4,4);
            searcher.SetCondition(2, 27,21,31,31,18,31, 0,7,2,2,false,4,3);
            searcher.SetTargetCondition(28,4,11,10,27);
            using (var cancel = new CancellationTokenSource())
            {
                var start = new ProgressLog { OnReport = v => { if (v == 0) cancel.CancelAfter(100); } };
                try
                {
                    searcher.Calculate(false, 0, 1, start, cancel.Token);
                    throw new InvalidOperationException("CUDA search ignored cancellation.");
                }
                catch (OperationCanceledException) { }
                Require(searcher.Result.Count == 0 && !start.Values.Contains(1000), "Cancelled GPU search published results.");
            }
            searcher.CudaLoopPartition = 8;
            searcher.Calculate(true, 0, 0, null);
            Require(searcher.Result.SequenceEqual(new[] { 0x123UL }), "GPU search failed after cancellation.");
        }

        private static void CheckObservations()
        {
            int[] target;
            Require(PokemonFormUtility.TryBuildTarget(new[] {31,27,3,19,18,31}, 2, 4,
                new[] {31,9,31,31,15,31}, out target) && target.SequenceEqual(new[] {27,3,19,18,9,15}),
                "Failed to reconstruct six observed IVs.");
            Require(!PokemonFormUtility.TryBuildTarget(new[] {31,15,31,1,3,20}, 2, 3,
                new[] {31,31,31,3,20,2}, out target), "Accepted an unobserved sixth IV.");
            IVCalculator.loadData();
            var ivs = IVCalculator.getIVs(15, 3, 4, new List<int> {37,18,29,18,17,11}, null,
                new List<int> {40,40,80,40,40,20}, 1);
            int[] known = {0,0,0,31,0,0};
            Require(Enumerable.Range(0, 6).All(i => ivs[i].Contains(known[i])), "Valid Applin IVs were eliminated.");
        }

        private static void CheckData()
        {
            HashSet<int> expected = null;
            foreach (Language language in Enum.GetValues(typeof(Language)))
            {
                Require(Messages.Initialize(language), Messages.ErrorText);
                var ids = new HashSet<int>(Messages.Instance.Den.Values);
                Require(ids.Contains(189) && (expected == null || expected.SetEquals(ids)), "Localized den IDs differ.");
                expected = ids;
            }
            var data = EventDenList.ReadValidated(AppFiles.Bundled("EventDen.json"));
            foreach (string version in new[] {"Sw", "Sh"})
            {
                var rows = data.EventList["20200717_" + version].Entries.Where(e => e.Species == 321 && e.MinRank == 4);
                Require(rows.Any(e => e.ShinyType == 1 && e.Probabilities[4] == 2) &&
                    rows.Any(e => e.ShinyType == 0 && e.Probabilities[4] == 20), "Wailord encounter rates differ.");
            }
            EventDenList.ReadValidated(AppFiles.Bundled("AdditionalDen.json"));
            string invalid = Path.GetTempFileName();
            try
            {
                File.WriteAllText(invalid, "{}");
                try
                {
                    data.Load(invalid);
                    throw new InvalidOperationException("Missing event table accepted.");
                }
                catch (InvalidDataException) { }
                Require(data.EventList.ContainsKey("20200717_Sw"), "Failed update erased loaded data.");
            }
            finally { File.Delete(invalid); }
        }

        private static void CheckConverter(string executable)
        {
            string folder = Path.Combine(Path.GetTempPath(), "OneStar-converter-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            string input = Path.Combine(folder, "input.csv");
            string output = Path.Combine(folder, "output.json");
            try
            {
                var start = new ProcessStartInfo(executable)
                {
                    WorkingDirectory = folder, UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true
                };
                string csv = "id,game,rarity,p3,p4,p5,ivs,form,ability,gender,gmax,shiny\n" +
                    "test,ソード,,,,,,,,,,\n\nGastly,100,0,0,0,0,1,0,4,0,0,0\n" +
                    "CT014,ソード,レア,,,,,,,,,\nGastly,0,0,100,0,0,2,0,4,0,0,0\n" +
                    "CT014,シールド,通常,,,,,,,,,\nEevee,0,0,100,0,0,2,0,4,0,0,0\n";
                File.WriteAllText(input, csv, new UTF8Encoding(true));
                using (var good = Process.Start(start))
                {
                    string error = good.StandardError.ReadToEnd();
                    good.WaitForExit();
                    Require(good.ExitCode == 0, error);
                }
                var bytes = File.ReadAllBytes(output);
                var row = EventDenList.ReadValidated(output).EventList["test_Sw"].Entries.Single();
                Require(row.Species == 92 && row.ShinyType == 0, "Wrong CSV conversion.");
                string converted = File.ReadAllText(output);
                Require(converted.Contains("\"CT014_R_Sw\"") && converted.Contains("\"CT014_N_Sh\""),
                    "Converter generated DLC keys missing from the map.");
                CheckDlcTables(folder, output, 204);
                File.WriteAllText(output, converted.Replace("CT014_R_Sw", "CT014_r_Sw").Replace("CT014_N_Sh", "CT014_n_Sh"));
                CheckDlcTables(folder, output, 204);
                File.WriteAllText(output, converted.Replace("CT014_R_Sw", "100_Sw_r").Replace("CT014_N_Sh", "100_Sh_n"));
                CheckDlcTables(folder, output, 100);
                File.WriteAllText(output, converted.Replace("CT014_R_Sw", "3561902408726248099_R_Sw")
                    .Replace("CT014_N_Sh", "6589539950519384197_N_Sh"));
                CheckDlcTables(folder, output, 100);
                File.WriteAllText(output, converted.Replace("CT014_N_Sh", "CT014_Sw_r"));
                try
                {
                    EventDenList.ReadValidated(output, additionalDens: true);
                    throw new InvalidOperationException("Conflicting aliases for a DLC table were accepted.");
                }
                catch (InvalidDataException) { }
                File.WriteAllBytes(output, bytes);
                File.WriteAllText(input, csv.Replace("Gastly", "invalid species"), new UTF8Encoding(true));
                using (var bad = Process.Start(start))
                {
                    string error = bad.StandardError.ReadToEnd();
                    bad.WaitForExit();
                    Require(bad.ExitCode != 0 && error.Contains("4") && bytes.SequenceEqual(File.ReadAllBytes(output)),
                        "Invalid CSV replaced the original output or omitted the row number.");
                }
            }
            finally
            {
                File.Delete(input);
                File.Delete(output);
                Directory.Delete(folder);
            }
        }

        private static void CheckDlcTables(string folder, string path, int den)
        {
            var data = new RaidData(folder, path);
            Require(data.GetRaidEntries(den, 0, 1).Single().Species == 92 &&
                data.GetRaidEntries(den, 1, 0).Single().Species == 133, "DLC encounters were lost.");
            Require(data.GetRaidEntries(den, 0, 0).Length == 0 && data.GetRaidEntries(den, 1, 1).Length == 0,
                "DLC encounter leaked across game version or rarity.");
        }
    }
}
