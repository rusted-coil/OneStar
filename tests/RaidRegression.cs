using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using IVCalcNetFramework;

namespace OneStar.Tests
{
    internal static class RaidRegression
    {
        // Characteristic and nature IDs use H/A/B/S/C/D, while the UI takes H/A/B/C/D/S.
        private static readonly int[] StatOrder = { 0, 1, 2, 5, 3, 4 };

        internal static void Run()
        {
            CheckIVs();
            CheckTargets();
            CheckShinyList();
        }

        private static void CheckTargets()
        {
            // Seeds with extra natural 31s. At 0x11F3 two possible guaranteed masks give the same target.
            CheckTarget(new[] { 31, 4, 15, 1, 31, 31 }, 2, new[] { 21, 31, 0, 21, 31, 31 }, 3,
                new[] { 31, 4, 15, 1, 21, 0 });
            CheckTarget(new[] { 31, 31, 7, 11, 31, 31 }, 3, new[] { 31, 31, 0, 31, 31, 31 }, 4,
                new[] { 31, 7, 11, 31, 0 });
            // Seed 0x11. One mask identifies six outputs but other compatible masks leave a gap.
            if (PokemonFormUtility.TryBuildTarget(new[] { 1, 31, 9, 2, 31, 31 }, 2, 4,
                new[] { 20, 31, 31, 18, 31, 31 }, out var ambiguous) || ambiguous != null)
                throw new InvalidOperationException("Ambiguous guaranteed positions produced a target.");

            for (ulong seed = 0; seed < 4096; seed++)
            {
                var spreads = new int[5][];
                var targets = new int[5][];
                var draws = new int[5];
                for (int count = 2; count <= 4; count++)
                {
                    var rng = new Xoroshiro(seed);
                    for (int i = 0; i < 3; i++) rng.NextUInt32();
                    var ivs = Enumerable.Repeat(-1, 6).ToArray();
                    for (int fixedCount = 0; fixedCount < count;)
                    {
                        int slot = (int)rng.Next(7);
                        draws[count]++;
                        if (slot >= 6 || ivs[slot] >= 0) continue;
                        ivs[slot] = 31;
                        fixedCount++;
                    }
                    var trace = Enumerable.Range(0, 8 - count).Select(i => (int)rng.Next(31)).ToArray();
                    int roll = 0;
                    for (int i = 0; i < 6; i++) if (ivs[i] < 0) ivs[i] = trace[roll++];
                    spreads[count] = ivs;
                    targets[count] = trace;
                }
                for (int first = 2; first <= 3; first++)
                for (int second = first + 1; second <= 4; second++)
                {
                    bool found = PokemonFormUtility.TryBuildTarget(spreads[first], first, second, spreads[second], out var target);
                    int used = draws[second] - draws[first];
                    bool uniqueMask = Enumerable.Range(0, 6).Count(i => spreads[first][i] == 31 && spreads[second][i] == 31) == first;
                    bool covered = used <= 6 - first && used + 6 - second >= 8 - first;
                    if (found ? !target.SequenceEqual(targets[first]) : uniqueMask && covered)
                        throw new InvalidOperationException($"Target disagrees with seed {seed:X}, {first}V to {second}V.");
                }
            }
        }

        private static void CheckTarget(int[] first, int firstFixed, int[] second, int secondFixed, int[] expected)
        {
            if (!PokemonFormUtility.TryBuildTarget(first, firstFixed, secondFixed, second, out var target) ||
                !target.SequenceEqual(expected))
                throw new InvalidOperationException("Lost target with a naturally perfect IV.");
        }

        private static void CheckIVs()
        {
            IVCalculator.loadData();
            var random = new Random(20261128);
            for (int sample = 0; sample < 2000; sample++)
            {
                int nature = sample % 25;
                int level = random.Next(1, 101);
                int guaranteed = random.Next(1, 7);
                var ivs = Enumerable.Range(0, 6).Select(i => random.Next(32)).ToArray();
                var bases = Enumerable.Range(0, 6).Select(i => random.Next(2, 170)).ToList();
                var evs = Enumerable.Range(0, 6).Select(i => random.Next(0, 80)).ToList();
                foreach (int slot in Enumerable.Range(0, 6).OrderBy(i => random.Next()).Take(guaranteed))
                    ivs[slot] = 31;
                int characteristic = Array.FindIndex(StatOrder, slot => ivs[slot] == 31);

                var stats = new List<int>();
                for (int stat = 0; stat < 6; stat++)
                {
                    int value = (2 * bases[stat] + ivs[stat] + evs[stat] / 4) * level / 100;
                    if (stat == 0)
                        stats.Add(value + level + 10);
                    else
                    {
                        int index = Array.IndexOf(StatOrder, stat) - 1;
                        int factor = 10 + (nature / 5 == index ? 1 : 0) - (nature % 5 == index ? 1 : 0);
                        stats.Add((value + 5) * factor / 10);
                    }
                }
                var candidates = IVCalculator.getIVs(level, nature, characteristic, stats, evs, bases, guaranteed);
                if (!Enumerable.Range(0, 6).All(i => candidates[i].Contains(ivs[i])) ||
                    !candidates[StatOrder[characteristic]].SequenceEqual(new[] { 31 }))
                    throw new InvalidOperationException($"IV round trip failed at sample {sample}.");
            }
        }

        private static void CheckShinyList()
        {
            if (!Messages.Initialize(Language.English)) throw new InvalidOperationException(Messages.ErrorText);
            var events = EventDenList.ReadValidated(AppFiles.Bundled("EventDen.json"));
            var wailord = events.EventList["20200717_Sw"].RaidEntries.Where(row => row.Species == 321 && row.MinRank == 4);
            var forced = new RaidData.Pokemon(wailord.Single(row => row.ShinyType == 2), 4);
            var normal = new RaidData.Pokemon(wailord.Single(row => row.ShinyType == 0), 4);
            if (normal.Key == forced.Key) throw new InvalidOperationException("Shiny event slot is missing its label.");

            const ulong seed = 0xDD6295A4;
            using (var writer = new StringWriter())
            {
                new ListGenerator(seed, 2, forced, true, true, true, true).WriteList(writer, CancellationToken.None);
                var lines = writer.ToString().Split(new[] { Environment.NewLine }, StringSplitOptions.RemoveEmptyEntries);
                if (lines.Length != 4 || lines[1].Split(',')[2] != "F8572EBE" ||
                    !lines.Skip(1).All(line => line.Split(',').Last() == Messages.Instance.ListLabel["SquareShiny"]))
                    throw new InvalidOperationException("Incorrect event shiny prediction or EC rejection.");
                writer.GetStringBuilder().Clear();
                new ListGenerator(seed, 2, normal, true, true, true, true).WriteList(writer, CancellationToken.None);
                if (writer.ToString().Split(new[] { Environment.NewLine }, StringSplitOptions.RemoveEmptyEntries).Length != 1)
                    throw new InvalidOperationException("Normal event slot incorrectly predicted a shiny.");
            }
        }
    }
}
