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
            CheckShinyList();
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
