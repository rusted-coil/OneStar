using System;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json;

namespace IVCalcNetFramework
{
    public class IVCalculator
    {
        
        public static void loadData()
        {
            var formList = "25.1:893,25.2:894,25.3:895,25.4:896,25.5:897,25.6:898,25.7:899,26.1:900,37.1:903,38.1:904,50.1:905,51.1:906,52.1:907,52.2:908,53.1:909,77.1:913,78.1:914,83.1:915,110.1:920,122.1:921,222.1:949,263.1:950,264.1:951,421.1:965,422.1:966,423.2:967,479.1:968,479.2:969,479.3:970,479.4:971,479.5:972,550.1:992,555.1:994,555.2:995,555.3:996,562.1:997,618.1:1004,646.1:1008,646.2:1009,647.1:1010,678.1:1097,681.1:1098,710.1:1099,710.2:1100,710.3:1101,711.1:1102,711.2:1103,711.3:1104,746.1:1117,773.1:1118,773.2:1119,773.3:1120,773.4:1121,773.5:1122,773.6:1123,773.7:1124,773.8:1125,773.9:1126,773.10:1127,773.11:1128,773.12:1129,773.13:1130,773.14:1131,773.15:1132,773.16:1133,773.17:1134,778.1:1148,800.1:1149,800.2:1150,845.1:1152,845.2:1153,854.1:1155,855.1:1156,869.1:1157,869.2:1158,869.3:1159,869.4:1160,869.5:1161,869.6:1162,869.7:1163,869.8:1164,875.1:1165,876.1:1166,877.1:1167,888.1:1168,889.1:1169,890.1:1170";
            var fs = formList.Split(',');
            foreach (var f in fs)
            {
                var fsplit = f.Split(':');
                decimal form = fsplit[0].ToDecimal();
                int id = int.Parse(fsplit[1]);
                forms[form] = id;
            }

            var naturesJson = "[[],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[1,1,1,1,1],[0.9,1.1,1,1,1],[0.9,1,1.1,1,1],[0.9,1,1,1.1,1],[0.9,1,1,1,1.1],[1.1,0.9,1,1,1],[1,0.9,1.1,1,1],[1,0.9,1,1.1,1],[1,0.9,1,1,1.1],[1.1,1,0.9,1,1],[1,1.1,0.9,1,1],[1,1,0.9,1.1,1],[1,1,0.9,1,1.1],[1.1,1,1,0.9,1],[1,1.1,1,0.9,1],[1,1,1.1,0.9,1],[1,1,1,0.9,1.1],[1.1,1,1,1,0.9],[1,1.1,1,1,0.9],[1,1,1.1,1,0.9],[1,1,1,1.1,0.9]]";
            natures = JsonConvert.DeserializeObject<List<List<decimal>>>(naturesJson);

        }

        public static void reset()
        {
            // Retained for callers. Each calculation now owns its candidates.
        }

        public class SearchResult
        {
            public searchResult foundSomething;
            public List<Tuple<decimal,string,dynamic>> matching;
        }

        public enum searchResult
        {
            one,
            zero,
            multiple
        }

        static List<List<decimal>> natures;
        public static Dictionary<int, int> NatureIDs { get; private set; } = new Dictionary<int, int>();
        static Dictionary<decimal, int> forms = new Dictionary<decimal, int>();
        static int calculateStat(int level, int nature, int stat, int iv, int ev, int baseValue)
        {
            int scaled = (2 * baseValue + iv + ev / 4) * level / 100;
            if (stat == 0)
                return baseValue == 1 ? 1 : scaled + level + 10;
            return (int)((scaled + 5) * natures[nature][stat - 1]);
        }

        static Dictionary<int, int> OneStarNatures = new Dictionary<int, int>()
        {
            { 0, 3 },
            { 1, 10 },
            { 2, 22 },
            { 3, 14 },
            { 4, 18 },
            { 5, 6 },
            { 6, 2 },
            { 7, 23 },
            { 8, 15 },
            { 9, 19 },
            { 10, 9 },
            { 11, 13 },
            { 12, 4 },
            { 13, 17 },
            { 14, 21 },
            { 15, 7 },
            { 16, 11 },
            { 17, 24 },
            { 18, 1 },
            { 19, 20 },
            { 20, 8 },
            { 21, 12 },
            { 22, 25 },
            { 23, 16 },
            { 24, 5 }
        };

        public static string characteristicIDs(int i)
        {
            switch (i)
            {
                case 3:
                    return "Alert to sounds";
                case 2:
                    return "Capable of taking hits";
                case 1:
                    return "Likes to thrash about";
                case 4:
                    return "Mischievous";
                case 5:
                    return "Somewhat vain";
                case 0:
                    return "Takes plenty of siestas";
                default:
                    return null;
            }
        }

        public static Tuple<int,int> characteristic(int c)
        {
            switch (c)
            {
                case 3:
                    return new Tuple<int, int>(5, 1);//"5.1";
                case 2:
                    return new Tuple<int, int>(2, 1);//"2.1";
                case 1:
                    return new Tuple<int, int>(1, 1);//"1.1";
                case 4:
                    return new Tuple<int, int>(3, 1);//"3.1";
                case 5:
                    return new Tuple<int, int>(4, 1);//"4.1";
                case 0:
                    return new Tuple<int, int>(0, 1);//"0.1";
                default:
                    return new Tuple<int, int>(1, 1);
            }
        }

        static string[] statNames = new string[] { "HP", "ATK", "DEF", "SP.ATK.", "SP.DEF.", "SPD." };

        public class StatException : Exception
        {
            public int Stat;
            public int min;
            public int max;
            public StatException(string msg, int IV, int min, int max) : base(msg)
            {
                this.Stat = IV;
                this.min = min;
                this.max = max;
            }
        }

        public static List<List<int>> getIVs(int level, int oneStarNature, int character, List<int> stats, List<int> statEVs, List<int> baseValues)
        {
            return getIVs(level, oneStarNature, character, stats, statEVs, baseValues, 0);
        }

        public static List<List<int>> getIVs(int level, int oneStarNature, int character, List<int> stats, List<int> statEVs, List<int> baseValues, int guaranteedIvs)
        {
            if (guaranteedIvs < 0 || guaranteedIvs > 6) throw new ArgumentOutOfRangeException(nameof(guaranteedIvs));
            int nature = OneStarNatures[oneStarNature];
            var best = characteristic(character);
            var candidates = new List<List<int>>(6);
            for (int stat = 0; stat < 6; ++stat)
            {
                int ev = statEVs == null || statEVs.Count == 0 ? 0 : statEVs[stat];
                var matches = new List<int>();
                for (int iv = 0; iv <= 31; ++iv)
                {
                    if (calculateStat(level, nature, stat, iv, ev, baseValues[stat]) == stats[stat]
                        && (stat != best.Item1 || (guaranteedIvs == 0 ? iv % 5 == best.Item2 : iv == 31)))
                        matches.Add(iv);
                }
                if (matches.Count == 0)
                    throw new StatException("No matching IV for " + statNames[stat], stat,
                        calculateStat(level, nature, stat, 0, ev, baseValues[stat]),
                        calculateStat(level, nature, stat, 31, ev, baseValues[stat]));
                candidates.Add(matches);
            }

            if (guaranteedIvs > 0)
            {
                var possible = candidates.Where(values => values.Contains(31)).ToList();
                if (possible.Count < guaranteedIvs)
                    throw new StatException("Too few perfect IVs", best.Item1, guaranteedIvs, possible.Count);
                if (possible.Count == guaranteedIvs)
                    foreach (var values in possible) values.RemoveAll(iv => iv != 31);
            }

            int minBest = candidates.Max(values => values[0]);
            int maxBest = candidates[best.Item1].Last();
            if (minBest > maxBest)
                throw new StatException("Characteristic conflicts with the observed stats", best.Item1, minBest, maxBest);
            for (int stat = 0; stat < 6; ++stat)
                candidates[stat].RemoveAll(iv => iv > maxBest || (stat == best.Item1 && iv < minBest));
            return candidates;
        }

        public static int getPokemonIndex(decimal pokemonID)
        {
            decimal ID = pokemonID;
            int idx = 0;
            if (ID != decimal.Floor(ID))
                idx = forms[ID];
            else
                idx = (int)ID;
            return idx - 1;
        }


    }
}
