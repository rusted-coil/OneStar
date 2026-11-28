using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Microsoft.VisualBasic.FileIO;
using Newtonsoft.Json;
using PKHeX.Core;

namespace DenListConverter
{
	class Program
	{
		sealed class Table
		{
			public List<Encounter> Entries { get; } = new List<Encounter>();
		}

		sealed class Encounter
		{
			public int Species, FlawlessIvs, MinRank, MaxRank, AltForm, Ability, Gender, ShinyType;
			public bool Gigantamax;
			public int[] Probabilities;
		}

		static int Main(string[] args)
		{
			if (args.Length > 2)
			{
				Console.Error.WriteLine("DenListConverter [input.csv] [output.json]");
				return 1;
			}
			try
			{
				string input = Path.GetFullPath(args.Length > 0 ? args[0] : "input.csv");
				string output = Path.GetFullPath(args.Length > 1 ? args[1] : "output.json");
				if (string.Equals(input, output, StringComparison.OrdinalIgnoreCase))
					throw new InvalidDataException("入力と出力には別のファイルを指定してください。");
				var tables = ReadTables(input);
				string temp = output + "." + Guid.NewGuid().ToString("N") + ".tmp";
				try
				{
					using (var writer = new StreamWriter(temp))
						new JsonSerializer { Formatting = Formatting.Indented }.Serialize(writer, new { EventList = tables });
					if (File.Exists(output)) File.Replace(temp, output, null);
					else File.Move(temp, output);
				}
				finally { File.Delete(temp); }
				return 0;
			}
			catch (Exception ex)
			{
				Console.Error.WriteLine(ex.Message);
				return 1;
			}
		}

		static Dictionary<string, Table> ReadTables(string input)
		{
			var tables = new Dictionary<string, Table>();
			var species = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
			foreach (var language in new[] { "ja", "en" })
			{
				var names = Util.GetSpeciesList(language);
				for (int i = 1; i < names.Length && i <= 898; i++)
					if (!string.IsNullOrEmpty(names[i])) species[names[i]] = i;
			}

			using (var reader = new StreamReader(input, Encoding.GetEncoding(932), true))
			{
				Table table = null;
				bool header = true;
				int number = 0;
				while (reader.Peek() >= 0)
				{
					int line = ++number;
					string record = reader.ReadLine();
					if (string.IsNullOrWhiteSpace(record)) continue;
					// Escaped quotes occur in pairs. A record with an open quote spans physical lines.
					int quotes = CountQuotes(record);
					if ((quotes & 1) != 0)
					{
						var continued = new StringBuilder(record);
						while ((quotes & 1) != 0)
						{
							string next = reader.ReadLine();
							if (next == null) throw new InvalidDataException($"{line}行目の引用符が閉じていません。");
							++number;
							continued.AppendLine().Append(next);
							quotes += CountQuotes(next);
						}
						record = continued.ToString();
					}
					string[] row;
					using (var csv = new TextFieldParser(new StringReader(record)))
					{
						csv.SetDelimiters(",");
						try { row = csv.ReadFields(); }
						catch (MalformedLineException ex) { throw new InvalidDataException($"{line}行目のCSVが不正です。", ex); }
					}
					if (header) { header = false; continue; }
					if (Array.TrueForAll(row, string.IsNullOrWhiteSpace)) continue;
					if (row.Length != 12)
						throw new InvalidDataException($"{line}行目は12列必要です。");
					if (row[3].Length == 0)
					{
						string id = row[0];
						if (id.Length == 0 || (row[1] != "ソード" && row[1] != "シールド"))
							throw new InvalidDataException($"{line}行目のIDまたはバージョンが不正です。");
						if (row[2] == "通常") id += "_N";
						else if (row[2] == "レア") id += "_R";
						id += row[1] == "ソード" ? "_Sw" : "_Sh";
						if (tables.ContainsKey(id)) throw new InvalidDataException($"{line}行目のIDが重複しています ({id})。");
						table = new Table();
						tables.Add(id, table);
						continue;
					}
					if (table == null) throw new InvalidDataException($"{line}行目の前にID行が必要です。");
					if (!species.TryGetValue(row[0], out int index))
						throw new InvalidDataException($"{line}行目のポケモン名が不明です ({row[0]})。");
					var probability = new int[5];
					for (var i = 0; i < probability.Length; ++i)
						probability[i] = ReadInt(row[i + 1], 100, line, "出現率");
					int minRank = Array.FindIndex(probability, p => p > 0);
					if (minRank < 0) throw new InvalidDataException($"{line}行目の出現率がすべて0です。");
					table.Entries.Add(new Encounter {
						Species = index, Probabilities = probability, MinRank = minRank,
						MaxRank = Array.FindLastIndex(probability, p => p > 0),
						FlawlessIvs = ReadInt(row[6], 6, line, "V固定数"),
						AltForm = ReadInt(row[7], 255, line, "フォルム"),
						Ability = ReadInt(row[8], 4, line, "特性"), Gender = ReadInt(row[9], 3, line, "性別"),
						Gigantamax = IsMarked(row[10]), ShinyType = IsMarked(row[11]) ? 1 : 0
					});
				}
			}
			if (tables.Count == 0) throw new InvalidDataException("ID行がありません。");
			foreach (var pair in tables)
				if (pair.Value.Entries.Count == 0) throw new InvalidDataException($"{pair.Key} にポケモンがありません。");
			return tables;
		}

		static int CountQuotes(string line)
		{
			int count = 0;
			foreach (char c in line) if (c == '"') ++count;
			return count;
		}

		static int ReadInt(string text, int max, long line, string label)
		{
			if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value < 0 || value > max)
				throw new InvalidDataException($"{line}行目の{label}が不正です ({text})。");
			return value;
		}

		static bool IsMarked(string value) =>
			value.Length != 0 && value != "0" && !value.Equals("false", StringComparison.OrdinalIgnoreCase);
	}
}
