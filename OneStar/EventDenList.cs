using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using PKHeX_Raid_Plugin;

namespace OneStar
{
	public class EventDenList
	{
		public class EventDen
		{
			[JsonObject(ItemRequired = Required.Always)]
			public class Data
			{
				[JsonProperty(Required = Required.Always)] public int Species;
				[JsonProperty(Required = Required.Always)] public int[] Probabilities;
				[JsonProperty(Required = Required.Always)] public int FlawlessIvs;
				public int MinRank;
				public int MaxRank;
				public int AltForm;
				[JsonProperty(Required = Required.Always)] public int Ability;
				public int Gender;
				public bool Gigantamax;
				public int ShinyType;

				internal Data Copy()
				{
					var copy = (Data)MemberwiseClone();
					copy.Probabilities = (int[])Probabilities.Clone();
					return copy;
				}

			}

			public List<Data> Entries;

			// RaidPlugin互換のデータを取得
			[JsonIgnore]
			public RaidTemplate[] RaidEntries {
				get {
					RaidTemplate[] list = new RaidTemplate[Entries.Count];
					for (int i = 0; i < list.Length; ++i)
					{
						list[i] = new RaidTemplate( Entries[i].Species,
													Entries[i].Probabilities,
													Entries[i].FlawlessIvs,
													Entries[i].MinRank,
													Entries[i].MaxRank,
													Entries[i].AltForm,
													Entries[i].Ability,
													Entries[i].Gender,
													Entries[i].Gigantamax,
													Entries[i].ShinyType == 1 ? 2 : 0 ); // JSONでは1が色違い固定
					}
					return list;
				}
			}
		}

		[JsonIgnore]
		public bool IsValid = false;
		public Dictionary<string, EventDen> EventList = new Dictionary<string, EventDen>();

		internal static EventDenList ReadValidated(string path, bool additionalDens = false)
		{
			EventDenList data;
			try { data = JsonConvert.DeserializeObject<EventDenList>(File.ReadAllText(path)); }
			catch (JsonException ex) { throw new InvalidDataException($"Invalid raid data in {path}: {ex.Message}", ex); }
			if (data?.EventList == null || data.EventList.Count == 0)
				throw new InvalidDataException($"Missing EventList in {path}");

			if (additionalDens)
			{
				// Older converters wrote CT014_r_Sw or 100_Sw_n. DLC table IDs are
				// looked up by den and rarity, while event IDs are user-visible names.
				var tables = new Dictionary<string, EventDen>(StringComparer.OrdinalIgnoreCase);
				foreach (var entry in data.EventList)
				{
					string key = entry.Key;
					if (key.Length > 5 && (key.EndsWith("_n", StringComparison.OrdinalIgnoreCase)
						|| key.EndsWith("_r", StringComparison.OrdinalIgnoreCase)))
					{
						int version = key.Length - 5;
						key = key.Substring(0, version) + key.Substring(key.Length - 2) + key.Substring(version, 3);
					}
					if (tables.ContainsKey(key)) throw new InvalidDataException($"Duplicate DLC raid table {key}");
					tables.Add(key, entry.Value);
				}
				data.EventList = tables;
			}

			foreach (var table in data.EventList)
			{
				string id = table.Key;
				if (id.Length <= 3 || (!id.EndsWith("_Sw", StringComparison.Ordinal) && !id.EndsWith("_Sh", StringComparison.Ordinal))
					|| table.Value?.Entries == null || table.Value.Entries.Count == 0)
					throw new InvalidDataException($"Invalid raid table {id}");

				foreach (var e in table.Value.Entries)
				{
					if (e == null || e.Species < 1 || e.Species > 898 || e.Probabilities == null || e.Probabilities.Length != 5
						|| e.Probabilities.Any(p => p < 0 || p > 100) || !e.Probabilities.Any(p => p > 0)
						|| e.MinRank < 0 || e.MinRank > e.MaxRank || e.MaxRank > 4
						|| e.Probabilities.Where((p, rank) => p > 0 && (rank < e.MinRank || rank > e.MaxRank)).Any()
						|| e.FlawlessIvs < 0 || e.FlawlessIvs > 6 || e.AltForm < 0 || e.AltForm > 255
						|| e.Ability < 0 || e.Ability > 4 || e.Gender < 0 || e.Gender > 3
						|| e.ShinyType < 0 || e.ShinyType > 1)
						throw new InvalidDataException($"Invalid encounter in raid table {id}");
				}

				// 旧配布データでは2020年7月のホエルオーの通常枠と色違い固定枠が合算されている。
				if (id == "20200717_Sw" || id == "20200717_Sh")
				{
					var old = table.Value.Entries.Find(e => e.Species == 321 && e.MinRank == 4 && e.ShinyType == 1 && e.Probabilities[4] == 22);
					if (old != null)
					{
						var normal = old.Copy();
						normal.ShinyType = 0;
						normal.Probabilities[4] = 20;
						old.Probabilities[4] = 2;
						table.Value.Entries.Insert(table.Value.Entries.IndexOf(old), normal);
					}
				}
			}
			data.IsValid = true;
			return data;
		}

		public void Load(string path)
		{
			var loaded = ReadValidated(path);
			EventList = loaded.EventList;
			IsValid = true;
		}
	}
}
