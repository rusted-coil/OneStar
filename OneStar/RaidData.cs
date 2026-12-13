using System;
using System.Collections.Generic;
using PKHeX_Raid_Plugin;
using PKHeX.Core;
using System.IO;

namespace OneStar
{
	public class RaidData
	{
		// 巣穴データ（Raid_Pluginより）
		readonly RaidTables c_RaidTables = new RaidTables();

		// イベントレイドデータ
		EventDenList m_EventDenList;

		// DLCレイドデータ
		EventDenList m_AdditionalDenList;

		// マップスケール
		readonly float c_MapScale = 250.0f / 458.0f; // ビュー上の幅/画像の幅

		public string EventLoadWarning { get; private set; }

		internal string EventPath { get; }

		public RaidData() : this(AppFiles.UserDirectory) { }
		internal RaidData(string userDirectory, string additionalDenPath = null)
		{
			EventPath = Path.Combine(userDirectory, "EventDen.json");
			m_AdditionalDenList = EventDenList.ReadValidated(additionalDenPath ?? AppFiles.Bundled("AdditionalDen.json"), additionalDens: true);
			LoadEventRaidData();
		}

		// 恒常レイド
		public RaidTemplate[] GetRaidEntries(int raidIndex, int version, int rarity)
		{
			// イベントレイド
			if (raidIndex == -1)
			{
				RaidTemplateTable[] raidTables = (version == 0 ? c_RaidTables.SwordNestsEvent : c_RaidTables.ShieldNestsEvent);
				return Array.Find(raidTables, table => table.TableID == NestLocations.EventHash).Entries;
			}
			// 本編レイド
			else if(raidIndex < NestLocations.Nests.Length)
			{
				var detail = NestLocations.Nests[raidIndex];
				RaidTemplateTable[] raidTables = (version == 0 ? c_RaidTables.SwordNests : c_RaidTables.ShieldNests);
				if (rarity == 0)
				{
					return Array.Find(raidTables, table => table.TableID == detail.CommonHash).Entries;
				}
				else
				{
					return Array.Find(raidTables, table => table.TableID == detail.RareHash).Entries;
				}
			}
			// DLCレイド
			else
			{
				return GetAdditionalRaidEntries(raidIndex, version, rarity);
			}
		}
		public int GetRaidMap(int raidIndex)
		{
			if (raidIndex >= NestLocations.Nests.Length)
			{
				return AdditionalNestIdTable.c_DLC1Table[raidIndex].MapIndex;
			}
			return 0;
		}
		public System.Drawing.Point GetRaidLocation(int raidIndex)
		{
			if (raidIndex >= 0 && raidIndex < NestLocations.Nests.Length)
			{
				var detail = NestLocations.Nests[raidIndex];
				return new System.Drawing.Point((int)(detail.MapX * c_MapScale), (int)(detail.MapY * c_MapScale));
			}
			else if (raidIndex >= NestLocations.Nests.Length)
			{
				return new System.Drawing.Point(AdditionalNestIdTable.c_DLC1Table[raidIndex].PosX, AdditionalNestIdTable.c_DLC1Table[raidIndex].PosY);
			}
			else
			{
				return System.Drawing.Point.Empty;
			}
		}
		RaidTemplate[] GetAdditionalRaidEntries(int raidIndex, int version, int rarity)
		{
			var den = AdditionalNestIdTable.c_DLC1Table[raidIndex];
			string game = version == 0 ? "_Sw" : "_Sh";
			string id = rarity == 0 ? den.IdNormal : den.IdRare;
			string rarityAndGame = (rarity == 0 ? "_N" : "_R") + game;
			var tables = m_AdditionalDenList.EventList;
			if (tables.TryGetValue(id + game, out var table)) return table.RaidEntries;
			// Numeric table hashes in a CSV can have an explicit rarity column.
			if (ulong.TryParse(id, out _) && tables.TryGetValue(id + rarityAndGame, out table))
				return table.RaidEntries;
			// Early Isle of Armor data used the map's den number in place of a table hash.
			string numberedId = raidIndex.ToString() + rarityAndGame;
			return tables.TryGetValue(numberedId, out table) ? table.RaidEntries : Array.Empty<RaidTemplate>();
		}

		// イベントレイド
		public RaidTemplate[] GetEventRaidEntries(string id, int version)
		{
			if (version == 0)
			{
				id += "_Sw";
			}
			else
			{
				id += "_Sh";
			}

			if (m_EventDenList.EventList.ContainsKey(id))
			{
				return m_EventDenList.EventList[id].RaidEntries;
			}
			else
			{
				return Array.Empty<RaidTemplate>();
			}
		}

        public List<string> GetEventRaidIdList()
        {
            List<string> list = new List<string>();
			HashSet<string> existId = new HashSet<string>();
            foreach (string key in m_EventDenList.EventList.Keys)
            {
				// 末尾のバージョンを削除
				string id = key.Substring(0, key.Length - 3);
				if (!existId.Contains(id))
				{
					list.Add(id);
					existId.Add(id);
				}
			}
			list.Sort();
			list.Reverse();
            return list;
        }
		public void LoadEventRaidData()
		{
			string cached = EventPath;
			if (File.Exists(cached))
			{
				try
				{
					m_EventDenList = EventDenList.ReadValidated(cached);
					return;
				}
				catch (Exception ex) { EventLoadWarning = ex.Message; }
			}
			m_EventDenList = EventDenList.ReadValidated(AppFiles.Bundled("EventDen.json"));
		}

		internal void InstallEventRaidData(string stagedPath)
		{
			var loaded = EventDenList.ReadValidated(stagedPath);
			AppFiles.Install(stagedPath, EventPath);
			m_EventDenList = loaded;
		}

        // 1ランク1ポケモンごとに対応するデータ
        public class Pokemon
		{
			public string Key { get; private set; }
			public int Rank { get; private set; }

			public decimal DisplaySpecies { get; private set; } // 名前表示上の種族
			public int DataSpecies { get; private set; } // PKHeXデータ上のインデックス
			public bool IsDataSWSH { get; private set; }

			public int FlawlessIvs { get; private set; }
			public bool IsGigantamax { get; private set; }
			public int ShinyType { get; private set; }
			public int Ability { get; private set; }
			public bool IsFixedGender { get; private set; }
			bool isGenderLockedByRaid;

			public override string ToString() { return Key; }

			// データ取得
			public int NatureTableId {
				get {
					// ストリンダー対応
					if (DisplaySpecies == 849)
					{
						return 1; // ハイ
					}
					if (DisplaySpecies == 1154)
					{
						return 2; // ロー
					}
					return 0;
				}
			}

			public Pokemon(RaidTemplate entry, int rank)
			{
				Rank = rank;

				int rawSpecies = entry.Species;
				decimal altForm = entry.AltForm;

				DisplaySpecies = rawSpecies;
				IsDataSWSH = true;

				// マホイップ、カラナクシ、トリトドンは無視
				if (rawSpecies == 869 || rawSpecies == 422 || rawSpecies == 423)
				{
					altForm = 0;
				}
				// FCロトムは全て1に
				else if (rawSpecies == 479)
				{
					if (altForm != 0)
					{
						altForm = 1;
					}
				}

				// ストリンダー（ロー）
				if (rawSpecies == 849 && altForm == 1)
				{
					DisplaySpecies = 1154;
				}
				else
				{
					DisplaySpecies = rawSpecies + altForm / 10m;
				}

				// PKHeX上のindexを取得
				if (altForm != 0)
				{
					DataSpecies = PersonalTable.SWSH[rawSpecies].FormeIndex(rawSpecies, entry.AltForm);
					// 存在しないものは以前のデータを使う
					if (DataSpecies == rawSpecies)
					{
						PersonalInfo tempInfo = PersonalTable.SWSH[DataSpecies];
						if (tempInfo.ATK == 0)
						{
							DataSpecies = PersonalTable.USUM[rawSpecies].FormeIndex(rawSpecies, entry.AltForm);
							IsDataSWSH = false;
						}
					}
				}
				else
				{
					DataSpecies = rawSpecies;
				}				

				FlawlessIvs = entry.FlawlessIVs;
				IsGigantamax = entry.IsGigantamax;
				ShinyType = entry.ShinyType;

				// 特性
				Ability = entry.Ability;

				PersonalInfo info = IsDataSWSH ? PersonalTable.SWSH[DataSpecies] : PersonalTable.USUM[DataSpecies];
				if (IsDataSWSH && info.ATK == 0)
				{
					info = PersonalTable.USUM[DataSpecies];
					IsDataSWSH = false;
				}

				// レイドデータで固定されているのはイエッサン、ニャオニクス、エンニュートのみ
				// ♂のみ：バルキー系、エルレイド、ナゲキ、ダゲキ、ウォーグル系、オーロンゲ系
				// ♀のみ：ビークイン、ユキメノコ、バルジーナ系、アマージョ系、ブリムオン系、マホイップ系
				if(info.Genderless || info.OnlyFemale || info.OnlyMale)
				{
					IsFixedGender = true;
				}
				else
				{
					isGenderLockedByRaid = entry.Gender != 0;
					IsFixedGender = isGenderLockedByRaid;
				}

				RefreshKey();
			}

			public void RefreshKey()
			{
				// キーを作成
				string key = Messages.Instance.RankPrefix[Rank];
				bool isExist = false;
				foreach (var pokemon in Messages.Instance.Pokemon)
				{
					if (pokemon.Value == DisplaySpecies)
					{
						key += pokemon.Key;
						isExist = true;
						break;
					}
				}
				// 存在しない場合はPKHeXから取ってくる
				if (!isExist)
				{
					var list = PKHeX.Core.Util.GetSpeciesList(Messages.Instance.LangCode);
					int listId = (int)DisplaySpecies;
					if (listId < list.Length)
					{
						key += list[listId];
					}
				}

				if (IsGigantamax)
				{
					key += Messages.Instance.SystemLabel["Gigantamax"];
				}

				if (isGenderLockedByRaid)
					key += " (" + Messages.Instance.SystemLabel["GenderFixed"] + ")";
				if (ShinyType == 2)
					key += " (" + Messages.Instance.SystemLabel["ForcedShiny"] + ")";

				// V固定数のkeyを付与
				key += $" [{Messages.Instance.IvsInfo[FlawlessIvs]} / ";

				// 特性のkeyを付与
				if (Ability == 2)
				{
					key += $"{Messages.Instance.SystemLabel["HiddenFixed"]}]";
				}
				else if (Ability == 3)
				{
					key += $"{Messages.Instance.SystemLabel["NoHidden"]}]";
				}
				else if (Ability == 4)
				{
					key += $"{Messages.Instance.SystemLabel["HiddenPossible"]}]";
				}
				else
				{
					key += Messages.Instance.Ability[Ability] + "]";
				}

				Key = key;
			}
		}
	}
}
