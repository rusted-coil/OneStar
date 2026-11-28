using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;

namespace OneStar
{
	public class Messages
	{
		// データ
		public string LangCode;
		public Dictionary<string, int> Nature;
		public Dictionary<string, int> Characteristic;
		public List<string> Gender;
		public List<string> Ability;
		public List<string> Status;
		public List<string> RankPrefix;
		public List<string> IvsInfo;
		public Dictionary<string, string> SystemLabel;
		public List<string> CheckIvsResult;
		public Dictionary<string, string> ErrorMessage;
		public Dictionary<string, string> SystemMessage;
		public Dictionary<string, string> ListLabel;
        public Dictionary<string, decimal> Pokemon;
		public Dictionary<string, int> Den;
		public List<string> Version;
		public List<string> DenRarity;

		[JsonIgnore] public static Messages Instance { get; private set; }
		[JsonIgnore] public static string ErrorText { get; private set; }

		// 言語を指定して初期化
		public static bool Initialize(Language language)
		{
			string fileName = "";
			string str = "";
			switch (language)
			{
				case Language.Japanese: fileName = "LanguageJp.json"; break;
				case Language.English: fileName = "LanguageEn.json"; break;
				case Language.ChineseZh: fileName = "LanguageZh.json"; break;
				case Language.ChineseZh_TW: fileName = "LanguageZh_TW.json"; break;
			}
			try
			{
				using (StreamReader sr = new StreamReader(AppFiles.Bundled(fileName)))
				{
					str = sr.ReadToEnd();
				}
			}
			catch (Exception e)
			{
				// エラー
				ErrorText = e.ToString();
				return false;
			}

			try
			{
				var loaded = JsonConvert.DeserializeObject<Messages>(str);
				if (loaded?.SystemLabel == null || loaded.Den == null || loaded.Nature == null)
					throw new InvalidDataException(fileName);
				Instance = loaded;
			}
			catch (Exception e)
			{
				// エラー
				ErrorText = e.ToString();
				return false;
			}

			return Instance != null;
		}
	}
}
