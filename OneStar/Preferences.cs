using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;

namespace OneStar
{
	internal static class AppFiles
	{
		public static string Bundled(string name) => Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "data", name);
		internal static string UserDirectory => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OneStar");

		internal static void Install(string stagedPath, string destination)
		{
			if (!File.Exists(destination))
			{
				try { File.Move(stagedPath, destination); return; }
				catch (IOException) when (File.Exists(destination)) { }
			}
			File.Replace(stagedPath, destination, null);
		}
	}

	public class Preferences
	{
		readonly string configPath;

		public Preferences() : this(AppFiles.UserDirectory) { }
		internal Preferences(string userDirectory)
		{
			configPath = Path.Combine(userDirectory, "config.json");
		}

		// 言語設定
		[JsonProperty] Language m_Language = Language.Japanese;

		// バージョン
		[JsonProperty] int m_GameVersion = 0;

		// イベントレイド
		[JsonProperty] string m_EventId = "20201102";

		// GPU使用
		[JsonProperty] bool m_isUseGpu = false;

		// GPU設定
		[JsonProperty] int m_GpuLoop = 8;

		// 検索設定
		[JsonProperty] bool m_SearchShowDuration = false;
		[JsonProperty] bool m_SearchStop = true;

		// リスト設定
		[JsonProperty] int m_ListMaxFrame = 5000;
		[JsonProperty] bool m_ListOnlyShiny = false;
		[JsonProperty] bool m_ListShowSeed = false;
		[JsonProperty] bool m_ListShowEC = false;
		[JsonProperty] bool m_ListShowAbilityName = false;

        #region 取得
        [JsonIgnore]
		public Language Language {
			get { return m_Language; }
			set {
				if (m_Language == value) return;
				m_Language = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public int GameVersion {
			get { return m_GameVersion; }
			set {
				if (m_GameVersion == value) return;
				m_GameVersion = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public string EventId {
			get { return m_EventId; }
			set {
				if (m_EventId == value) return;
				m_EventId = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool IsUseGpu { 
			get { return m_isUseGpu; }
			set {
				if (m_isUseGpu == value) return;
				m_isUseGpu = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public int GpuLoop {
			get { return m_GpuLoop; }
			set {
				if (m_GpuLoop == value) return;
				m_GpuLoop = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool SearchShowDuration
		{
			get { return m_SearchShowDuration; }
			set
			{
				if (m_SearchShowDuration == value) return;
				m_SearchShowDuration = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool SearchStop
		{
			get { return m_SearchStop; }
			set
			{
				if (m_SearchStop == value) return;
				m_SearchStop = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public int ListMaxFrame { 
			get { return m_ListMaxFrame; }
			set {
				if (m_ListMaxFrame == value) return;
				m_ListMaxFrame = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool ListOnlyShiny
		{
			get { return m_ListOnlyShiny; }
			set
			{
				if (m_ListOnlyShiny == value) return;
				m_ListOnlyShiny = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool ListShowSeed
		{
			get { return m_ListShowSeed; }
			set
			{
				if (m_ListShowSeed == value) return;
				m_ListShowSeed = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool ListShowEC
		{
			get { return m_ListShowEC; }
			set
			{
				if (m_ListShowEC == value) return;
				m_ListShowEC = value;
				Serialize();
			}
		}
		[JsonIgnore]
		public bool ListShowAbilityName
		{
			get { return m_ListShowAbilityName; }
			set
			{
				if (m_ListShowAbilityName == value) return;
				m_ListShowAbilityName = value;
				Serialize();
			}
		}
        #endregion

        // 初期設定
        public void Initialize()
		{
			m_Language = Language.Japanese;
			m_GameVersion = 0;
			m_EventId = "20201102";
			m_isUseGpu = false;
			m_GpuLoop = 8;
			m_SearchShowDuration = false;
			m_SearchStop = true;
			m_ListMaxFrame = 5000;
			m_ListOnlyShiny = false;
			m_ListShowSeed = false;
			m_ListShowEC = false;
			m_ListShowAbilityName = false;
		}

		// コピー
		void Copy(Preferences src)
		{
			m_Language = Enum.IsDefined(typeof(Language), src.m_Language) ? src.m_Language : Language.Japanese;
			m_GameVersion = src.m_GameVersion == 1 ? 1 : 0;
			m_EventId = src.m_EventId;
			m_isUseGpu = src.m_isUseGpu;
			m_GpuLoop = Math.Max(0, Math.Min(8, src.m_GpuLoop));
			m_SearchShowDuration = src.m_SearchShowDuration;
			m_SearchStop = src.m_SearchStop;
			m_ListMaxFrame = Math.Max(0, src.m_ListMaxFrame);
			m_ListOnlyShiny = src.m_ListOnlyShiny;
			m_ListShowSeed = src.m_ListShowSeed;
			m_ListShowEC = src.m_ListShowEC;
			m_ListShowAbilityName = src.m_ListShowAbilityName;
		}

		public event Action<Exception> SaveError;
		bool m_SaveErrorReported;

		public void Serialize()
		{
			string path = configPath;
			string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
			try
			{
				Directory.CreateDirectory(Path.GetDirectoryName(path));
				try
				{
					File.WriteAllText(temp, JsonConvert.SerializeObject(this));
					AppFiles.Install(temp, path);
				}
				finally { File.Delete(temp); }
				m_SaveErrorReported = false;
			}
			catch (Exception ex)
			{
				if (!m_SaveErrorReported) SaveError?.Invoke(ex);
				m_SaveErrorReported = true;
			}
		}

		public bool Deserialize()
		{
			string path = configPath;
			if (!File.Exists(path)) path = AppFiles.Bundled("config.json");
			if (!File.Exists(path)) return false;

			try
			{
				var saved = JsonConvert.DeserializeObject<Preferences>(File.ReadAllText(path));
				if (saved == null) return false;
				Copy(saved);
				return true;
			}
			catch (IOException) { return false; }
			catch (UnauthorizedAccessException) { return false; }
			catch (JsonException) { return false; }
		}
	}
}
