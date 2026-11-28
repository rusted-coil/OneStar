using System;
using OneStarCalculator;
using System.Windows.Forms;
using System.Threading;
using System.Threading.Tasks;
using System.IO;
using System.Collections.Generic;
using IVCalcNetFramework;
using System.Linq;
using PKHeX_Raid_Plugin;
using System.Net.Http;
using PKHeX.Core;

namespace OneStar
{
	// 設定項目
	public enum Language
	{
		Japanese,
		English,
		ChineseZh,
		ChineseZh_TW
	}

	public partial class MainForm : Form
	{
		public bool IsInitialized { get; private set; }

		// 環境設定
		Preferences m_Preferences;
		readonly Action<string> m_ReportError;

		// 巣穴データ
		readonly RaidData c_RaidData;

		// 現在の巣穴データ
		int m_CurrentDenIndex = -2;
		int m_CurrentGameVersion = -1;
		int m_CurrentRarity = -1;
		List<RaidData.Pokemon> m_EncounterList = new List<RaidData.Pokemon>();
		int m_CurrentMapId = 0;

		// イベントレイド関連
		ToolStripMenuItem m_MenuItemEventUpdate = null; // 更新ボタン
		readonly List<ToolStripMenuItem> m_EventYearMenus = new List<ToolStripMenuItem>();

		// GPUスレッド数ボタン
		ToolStripMenuItem[] m_MenuItemGpuLoopList;

		// ポケモン入力フォームごとのセット
		class PokemonInfoForm {
			public ComboBox ComboBoxName { get; set; } = null;
			public TextBox TextBoxLevel { get; set; } = null;
			public TextBox[] TextBoxIvs { get; set; } = new TextBox[6];
			public TextBox[] TextBoxStatus { get; set; } = new TextBox[6];
			public ComboBox ComboBoxNature { get; set; } = null;
			public ComboBox ComboBoxCharacteristic { get; set; } = null;
			public ComboBox ComboBoxAbility { get; set; } = null;
		};
		PokemonInfoForm[] m_PokemonInfo = new PokemonInfoForm[6];

		// 言語設定可能コントロール
		Dictionary<string, Control[]> m_MultiLanguageControls;

		class Star35PanelMode
		{
			public enum ModeType {
				From2V,
				From3V
			};

			public ModeType Mode { get; private set; }

			public override string ToString()
			{
				if (Mode == ModeType.From2V)
				{
					return Messages.Instance.SystemLabel["Pokemon35_1_2V"];
				}
				else if (Mode == ModeType.From3V)
				{
					return Messages.Instance.SystemLabel["Pokemon35_1_3V"];
				}
				return "";
			}

			public Star35PanelMode(ModeType mode)
			{
				Mode = mode;
			}
		};

		int m_is2VEnable = -1;
		int m_is3VEnable = -1;

		Star35PanelMode.ModeType? Get35Mode()
		{
			return (f_ComboBoxModeSelector_35.SelectedItem as Star35PanelMode)?.Mode;
		}

		public MainForm() : this(AppFiles.UserDirectory) { }

		internal MainForm(string userDirectory, Action<string> reportError = null)
		{
			m_ReportError = reportError;
			// 設定の読み込み
			m_Preferences = new Preferences(userDirectory);
			if (!m_Preferences.Deserialize())
			{
				m_Preferences.Initialize();
			}

			// 言語の初期化
			if (!Messages.Initialize(m_Preferences.Language))
			{
				CreateErrorDialog("言語ファイルの読み込みに失敗しました。\n----------\n" + Messages.ErrorText);
				IsInitialized = false;
				return;
			}

			m_Preferences.SaveError += ex => CreateErrorDialog(ex.Message);
			try
			{
				c_RaidData = new RaidData(userDirectory);
			}
			catch (Exception ex)
			{
				CreateErrorDialog(ex.Message);
				return;
			}

			if (c_RaidData.EventLoadWarning != null) CreateErrorDialog(c_RaidData.EventLoadWarning);
			IVCalcNetFramework.IVCalculator.loadData();

			InitializeComponent();
			Text += " " + ProductVersion;

			// ビューの初期化
			InitializeView();

			IsInitialized = true;
		}

		protected override void OnLoad(EventArgs e)
		{
			base.OnLoad(e);
			FitToWorkingArea(Screen.FromHandle(Handle).WorkingArea);
		}

		internal void FitToWorkingArea(System.Drawing.Rectangle area)
		{
			// Use the scaled outer bounds, including the title bar and borders.
			var bounds = Bounds;
			if (bounds.Height > area.Height)
			{
				bounds.Height = area.Height;
				bounds.Width = Math.Min(bounds.Width + SystemInformation.VerticalScrollBarWidth, area.Width);
			}
			bounds.X = Math.Max(area.Left, Math.Min(bounds.X, area.Right - bounds.Width));
			bounds.Y = Math.Max(area.Top, Math.Min(bounds.Y, area.Bottom - bounds.Height));
			Bounds = bounds;
		}

		bool IsGpuAvailable()
		{
			// 32bit版は不可
#if _X86
			CreateErrorDialog(Messages.Instance.ErrorMessage["GpuError32bit"]);
			return false;
#else
			try
			{
				if (SeedSearcher.GetCudaDeviceCount() > 0)
					return true;
				CreateErrorDialog(Messages.Instance.ErrorMessage["NoCudaDevice"]);
			}
			catch (Exception ex)
			{
				CreateErrorDialog(ex.GetBaseException().Message);
			}
			return false;
#endif
		}

		void InitializeComboBox()
		{
			// 巣穴
			foreach (var key in Messages.Instance.Den.Keys)
			{
				f_ComboBoxDenName.Items.Add(key);
			}

			foreach (var version in Messages.Instance.Version)
			{
				f_ComboBoxGameVersion.Items.Add(version);
			}
			foreach (var rarity in Messages.Instance.DenRarity)
			{
				f_ComboBoxRarity.Items.Add(rarity);
			}

			// ★3～5パネル
			PokemonFormUtility.SetNatureComboBox(f_ComboBoxNature_351);
			PokemonFormUtility.SetNatureComboBox(f_ComboBoxNature_352);
			PokemonFormUtility.SetNatureComboBox(f_ComboBoxNature_353);
			PokemonFormUtility.SetCharacteristicComboBox(f_ComboBoxCharacteristic_351);
			PokemonFormUtility.SetCharacteristicComboBox(f_ComboBoxCharacteristic_352);
			PokemonFormUtility.SetCharacteristicComboBox(f_ComboBoxCharacteristic_353);

			// ★1～2パネル
			PokemonFormUtility.SetNatureComboBox(f_ComboBoxNature_1);
			PokemonFormUtility.SetNatureComboBox(f_ComboBoxNature_2);
			PokemonFormUtility.SetNatureComboBox(f_ComboBoxNature_3);
			PokemonFormUtility.SetCharacteristicComboBox(f_ComboBoxCharacteristic_1);
			PokemonFormUtility.SetCharacteristicComboBox(f_ComboBoxCharacteristic_2);
			PokemonFormUtility.SetCharacteristicComboBox(f_ComboBoxCharacteristic_3);
		}

		void InitializeView()
		{
			f_PicturePoint.Parent = DenMap;
			f_PicturePoint.Visible = false;

			// ★3～5パネル
			SetCheckResult(-1);

			// 共通
			f_TextBoxRerollsLower.Text = "0";
			f_TextBoxRerollsUpper.Text = "3";

			// 設定をセット
			if (m_Preferences.IsUseGpu)
			{
				// 使用不可
				if (!IsGpuAvailable())
				{
					m_Preferences.IsUseGpu = false;
				}
			}
			f_MenuItemUseGpu.Checked = m_Preferences.IsUseGpu;
			m_MenuItemGpuLoopList = new ToolStripMenuItem[]{
				f_MenuItemGpuLoop29,
				f_MenuItemGpuLoop28,
				f_MenuItemGpuLoop27,
				f_MenuItemGpuLoop26,
				f_MenuItemGpuLoop25,
				f_MenuItemGpuLoop24,
				f_MenuItemGpuLoop23,
				f_MenuItemGpuLoop22,
				f_MenuItemGpuLoop21,
			};
			if (m_Preferences.GpuLoop < 0)
			{
				m_Preferences.GpuLoop = 0;
			}
			else if (m_Preferences.GpuLoop > 8)
			{
				m_Preferences.GpuLoop = 8;
			}
			m_MenuItemGpuLoopList[m_Preferences.GpuLoop].Checked = true;
			f_CheckBoxStop.Checked = m_Preferences.SearchStop;
			f_CheckBoxShowResultTime.Checked = m_Preferences.SearchShowDuration;
			f_TextBoxMaxFrame.Text = m_Preferences.ListMaxFrame.ToString();
			f_CheckBoxListShiny.Checked = m_Preferences.ListOnlyShiny;
			f_CheckBoxShowSeed.Checked = m_Preferences.ListShowSeed;
			f_CheckBoxShowEC.Checked = m_Preferences.ListShowEC;
			f_CheckBoxShowAbilityName.Checked = m_Preferences.ListShowAbilityName;

#region ポケモンフォーム情報キャッシュ
			// 扱いやすいようにキャッシュ
			m_PokemonInfo[0] = new PokemonInfoForm();
			m_PokemonInfo[0].ComboBoxName = f_ComboBoxPokemon_1;
			m_PokemonInfo[0].TextBoxLevel = f_TextBoxLevel_1;
			m_PokemonInfo[0].TextBoxIvs[0] = f_TextBoxIv0_1;
			m_PokemonInfo[0].TextBoxIvs[1] = f_TextBoxIv1_1;
			m_PokemonInfo[0].TextBoxIvs[2] = f_TextBoxIv2_1;
			m_PokemonInfo[0].TextBoxIvs[3] = f_TextBoxIv3_1;
			m_PokemonInfo[0].TextBoxIvs[4] = f_TextBoxIv4_1;
			m_PokemonInfo[0].TextBoxIvs[5] = f_TextBoxIv5_1;
			m_PokemonInfo[0].TextBoxStatus[0] = f_TextBoxStatus0_1;
			m_PokemonInfo[0].TextBoxStatus[1] = f_TextBoxStatus1_1;
			m_PokemonInfo[0].TextBoxStatus[2] = f_TextBoxStatus2_1;
			m_PokemonInfo[0].TextBoxStatus[3] = f_TextBoxStatus3_1;
			m_PokemonInfo[0].TextBoxStatus[4] = f_TextBoxStatus4_1;
			m_PokemonInfo[0].TextBoxStatus[5] = f_TextBoxStatus5_1;
			m_PokemonInfo[0].ComboBoxNature = f_ComboBoxNature_1;
			m_PokemonInfo[0].ComboBoxCharacteristic = f_ComboBoxCharacteristic_1;
			m_PokemonInfo[0].ComboBoxAbility = f_ComboBoxAbility_1;
			m_PokemonInfo[1] = new PokemonInfoForm();
			m_PokemonInfo[1].ComboBoxName = f_ComboBoxPokemon_2;
			m_PokemonInfo[1].TextBoxLevel = f_TextBoxLevel_2;
			m_PokemonInfo[1].TextBoxIvs[0] = f_TextBoxIv0_2;
			m_PokemonInfo[1].TextBoxIvs[1] = f_TextBoxIv1_2;
			m_PokemonInfo[1].TextBoxIvs[2] = f_TextBoxIv2_2;
			m_PokemonInfo[1].TextBoxIvs[3] = f_TextBoxIv3_2;
			m_PokemonInfo[1].TextBoxIvs[4] = f_TextBoxIv4_2;
			m_PokemonInfo[1].TextBoxIvs[5] = f_TextBoxIv5_2;
			m_PokemonInfo[1].TextBoxStatus[0] = f_TextBoxStatus0_2;
			m_PokemonInfo[1].TextBoxStatus[1] = f_TextBoxStatus1_2;
			m_PokemonInfo[1].TextBoxStatus[2] = f_TextBoxStatus2_2;
			m_PokemonInfo[1].TextBoxStatus[3] = f_TextBoxStatus3_2;
			m_PokemonInfo[1].TextBoxStatus[4] = f_TextBoxStatus4_2;
			m_PokemonInfo[1].TextBoxStatus[5] = f_TextBoxStatus5_2;
			m_PokemonInfo[1].ComboBoxNature = f_ComboBoxNature_2;
			m_PokemonInfo[1].ComboBoxCharacteristic = f_ComboBoxCharacteristic_2;
			m_PokemonInfo[1].ComboBoxAbility = f_ComboBoxAbility_2;
			m_PokemonInfo[2] = new PokemonInfoForm();
			m_PokemonInfo[2].ComboBoxName = f_ComboBoxPokemon_3;
			m_PokemonInfo[2].TextBoxLevel = f_TextBoxLevel_3;
			m_PokemonInfo[2].TextBoxIvs[0] = f_TextBoxIv0_3;
			m_PokemonInfo[2].TextBoxIvs[1] = f_TextBoxIv1_3;
			m_PokemonInfo[2].TextBoxIvs[2] = f_TextBoxIv2_3;
			m_PokemonInfo[2].TextBoxIvs[3] = f_TextBoxIv3_3;
			m_PokemonInfo[2].TextBoxIvs[4] = f_TextBoxIv4_3;
			m_PokemonInfo[2].TextBoxIvs[5] = f_TextBoxIv5_3;
			m_PokemonInfo[2].TextBoxStatus[0] = f_TextBoxStatus0_3;
			m_PokemonInfo[2].TextBoxStatus[1] = f_TextBoxStatus1_3;
			m_PokemonInfo[2].TextBoxStatus[2] = f_TextBoxStatus2_3;
			m_PokemonInfo[2].TextBoxStatus[3] = f_TextBoxStatus3_3;
			m_PokemonInfo[2].TextBoxStatus[4] = f_TextBoxStatus4_3;
			m_PokemonInfo[2].TextBoxStatus[5] = f_TextBoxStatus5_3;
			m_PokemonInfo[2].ComboBoxNature = f_ComboBoxNature_3;
			m_PokemonInfo[2].ComboBoxCharacteristic = f_ComboBoxCharacteristic_3;
			m_PokemonInfo[2].ComboBoxAbility = f_ComboBoxAbility_3;
			m_PokemonInfo[3] = new PokemonInfoForm();
			m_PokemonInfo[3].ComboBoxName = f_ComboBoxPokemon_351;
			m_PokemonInfo[3].TextBoxLevel = f_TextBoxLevel_351;
			m_PokemonInfo[3].TextBoxIvs[0] = f_TextBoxIv0_351;
			m_PokemonInfo[3].TextBoxIvs[1] = f_TextBoxIv1_351;
			m_PokemonInfo[3].TextBoxIvs[2] = f_TextBoxIv2_351;
			m_PokemonInfo[3].TextBoxIvs[3] = f_TextBoxIv3_351;
			m_PokemonInfo[3].TextBoxIvs[4] = f_TextBoxIv4_351;
			m_PokemonInfo[3].TextBoxIvs[5] = f_TextBoxIv5_351;
			m_PokemonInfo[3].TextBoxStatus[0] = f_TextBoxStatus0_351;
			m_PokemonInfo[3].TextBoxStatus[1] = f_TextBoxStatus1_351;
			m_PokemonInfo[3].TextBoxStatus[2] = f_TextBoxStatus2_351;
			m_PokemonInfo[3].TextBoxStatus[3] = f_TextBoxStatus3_351;
			m_PokemonInfo[3].TextBoxStatus[4] = f_TextBoxStatus4_351;
			m_PokemonInfo[3].TextBoxStatus[5] = f_TextBoxStatus5_351;
			m_PokemonInfo[3].ComboBoxNature = f_ComboBoxNature_351;
			m_PokemonInfo[3].ComboBoxCharacteristic = f_ComboBoxCharacteristic_351;
			m_PokemonInfo[3].ComboBoxAbility = f_ComboBoxAbility_351;
			m_PokemonInfo[4] = new PokemonInfoForm();
			m_PokemonInfo[4].ComboBoxName = f_ComboBoxPokemon_352;
			m_PokemonInfo[4].TextBoxLevel = f_TextBoxLevel_352;
			m_PokemonInfo[4].TextBoxIvs[0] = f_TextBoxIv0_352;
			m_PokemonInfo[4].TextBoxIvs[1] = f_TextBoxIv1_352;
			m_PokemonInfo[4].TextBoxIvs[2] = f_TextBoxIv2_352;
			m_PokemonInfo[4].TextBoxIvs[3] = f_TextBoxIv3_352;
			m_PokemonInfo[4].TextBoxIvs[4] = f_TextBoxIv4_352;
			m_PokemonInfo[4].TextBoxIvs[5] = f_TextBoxIv5_352;
			m_PokemonInfo[4].TextBoxStatus[0] = f_TextBoxStatus0_352;
			m_PokemonInfo[4].TextBoxStatus[1] = f_TextBoxStatus1_352;
			m_PokemonInfo[4].TextBoxStatus[2] = f_TextBoxStatus2_352;
			m_PokemonInfo[4].TextBoxStatus[3] = f_TextBoxStatus3_352;
			m_PokemonInfo[4].TextBoxStatus[4] = f_TextBoxStatus4_352;
			m_PokemonInfo[4].TextBoxStatus[5] = f_TextBoxStatus5_352;
			m_PokemonInfo[4].ComboBoxNature = f_ComboBoxNature_352;
			m_PokemonInfo[4].ComboBoxCharacteristic = f_ComboBoxCharacteristic_352;
			m_PokemonInfo[4].ComboBoxAbility = f_ComboBoxAbility_352;
			m_PokemonInfo[5] = new PokemonInfoForm();
			m_PokemonInfo[5].ComboBoxName = f_ComboBoxPokemon_353;
			m_PokemonInfo[5].TextBoxLevel = f_TextBoxLevel_353;
			m_PokemonInfo[5].TextBoxIvs[0] = f_TextBoxIv0_353;
			m_PokemonInfo[5].TextBoxIvs[1] = f_TextBoxIv1_353;
			m_PokemonInfo[5].TextBoxIvs[2] = f_TextBoxIv2_353;
			m_PokemonInfo[5].TextBoxIvs[3] = f_TextBoxIv3_353;
			m_PokemonInfo[5].TextBoxIvs[4] = f_TextBoxIv4_353;
			m_PokemonInfo[5].TextBoxIvs[5] = f_TextBoxIv5_353;
			m_PokemonInfo[5].TextBoxStatus[0] = f_TextBoxStatus0_353;
			m_PokemonInfo[5].TextBoxStatus[1] = f_TextBoxStatus1_353;
			m_PokemonInfo[5].TextBoxStatus[2] = f_TextBoxStatus2_353;
			m_PokemonInfo[5].TextBoxStatus[3] = f_TextBoxStatus3_353;
			m_PokemonInfo[5].TextBoxStatus[4] = f_TextBoxStatus4_353;
			m_PokemonInfo[5].TextBoxStatus[5] = f_TextBoxStatus5_353;
			m_PokemonInfo[5].ComboBoxNature = f_ComboBoxNature_353;
			m_PokemonInfo[5].ComboBoxCharacteristic = f_ComboBoxCharacteristic_353;
			m_PokemonInfo[5].ComboBoxAbility = f_ComboBoxAbility_353;
			foreach (var input in m_PokemonInfo[3].TextBoxIvs)
				input.TextChanged += (sender, e) => SetCheckResult(-1);
			// コールバックをセット
			for (int a = 0; a < 6; ++a)
			{
				for (int b = 0; b < 6; ++b)
				{
					// ラムダ式へのキャプチャのためローカル変数にコピー
					var tb1 = m_PokemonInfo[a].TextBoxIvs[b];
					var tb2 = m_PokemonInfo[a].TextBoxStatus[b];
					m_PokemonInfo[a].TextBoxIvs[b].Enter += new System.EventHandler((object sender, EventArgs e) => { EnterTextBoxAllSelect(tb1); });
					m_PokemonInfo[a].TextBoxStatus[b].Enter += new System.EventHandler((object sender, EventArgs e) => { EnterTextBoxAllSelect(tb2); });
				}
				var tb3 = m_PokemonInfo[a].TextBoxLevel;
				m_PokemonInfo[a].TextBoxLevel.Enter += new System.EventHandler((object sender, EventArgs e) => { EnterTextBoxAllSelect(tb3); });
			}
#endregion

			m_MenuItemEventUpdate = new ToolStripMenuItem { Name = "f_StripMenuItemUpdateEventData" };
			m_MenuItemEventUpdate.Click += UpdateEventToolStripMenuItem_Click;
			f_StripMenuItemEventRaid.DropDownItems.Add(m_MenuItemEventUpdate);

			// 言語設定用コントロールをセット
			m_MultiLanguageControls = new Dictionary<string, Control[]>();
			m_MultiLanguageControls["Tab35"] = new Control[] { f_TabPage1 };
			m_MultiLanguageControls["Tab12"] = new Control[] { f_TabPage2 };
			m_MultiLanguageControls["TabList"] = new Control[] { f_TabPage3 };
			m_MultiLanguageControls["Ivs"] = new Control[]{
				f_LabelIvs_1,
				f_LabelIvs_2,
				f_LabelIvs_3,
				f_LabelIvs_351,
				f_LabelIvs_352,
				f_LabelIvs_353,
			};
			m_MultiLanguageControls["Pokemon35_2"] = new Control[] { f_GroupBoxPokemon_352 };
			m_MultiLanguageControls["Pokemon35_3"] = new Control[] { f_GroupBoxPokemon_353 };
			m_MultiLanguageControls["Pokemon12_1"] = new Control[] { f_GroupBoxPokemon_1 };
			m_MultiLanguageControls["Pokemon12_2"] = new Control[] { f_GroupBoxPokemon_2 };
			m_MultiLanguageControls["Pokemon12_3"] = new Control[] { f_CheckBoxThirdEnable };
			m_MultiLanguageControls["CheckIvsButton"] = new Control[] { f_ButtonIvsCheck };
			m_MultiLanguageControls["CheckIvsResultTitle"] = new Control[] { f_LabelCheckResultTitle };
			m_MultiLanguageControls["MaxFrame"] = new Control[] { f_LabelMaxFrame };
			m_MultiLanguageControls["OnlyShiny"] = new Control[] { f_CheckBoxListShiny };
			m_MultiLanguageControls["ShowSeed"] = new Control[] { f_CheckBoxShowSeed };
			m_MultiLanguageControls["ShowEC"] = new Control[] { f_CheckBoxShowEC };
			m_MultiLanguageControls["ListButton"] = new Control[] { f_ButtonListGenerate };
			m_MultiLanguageControls["ShowDuration"] = new Control[] { f_CheckBoxShowResultTime };
			m_MultiLanguageControls["StartSearch"] = new Control[] { f_ButtonStartSearch };
			m_MultiLanguageControls["Rerolls"] = new Control[] { f_LabelRerolls };
			m_MultiLanguageControls["Range"] = new Control[] { f_LabelRerollsRange };
			m_MultiLanguageControls["SearchStop"] = new Control[] { f_CheckBoxStop };
			m_MultiLanguageControls["Information"] = new Control[] {
				f_ButtonEncounterInfo_1,
				f_ButtonEncounterInfo_2,
				f_ButtonEncounterInfo_3,
				f_ButtonEncounterInfo_351,
				f_ButtonEncounterInfo_352,
				f_ButtonEncounterInfo_353,
			};
			m_MultiLanguageControls["Den"] = new Control[] { f_LabelDenName };
			m_MultiLanguageControls["GameVersion"] = new Control[] { f_LabelGameVersion };
			m_MultiLanguageControls["DenType"] = new Control[] { f_LabelRarity };
			m_MultiLanguageControls["Attribute"] = new Control[] {
				f_GroupBoxStatus1,
				f_GroupBoxStatus2,
				f_GroupBoxStatus3,
				f_GroupBoxStatus351,
				f_GroupBoxStatus352,
				f_GroupBoxStatus353,
			};

			// 言語を適用
			ChangeLanguage(true, m_Preferences.Language);
		}

		void CreateErrorDialog(string text)
		{
			if (m_ReportError != null)
				m_ReportError(text);
			else
				MessageBox.Show(text, Messages.Instance?.ErrorMessage["DialogTitle"] ?? "エラー", MessageBoxButtons.OK, MessageBoxIcon.Error);
		}

		void SetCheckResult(int result)
		{
			switch (result)
			{
				case -1:
					f_LabelCheckResult.Text = "-";
					f_LabelCheckResult.ForeColor = System.Drawing.Color.Black;
					break;

				case 1:
					f_LabelCheckResult.Text = Messages.Instance.CheckIvsResult[0];
					f_LabelCheckResult.ForeColor = System.Drawing.Color.Red;
					break;

				case 3:
					f_LabelCheckResult.Text = Messages.Instance.CheckIvsResult[1];
					f_LabelCheckResult.ForeColor = System.Drawing.Color.Blue;
					break;

				case 4:
					f_LabelCheckResult.Text = Messages.Instance.CheckIvsResult[2];
					f_LabelCheckResult.ForeColor = System.Drawing.Color.Blue;
					break;

				case 7:
					f_LabelCheckResult.Text = Messages.Instance.CheckIvsResult[3];
					f_LabelCheckResult.ForeColor = System.Drawing.Color.Blue;
					break;

				case 0:
					f_LabelCheckResult.Text = Messages.Instance.CheckIvsResult[4];
					f_LabelCheckResult.ForeColor = System.Drawing.Color.Black;
					break;
			}
		}

		// モード選択変更イベント
		private void f_ComboBoxModeSelector_35_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshPokemonComboBox();
		}

		// 入力済みの各観測を、条件を登録する前にまとめて検証する。
		class Observation
		{
			public RaidData.Pokemon Pokemon;
			public int[] Ivs;
			public int Ability;
			public int Nature;
			public int Characteristic;

			public void Register(SeedSearcher searcher, int index)
			{
				searcher.SetCondition(index, Ivs[0], Ivs[1], Ivs[2], Ivs[3], Ivs[4], Ivs[5],
					Ability, Nature, Pokemon.NatureTableId, Characteristic,
					Pokemon.IsFixedGender, Pokemon.Ability, Pokemon.FlawlessIvs);
			}
		}

		bool TryReadIvs(int index, out int[] ivs)
		{
			ivs = new int[6];
			for (int i = 0; i < ivs.Length; ++i)
			{
				if (!int.TryParse(m_PokemonInfo[index].TextBoxIvs[i].Text, out ivs[i]) || ivs[i] < 0 || ivs[i] > 31)
				{
					CreateErrorDialog(Messages.Instance.ErrorMessage["IvsFormat"]);
					return false;
				}
			}
			return true;
		}

		private void f_ButtonIvsCheck_Click(object sender, EventArgs e)
		{
			var mode = Get35Mode();
			if (!mode.HasValue || !TryReadIvs(3, out int[] ivs))
				return;
			int fixedCount = mode == Star35PanelMode.ModeType.From2V ? 2 : 3;
			int perfect = ivs.Count(iv => iv == 31);
			if (perfect < fixedCount)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["IvsStrict"]);
				return;
			}
			var available = f_ComboBoxPokemon_352.Items.Cast<RaidData.Pokemon>().Select(p => p.FlawlessIvs);
			bool three = available.Contains(3) && PokemonFormUtility.TryBuildTarget(ivs, fixedCount, 3, null, out _);
			bool four = available.Contains(4) && PokemonFormUtility.TryBuildTarget(ivs, fixedCount, 4, null, out _);
			if ((three || four) && perfect > fixedCount)
				SetCheckResult(0);
			else
				SetCheckResult(three && four ? 7 : three ? 3 : four ? 4 : 1);
		}

		bool TryReadObservation(int index, out Observation observation)
		{
			observation = null;
			var form = m_PokemonInfo[index];
			var pokemon = form.ComboBoxName.SelectedItem as RaidData.Pokemon;
			var ability = form.ComboBoxAbility.SelectedItem as PokemonFormUtility.AbilityItem;
			if (pokemon == null || ability == null)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["InvalidPokemon"]);
				return false;
			}
			if (!TryReadIvs(index, out int[] ivs))
				return false;
			if (ivs.Count(iv => iv == 31) < pokemon.FlawlessIvs)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["IvsStrict"]);
				return false;
			}
			int characteristic = Messages.Instance.Characteristic[form.ComboBoxCharacteristic.Text];
			// 個性の順序は H A B S C D、個体値の入力順は H A B C D S。
			int stat = IVCalculator.characteristic(characteristic).Item1;
			int highest = ivs.Max();
			if (ivs[stat] != highest || highest % 5 != 1)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage[pokemon.FlawlessIvs == 0
					? "CharacteristicMismatchZero" : "CharacteristicMismatch"]);
				return false;
			}
			observation = new Observation {
				Pokemon = pokemon, Ivs = ivs, Ability = ability.Type,
				Nature = Messages.Instance.Nature[form.ComboBoxNature.Text], Characteristic = characteristic
			};
			return true;
		}

		private async void ButtonStartSearch_Click(object sender, EventArgs e)
		{
			if (m_Operation != null)
			{
				m_Operation.Cancel();
				return;
			}
			if (f_TabControlMain.SelectedIndex != 0 && f_TabControlMain.SelectedIndex != 1)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["NotSearchTab"]);
				return;
			}
			if (!int.TryParse(f_TextBoxRerollsLower.Text, out int min) || !int.TryParse(f_TextBoxRerollsUpper.Text, out int max)
				|| min < 0 || min > max)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["RerollRange"]);
				return;
			}
			await RunOperation(async token =>
			{
				var searcher = ReadSearchConditions(f_TabControlMain.SelectedIndex == 0);
				if (searcher != null)
					await SearchImpl(searcher, min, max, token);
			});
		}

		internal SeedSearcher ReadSearchConditions(bool star35)
		{
			int first = star35 ? 3 : 0;
			var observations = new Observation[star35 || f_CheckBoxThirdEnable.Checked ? 3 : 2];
			for (int i = 0; i < observations.Length; ++i)
				if (!TryReadObservation(first + i, out observations[i]))
					return null;

			int firstFixed = star35 ? observations[0].Pokemon.FlawlessIvs : 1;
			var mode = SeedSearcher.Mode.Star12;
			int[] target = null;
			if (star35)
			{
				if (!PokemonFormUtility.TryBuildTarget(observations[0].Ivs, firstFixed,
					observations[1].Pokemon.FlawlessIvs, observations[1].Ivs, out target))
				{
					CreateErrorDialog(Messages.Instance.ErrorMessage["InsufficientTarget"]);
					return null;
				}
				mode = m_Preferences.IsUseGpu ? SeedSearcher.Mode.Cuda35 :
					(firstFixed == 2 ? SeedSearcher.Mode.Star35_6 : SeedSearcher.Mode.Star35_5);
			}
			var searcher = new SeedSearcher(mode);
			for (int i = 0; i < observations.Length; ++i)
				observations[i].Register(searcher, i);
			if (star35)
			{
				searcher.SetTargetCondition(target);
				searcher.CudaLoopPartition = m_Preferences.GpuLoop + (firstFixed == 2 ? 1 : 0);
			}
			return searcher;
		}

		CancellationTokenSource m_Operation;
		bool m_CloseAfterOperation;

		protected override void OnFormClosing(FormClosingEventArgs e)
		{
			if (m_Operation != null)
			{
				e.Cancel = true;
				m_CloseAfterOperation = true;
				m_Operation.Cancel();
			}
			base.OnFormClosing(e);
		}

		async Task RunOperation(Func<CancellationToken, Task> run)
		{
			if (m_Operation != null)
				return;
			using (var operation = new CancellationTokenSource())
			{
				m_Operation = operation;
				menuStrip1.Enabled = false;
				groupBox1.Enabled = false;
				f_TabControlMain.Enabled = false;
				f_ButtonStartSearch.Text = Messages.Instance.SystemLabel["CancelOperation"];
				try
				{
					await run(operation.Token);
				}
				catch (OperationCanceledException) when (operation.IsCancellationRequested) { }
				catch (Exception ex)
				{
					CreateErrorDialog(ex.GetBaseException().Message);
				}
				finally
				{
					m_Operation = null;
					menuStrip1.Enabled = true;
					groupBox1.Enabled = true;
					f_TabControlMain.Enabled = true;
					f_ButtonStartSearch.Text = Messages.Instance.SystemLabel["StartSearch"];
				}
			}
			if (m_CloseAfterOperation)
				Close();
		}

		private void ReportProgress(int permille)
		{
			f_ButtonStartSearch.Text = Messages.Instance.SystemLabel["CancelOperation"] + $" {permille / 10.0f:0.0}%";
		}

		// 検索処理共通
		async Task SearchImpl(SeedSearcher searcher, int minRerolls, int maxRerolls, CancellationToken token, ulong? testSeed = null)
		{
			bool isTest = testSeed.HasValue;
			bool isEnableStop = !isTest && f_CheckBoxStop.Checked;

			// 時間計測
			bool isShowResultTime = f_CheckBoxShowResultTime.Checked;
			System.Diagnostics.Stopwatch stopWatch = null;
			if (isShowResultTime || isTest)
			{
				stopWatch = new System.Diagnostics.Stopwatch();
				stopWatch.Start();
			}

			var p = new Progress<int>(value => { if (m_Operation?.Token == token && !token.IsCancellationRequested) ReportProgress(value); });
			await Task.Run(() =>
			{
				searcher.Calculate(isEnableStop, minRerolls, maxRerolls, p, token);
			});

			if (stopWatch != null)
			{
				stopWatch.Stop();
			}

			token.ThrowIfCancellationRequested();


			// テストモード
			if (isTest)
			{
				// 結果が一つかつ目的のseedだったら成功
				if (searcher.Result.Count == 1 && searcher.Result[0] == testSeed)
				{
					MessageBox.Show($"{Messages.Instance.SystemMessage["GpuCheckSuccessed"]} {stopWatch.ElapsedMilliseconds}[ms]");
				}
				else
				{
					// エラー
					CreateErrorDialog(Messages.Instance.ErrorMessage["GpuCheckFailed"]);
				}
				return;
			}

			if (isShowResultTime)
			{
				MessageBox.Show($"{stopWatch.ElapsedMilliseconds}[ms]");
			}

			// 結果が見つからなかったらエラー
			if (searcher.Result.Count == 0)
			{
				// エラー
				CreateErrorDialog(Messages.Instance.ErrorMessage["NotFound"]);
				return;
			}
			else
			{
				if (searcher.Result.Count > 1)
				{
					using (StreamWriter sw = new StreamWriter("seeds.txt"))
					{
						foreach (var t in searcher.Result)
						{
							sw.WriteLine($"{t:X}");
						}
					}

					MessageBox.Show(Messages.Instance.SystemMessage["FindManySeeds"], Messages.Instance.SystemMessage["ResultDialogTitle"], MessageBoxButtons.OK, MessageBoxIcon.Information);
				}

				f_TextBoxResultSeed.Text = $"{searcher.Result[0]:X}";
				f_TabControlMain.SelectedIndex = 2;

				// 見つかったらリスト出力
				await ListGenerate(token);
			}
		}

		private async void f_ButtonListGenerate_Click(object sender, EventArgs e)
		{
			await RunOperation(ListGenerate);
		}

		async Task ListGenerate(CancellationToken token)
		{
			// パラメータを取得
			UInt64 denSeed = 0;
			try
			{
				denSeed = UInt64.Parse(f_TextBoxResultSeed.Text, System.Globalization.NumberStyles.AllowHexSpecifier);
			}
			catch (Exception)
			{
				// エラー
				CreateErrorDialog(Messages.Instance.ErrorMessage["DenSeedFormat"]);
				return;
			}

			if (!int.TryParse(f_TextBoxMaxFrame.Text, out int maxFrameCount) || maxFrameCount < 0)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["MaxFrameFormat"]);
				return;
			}

			// 設定を保存
			m_Preferences.ListMaxFrame = maxFrameCount;

			var pokemon = f_ComboBoxPokemon_List.SelectedItem as RaidData.Pokemon;

			if (pokemon == null)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["InvalidPokemon"]);
				return;
			}
			bool isShinyCheck = f_CheckBoxListShiny.Checked;

			bool isShowSeed = f_CheckBoxShowSeed.Checked;
			bool isShowEc = f_CheckBoxShowEC.Checked;
			bool isShowAbilityName = f_CheckBoxShowAbilityName.Checked;

			ListGenerator listGenerator = new ListGenerator(denSeed, maxFrameCount, pokemon, isShinyCheck, isShowSeed, isShowEc, isShowAbilityName);
			await Task.Run(() => listGenerator.Generate(token), token);
		}

#region 言語設定変更
        private void f_MenuItemLanguageJp_Click(object sender, EventArgs e)
		{
			if (!f_MenuItemLanguageJp.Checked)
			{
				ChangeLanguage(false, Language.Japanese);
			}
		}

		private void f_MenuItemLanguageEn_Click(object sender, EventArgs e)
		{
			if (!f_MenuItemLanguageEn.Checked)
			{
				ChangeLanguage(false, Language.English);
			}
		}

		private void f_MenuItemLanguageZh_Click(object sender, EventArgs e)
		{
			if (!f_MenuItemLanguageZh.Checked)
			{
				ChangeLanguage(false, Language.ChineseZh);
			}
		}

		private void f_MenuItemLanguageZh_TW_Click(object sender, EventArgs e)
		{
			if (!f_MenuItemLanguageZh_TW.Checked)
			{
				ChangeLanguage(false, Language.ChineseZh_TW);
			}
		}
		void ChangeLanguage(bool isFirst, Language language)
		{
			var previous = Messages.Instance;
			// 言語のロード
			if (!isFirst && !Messages.Initialize(language))
			{
				CreateErrorDialog("言語ファイルの読み込みに失敗しました。\n----------\n" + Messages.ErrorText);
				return;
			}

			// コンボボックスは一旦値を退避してセット
			int modeIndex = 0;
			int[] nature = new int[6];
            int[] characteristic = new int[6];
			int[] pokemon = new int[7];
			int[] abilityIndex = new int[6];
			int denIndex = -1;
			int versionIndex = m_Preferences.GameVersion;
			int rarityIndex = 0;

			if (!isFirst)
            {
				modeIndex = f_ComboBoxModeSelector_35.SelectedIndex;

				for (int i = 0; i < 6; ++i)
				{
					pokemon[i] = m_PokemonInfo[i].ComboBoxName.SelectedIndex;
					nature[i] = previous.Nature[m_PokemonInfo[i].ComboBoxNature.Text];
					characteristic[i] = previous.Characteristic[m_PokemonInfo[i].ComboBoxCharacteristic.Text];
					abilityIndex[i] = m_PokemonInfo[i].ComboBoxAbility.SelectedIndex;

					m_PokemonInfo[i].ComboBoxName.Items.Clear();
					m_PokemonInfo[i].ComboBoxNature.Items.Clear();
					m_PokemonInfo[i].ComboBoxCharacteristic.Items.Clear();
					m_PokemonInfo[i].ComboBoxAbility.Items.Clear();
				}
				pokemon[6] = f_ComboBoxPokemon_List.SelectedIndex;
				f_ComboBoxModeSelector_35.Items.Clear();

				denIndex = previous.Den[f_ComboBoxDenName.Text];
				f_ComboBoxDenName.Items.Clear();

				versionIndex = f_ComboBoxGameVersion.SelectedIndex;
				f_ComboBoxGameVersion.Items.Clear();

				rarityIndex = f_ComboBoxRarity.SelectedIndex;
				f_ComboBoxRarity.Items.Clear();
			}

			// 設定変更
			m_Preferences.Language = language;

			// メニューアイテムのチェック
			switch (language)
			{
				case Language.Japanese:
					f_MenuItemLanguageJp.Checked = true;
					f_MenuItemLanguageEn.Checked = false;
					f_MenuItemLanguageZh.Checked = false;
					f_MenuItemLanguageZh_TW.Checked = false;
					break;

				case Language.English:
					f_MenuItemLanguageJp.Checked = false;
					f_MenuItemLanguageEn.Checked = true;
					f_MenuItemLanguageZh.Checked = false;
					f_MenuItemLanguageZh_TW.Checked = false;
					break;

				case Language.ChineseZh:
					f_MenuItemLanguageJp.Checked = false;
					f_MenuItemLanguageEn.Checked = false;
					f_MenuItemLanguageZh.Checked = true;
					f_MenuItemLanguageZh_TW.Checked = false;
					break;

				case Language.ChineseZh_TW:
					f_MenuItemLanguageJp.Checked = false;
					f_MenuItemLanguageEn.Checked = false;
					f_MenuItemLanguageZh.Checked = false;
					f_MenuItemLanguageZh_TW.Checked = true;
					break;	
			}

			// コントロールにメッセージを適用
			f_StripMenuItemLanguage.Text = Messages.Instance.SystemLabel["Language"];
			m_MenuItemEventUpdate.Text = Messages.Instance.SystemLabel["UpdateEventDen"];
			RefreshEventRaidData();
			f_StripMenuItemEventRaid.Text = Messages.Instance.SystemLabel["EventDen"];
			f_StripMenuItemGpuSetting.Text = Messages.Instance.SystemLabel["GpuSettings"];
			f_MenuItemUseGpu.Text = Messages.Instance.SystemLabel["UseGpu"];
			f_MenuItemThreadCount.Text = Messages.Instance.SystemLabel["ThreadSetting"];
			f_MenuItemGpuTest.Text = Messages.Instance.SystemLabel["GpuCheck"];

			foreach (var pair in m_MultiLanguageControls)
			{
				string str = Messages.Instance.SystemLabel[pair.Key];
				foreach (var control in pair.Value)
				{
					control.Text = str;
				}
			}

#region パラメータラベル
			// パラメータラベル
			f_LabelStatus0_1.Text = Messages.Instance.Status[0];
			f_LabelStatus1_1.Text = Messages.Instance.Status[1];
			f_LabelStatus2_1.Text = Messages.Instance.Status[2];
			f_LabelStatus3_1.Text = Messages.Instance.Status[3];
			f_LabelStatus4_1.Text = Messages.Instance.Status[4];
			f_LabelStatus5_1.Text = Messages.Instance.Status[5];
			f_LabelStatus0_2.Text = Messages.Instance.Status[0];
			f_LabelStatus1_2.Text = Messages.Instance.Status[1];
			f_LabelStatus2_2.Text = Messages.Instance.Status[2];
			f_LabelStatus3_2.Text = Messages.Instance.Status[3];
			f_LabelStatus4_2.Text = Messages.Instance.Status[4];
			f_LabelStatus5_2.Text = Messages.Instance.Status[5];
			f_LabelStatus0_3.Text = Messages.Instance.Status[0];
			f_LabelStatus1_3.Text = Messages.Instance.Status[1];
			f_LabelStatus2_3.Text = Messages.Instance.Status[2];
			f_LabelStatus3_3.Text = Messages.Instance.Status[3];
			f_LabelStatus4_3.Text = Messages.Instance.Status[4];
			f_LabelStatus5_3.Text = Messages.Instance.Status[5];
			f_LabelStatus0_351.Text = Messages.Instance.Status[0];
			f_LabelStatus1_351.Text = Messages.Instance.Status[1];
			f_LabelStatus2_351.Text = Messages.Instance.Status[2];
			f_LabelStatus3_351.Text = Messages.Instance.Status[3];
			f_LabelStatus4_351.Text = Messages.Instance.Status[4];
			f_LabelStatus5_351.Text = Messages.Instance.Status[5];
			f_LabelStatus0_352.Text = Messages.Instance.Status[0];
			f_LabelStatus1_352.Text = Messages.Instance.Status[1];
			f_LabelStatus2_352.Text = Messages.Instance.Status[2];
			f_LabelStatus3_352.Text = Messages.Instance.Status[3];
			f_LabelStatus4_352.Text = Messages.Instance.Status[4];
			f_LabelStatus5_352.Text = Messages.Instance.Status[5];
			f_LabelStatus0_353.Text = Messages.Instance.Status[0];
			f_LabelStatus1_353.Text = Messages.Instance.Status[1];
			f_LabelStatus2_353.Text = Messages.Instance.Status[2];
			f_LabelStatus3_353.Text = Messages.Instance.Status[3];
			f_LabelStatus4_353.Text = Messages.Instance.Status[4];
			f_LabelStatus5_353.Text = Messages.Instance.Status[5];
			f_LabelStatus20_1.Text = Messages.Instance.Status[0];
			f_LabelStatus21_1.Text = Messages.Instance.Status[1];
			f_LabelStatus22_1.Text = Messages.Instance.Status[2];
			f_LabelStatus23_1.Text = Messages.Instance.Status[3];
			f_LabelStatus24_1.Text = Messages.Instance.Status[4];
			f_LabelStatus25_1.Text = Messages.Instance.Status[5];
			f_LabelStatus20_2.Text = Messages.Instance.Status[0];
			f_LabelStatus21_2.Text = Messages.Instance.Status[1];
			f_LabelStatus22_2.Text = Messages.Instance.Status[2];
			f_LabelStatus23_2.Text = Messages.Instance.Status[3];
			f_LabelStatus24_2.Text = Messages.Instance.Status[4];
			f_LabelStatus25_2.Text = Messages.Instance.Status[5];
			f_LabelStatus20_3.Text = Messages.Instance.Status[0];
			f_LabelStatus21_3.Text = Messages.Instance.Status[1];
			f_LabelStatus22_3.Text = Messages.Instance.Status[2];
			f_LabelStatus23_3.Text = Messages.Instance.Status[3];
			f_LabelStatus24_3.Text = Messages.Instance.Status[4];
			f_LabelStatus25_3.Text = Messages.Instance.Status[5];
			f_LabelStatus20_351.Text = Messages.Instance.Status[0];
			f_LabelStatus21_351.Text = Messages.Instance.Status[1];
			f_LabelStatus22_351.Text = Messages.Instance.Status[2];
			f_LabelStatus23_351.Text = Messages.Instance.Status[3];
			f_LabelStatus24_351.Text = Messages.Instance.Status[4];
			f_LabelStatus25_351.Text = Messages.Instance.Status[5];
			f_LabelStatus20_352.Text = Messages.Instance.Status[0];
			f_LabelStatus21_352.Text = Messages.Instance.Status[1];
			f_LabelStatus22_352.Text = Messages.Instance.Status[2];
			f_LabelStatus23_352.Text = Messages.Instance.Status[3];
			f_LabelStatus24_352.Text = Messages.Instance.Status[4];
			f_LabelStatus25_352.Text = Messages.Instance.Status[5];
			f_LabelStatus20_353.Text = Messages.Instance.Status[0];
			f_LabelStatus21_353.Text = Messages.Instance.Status[1];
			f_LabelStatus22_353.Text = Messages.Instance.Status[2];
			f_LabelStatus23_353.Text = Messages.Instance.Status[3];
			f_LabelStatus24_353.Text = Messages.Instance.Status[4];
			f_LabelStatus25_353.Text = Messages.Instance.Status[5];
			f_LabelLevel_1.Text = Messages.Instance.Status[6];
			f_LabelLevel_2.Text = Messages.Instance.Status[6];
			f_LabelLevel_3.Text = Messages.Instance.Status[6];
			f_LabelLevel_351.Text = Messages.Instance.Status[6];
            f_LabelLevel_352.Text = Messages.Instance.Status[6];
            f_LabelLevel_353.Text = Messages.Instance.Status[6];
			f_ButtonIvsCalc_1.Text = Messages.Instance.SystemLabel["CalculateIVs"];
			f_ButtonIvsCalc_2.Text = Messages.Instance.SystemLabel["CalculateIVs"];
			f_ButtonIvsCalc_3.Text = Messages.Instance.SystemLabel["CalculateIVs"];
			f_ButtonIvsCalc_351.Text = Messages.Instance.SystemLabel["CalculateIVs"];
			f_ButtonIvsCalc_352.Text = Messages.Instance.SystemLabel["CalculateIVs"];
			f_ButtonIvsCalc_353.Text = Messages.Instance.SystemLabel["CalculateIVs"];
#endregion

			// コンボボックス再初期化
			InitializeComboBox();

			// 退避していた選択をセット
			{
				foreach (var item in f_ComboBoxDenName.Items)
				{
					if (Messages.Instance.Den[item.ToString()] == denIndex)
					{
						f_ComboBoxDenName.SelectedItem = item;
						break;
					}
				}
				f_ComboBoxGameVersion.SelectedIndex = versionIndex;
				f_ComboBoxRarity.SelectedIndex = rarityIndex;
			}

			if (isFirst)
			{
				f_ComboBoxModeSelector_35.SelectedIndex = Math.Min(modeIndex, f_ComboBoxModeSelector_35.Items.Count - 1);

				for (int a = 0; a < 6; ++a)
				{
					m_PokemonInfo[a].ComboBoxName.SelectedIndex = m_PokemonInfo[a].ComboBoxName.Items.Count > 0 ? 0 : -1;
				}
				f_ComboBoxPokemon_List.SelectedIndex = f_ComboBoxPokemon_List.Items.Count > 0 ? 0 : -1;
			}
			else
			{
				// 言語変更によりキーのみリフレッシュ
				foreach (var encounter in m_EncounterList)
				{
					encounter.RefreshKey();
				}

				RefreshModeComboBox();
				f_ComboBoxModeSelector_35.SelectedIndex = Math.Min(modeIndex, f_ComboBoxModeSelector_35.Items.Count - 1);

				RefreshPokemonComboBox();

				for (int a = 0; a < 6; ++a)
				{
					m_PokemonInfo[a].ComboBoxName.SelectedIndex = Math.Min(pokemon[a], m_PokemonInfo[a].ComboBoxName.Items.Count - 1);
				}
				f_ComboBoxPokemon_List.SelectedIndex = Math.Min(pokemon[6], f_ComboBoxPokemon_List.Items.Count - 1);

				for (int i = 0; i < 6; ++i)
				{
					PokemonFormUtility.SelectNatureComboBox(m_PokemonInfo[i].ComboBoxNature, nature[i]);
					PokemonFormUtility.SelectCharacteristicComboBox(m_PokemonInfo[i].ComboBoxCharacteristic, characteristic[i]);
					m_PokemonInfo[i].ComboBoxAbility.SelectedIndex = Math.Min(abilityIndex[i], m_PokemonInfo[i].ComboBoxAbility.Items.Count - 1);
				}
            }
		}
#endregion

#region 個体値計算ボタン イベント定義
        private void f_ButtonIvsCalc_1_Click(object sender, EventArgs e)
		{
			IvsCalculate(0);
		}

		private void f_ButtonIvsCalc_2_Click(object sender, EventArgs e)
		{
			IvsCalculate(1);
		}

		private void f_ButtonIvsCalc_3_Click(object sender, EventArgs e)
		{
			IvsCalculate(2);
		}

		private void f_ButtonIvsCalc_351_Click(object sender, EventArgs e)
		{
			IvsCalculate(3);
		}

		private void f_ButtonIvsCalc_352_Click(object sender, EventArgs e)
		{
			IvsCalculate(4);
		}

		private void f_ButtonIvsCalc_353_Click(object sender, EventArgs e)
		{
			IvsCalculate(5);
		}
#endregion

		// 個体値計算
		void IvsCalculate(int index)
		{
			var pokemonInfo = m_PokemonInfo[index];
			// 計算に使うポケモン
			RaidData.Pokemon encounterData = pokemonInfo.ComboBoxName.SelectedItem as RaidData.Pokemon;

			if (encounterData == null)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["InvalidPokemon"]);
			}
			else
			{
				string levelText = pokemonInfo.TextBoxLevel.Text;
				try
				{
					int lv = int.Parse(levelText);
					if (lv > 100 || lv < 1)
					{
						CreateErrorDialog(Messages.Instance.ErrorMessage["LevelRange"]);
						return;
					}
					int HP = int.Parse(pokemonInfo.TextBoxStatus[0].Text);
					int Atk = int.Parse(pokemonInfo.TextBoxStatus[1].Text);
					int Def = int.Parse(pokemonInfo.TextBoxStatus[2].Text);
					int SpAtk = int.Parse(pokemonInfo.TextBoxStatus[3].Text);
					int SpDef = int.Parse(pokemonInfo.TextBoxStatus[4].Text);
					int Spd = int.Parse(pokemonInfo.TextBoxStatus[5].Text);

					// 種族値
					List<int> baseValues = new List<int>();
					{
						PersonalInfo personalInfo = PersonalInfoProvider.GetPersonalInfo(encounterData);
						baseValues.Add(personalInfo.HP);
						baseValues.Add(personalInfo.ATK);
						baseValues.Add(personalInfo.DEF);
						baseValues.Add(personalInfo.SPA);
						baseValues.Add(personalInfo.SPD);
						baseValues.Add(personalInfo.SPE);
					}

					int nature = Messages.Instance.Nature[pokemonInfo.ComboBoxNature.Text];
					int characteristic = Messages.Instance.Characteristic[pokemonInfo.ComboBoxCharacteristic.Text];

					var IVs = IVCalculator.getIVs(lv, nature, characteristic, new List<int>() { HP, Atk, Def, SpAtk, SpDef, Spd }, null, baseValues, encounterData.FlawlessIvs);

					bool uncertain = false;

					for (int i = 0; i < 6; ++i)
					{
						if (IVs[i].Count == 1)
						{
							pokemonInfo.TextBoxIvs[i].Text = IVs[i].First().ToString();
						}
						else
						{
							uncertain = true;
							pokemonInfo.TextBoxIvs[i].Text = "";
						}
					}

					if (uncertain)
					{
						MessageBox.Show(Messages.Instance.SystemMessage["FindManyIvs"], Messages.Instance.SystemMessage["ResultDialogTitle"], MessageBoxButtons.OK, MessageBoxIcon.Information);
					}
				}
				catch (Exception ex) when (ex is FormatException || ex is OverflowException)
				{
					CreateErrorDialog(Messages.Instance.ErrorMessage["VFormat"]);
				}
				catch (ArgumentOutOfRangeException)
				{
					CreateErrorDialog(Messages.Instance.ErrorMessage["CouldNotCalculateIVs"]);
				}
				catch (IVCalculator.StatException s)
				{
					CreateErrorDialog(Messages.Instance.ErrorMessage["StatError"] + Messages.Instance.Status[s.Stat]);
				}
			}
		}

		void EnterTextBoxAllSelect(TextBoxBase textBox)
		{
			textBox.SelectAll();
		}

		// ★1～2検索 3匹目有効化
		private void f_CheckBoxThirdEnable_CheckedChanged(object sender, EventArgs e)
		{
			f_GroupBoxPokemon_3.Enabled = f_CheckBoxThirdEnable.Checked;
		}

#region 巣穴選択変更イベント定義
        private void f_ComboBoxDenName_SelectedIndexChanged(object sender, EventArgs e)
		{
			// 選択情報を取得
			if (!Messages.Instance.Den.TryGetValue(f_ComboBoxDenName.Text, out int denIndex)) return;
			if (denIndex != m_CurrentDenIndex)
			{
				m_CurrentDenIndex = denIndex;
				RefreshDen();
			}
		}

		private void f_ComboBoxGameVersion_SelectedIndexChanged(object sender, EventArgs e)
		{
			// 選択情報を取得
			int gameVersion = f_ComboBoxGameVersion.SelectedIndex;
			if (gameVersion >= 0 && gameVersion != m_CurrentGameVersion)
			{
				m_CurrentGameVersion = gameVersion;
				m_Preferences.GameVersion = gameVersion;
				RefreshDen();
			}
		}

		private void f_ComboBoxRarity_SelectedIndexChanged(object sender, EventArgs e)
		{
			// 選択情報を取得
			int rarity = f_ComboBoxRarity.SelectedIndex;
			if (rarity >= 0 && rarity != m_CurrentRarity)
			{
				m_CurrentRarity = rarity;
				RefreshDen();
			}
		}

#endregion

		// 巣穴情報変更
		void RefreshDen()
		{
			if (m_CurrentDenIndex < -1 || m_CurrentGameVersion < 0 || m_CurrentRarity < 0)
			{
				return;
			}
			RaidTemplate[] raidEntries = null;

			// イベントレイド
			if (m_CurrentDenIndex < 0)
			{
				raidEntries = c_RaidData.GetEventRaidEntries(m_Preferences.EventId, m_CurrentGameVersion);
			}
			// 本編レイド
			else
			{
				raidEntries = c_RaidData.GetRaidEntries(m_CurrentDenIndex, m_CurrentGameVersion, m_CurrentRarity);
			}

			if (raidEntries == null)
			{
				return;
			}

			// マップ更新
			if (m_CurrentDenIndex >= 0)
			{
				// 本編レイド
				if (c_RaidData.GetRaidMap(m_CurrentDenIndex) == 0)
				{
					if (m_CurrentMapId != 0)
					{
						DenMap.BackgroundImage = Properties.Resources.map;
						m_CurrentMapId = 0;
					}
					var location = c_RaidData.GetRaidLocation(m_CurrentDenIndex);
					f_PicturePoint.Location = new System.Drawing.Point(location.X - 5, location.Y - 5);
					f_PicturePoint.Visible = true;
				}
				// DLCレイド
				else
				{
					int mapId = c_RaidData.GetRaidMap(m_CurrentDenIndex);
					if (m_CurrentMapId != mapId)
					{
						DenMap.BackgroundImage = null;
						if (mapId == 1)
						{
							DenMap.BackgroundImage = Properties.Resources.map2_1;
						}
						else if (mapId == 2)
						{
							DenMap.BackgroundImage = Properties.Resources.map2_2;
						}
						else if (mapId == 3)
						{
							DenMap.BackgroundImage = Properties.Resources.map2_3;
						}
						else if (mapId == 4)
						{
							DenMap.BackgroundImage = Properties.Resources.map3_1;
						}
						else if (mapId == 5)
						{
							DenMap.BackgroundImage = Properties.Resources.map3_2;
						}
						else if (mapId == 6)
						{
							DenMap.BackgroundImage = Properties.Resources.map3_3;
						}
						m_CurrentMapId = mapId;
					}
					var location = c_RaidData.GetRaidLocation(m_CurrentDenIndex);
					f_PicturePoint.Location = new System.Drawing.Point(location.X - 5, location.Y - 5);
					f_PicturePoint.Visible = true;
				}
			}
			else
			{
				f_PicturePoint.Visible = false;
			}

			// データ構築
			m_EncounterList.Clear();
			HashSet<string> existKey = new HashSet<string>();
			for (int c = 0; c < 5; ++c)
			{
				foreach (var entry in raidEntries)
				{
					if (entry.Probabilities[c] > 0)
					{
						var pokemon = new RaidData.Pokemon(entry, c);
						string key = pokemon.Key;
						// 重複しているキーははじく
						if (!existKey.Contains(key))
						{
							m_EncounterList.Add(pokemon);
							existKey.Add(key);
						}
					}
				}
			}

			// ★3以上かつ2Vがいるかチェック
			bool isEnable2V = false;
			bool isEnable3V = false;
			foreach (var encounter in m_EncounterList)
			{
				if (encounter.FlawlessIvs == 2 && encounter.Rank >= 2)
				{
					isEnable2V = true;
				}
				if (encounter.FlawlessIvs == 3 && encounter.Rank >= 2)
				{
					isEnable3V = true;
				}
			}

			isEnable2V &= m_EncounterList.Any(p => p.Rank >= 2 && (p.FlawlessIvs == 3 || p.FlawlessIvs == 4));
			isEnable3V &= m_EncounterList.Any(p => p.Rank >= 2 && p.FlawlessIvs == 4);

			if (m_is2VEnable == -1 || (m_is2VEnable == 1) != isEnable2V
				|| m_is3VEnable == -1 || (m_is3VEnable == 1) != isEnable3V)
			{
				m_is2VEnable = (isEnable2V ? 1 : 0);
				m_is3VEnable = (isEnable3V ? 1 : 0);
				RefreshModeComboBox();
                f_ComboBoxModeSelector_35.SelectedIndex = f_ComboBoxModeSelector_35.Items.Count > 0 ? 0 : -1;
            }

			RefreshPokemonComboBox();
		}
		void RefreshModeComboBox()
		{
			// モード
			f_ComboBoxModeSelector_35.Items.Clear();
			if (m_is2VEnable == 1)
			{
				f_ComboBoxModeSelector_35.Items.Add(new Star35PanelMode(Star35PanelMode.ModeType.From2V));
			}
			if (m_is3VEnable == 1)
			{
				f_ComboBoxModeSelector_35.Items.Add(new Star35PanelMode(Star35PanelMode.ModeType.From3V));
			}
		}
		void RefreshPokemonComboBox()
		{
			SetCheckResult(-1);
			var mode = Get35Mode();

			// コンボボックスをクリア
			for (int i = 0; i < 6; ++i)
			{
				m_PokemonInfo[i].ComboBoxName.Items.Clear();
			}
			f_ComboBoxPokemon_List.Items.Clear();

			// コンボボックスに反映
			foreach (var encounter in m_EncounterList)
			{
				// 1Vのみ
				if (encounter.FlawlessIvs == 1)
				{
					f_ComboBoxPokemon_1.Items.Add(encounter);
				}
				// ★3まで
				if (encounter.Rank < 3)
				{
					f_ComboBoxPokemon_2.Items.Add(encounter);
					f_ComboBoxPokemon_3.Items.Add(encounter);
				}
				// ★3以上
				if (encounter.Rank >= 2)
				{
					// 2Vモードor3Vモード
					if (mode == Star35PanelMode.ModeType.From2V && encounter.FlawlessIvs == 2)
					{
						f_ComboBoxPokemon_351.Items.Add(encounter);
					}
					else if (mode == Star35PanelMode.ModeType.From3V && encounter.FlawlessIvs == 3)
					{
						f_ComboBoxPokemon_351.Items.Add(encounter);
					}
					// 3V～4V
					if (mode.HasValue && encounter.FlawlessIvs >= (mode == Star35PanelMode.ModeType.From3V ? 4 : 3) && encounter.FlawlessIvs <= 4)
					{
						f_ComboBoxPokemon_352.Items.Add(encounter);
					}
					f_ComboBoxPokemon_353.Items.Add(encounter);
				}
				f_ComboBoxPokemon_List.Items.Add(encounter);
			}

			for (int i = 0; i < 6; ++i)
			{
                if (m_PokemonInfo[i].ComboBoxName.Items.Count > 0)
                {
                    m_PokemonInfo[i].ComboBoxName.SelectedIndex = 0;
                }
            }
			f_ComboBoxPokemon_List.SelectedIndex = f_ComboBoxPokemon_List.Items.Count > 0 ? 0 : -1;
			f_ButtonIvsCheck.Enabled = mode.HasValue;
			f_ButtonEncounterInfo_1.Enabled = f_ComboBoxPokemon_1.Items.Count > 0;
			f_ButtonEncounterInfo_2.Enabled = f_ComboBoxPokemon_2.Items.Count > 0;
			f_ButtonEncounterInfo_3.Enabled = f_ComboBoxPokemon_3.Items.Count > 0;
			f_ButtonEncounterInfo_351.Enabled = f_ComboBoxPokemon_351.Items.Count > 0;
			f_ButtonEncounterInfo_352.Enabled = f_ComboBoxPokemon_352.Items.Count > 0;
			f_ButtonEncounterInfo_353.Enabled = f_ComboBoxPokemon_353.Items.Count > 0;
		}

#region レイド情報ボタン イベント定義
		private void f_ButtonEncounterInfo_1_Click(object sender, EventArgs e)
		{
			ShowEncounterInfo(0);
		}

		private void f_ButtonEncounterInfo_2_Click(object sender, EventArgs e)
		{
			ShowEncounterInfo(1);
		}

		private void f_ButtonEncounterInfo_3_Click(object sender, EventArgs e)
		{
			ShowEncounterInfo(2);
		}

		private void f_ButtonEncounterInfo_351_Click(object sender, EventArgs e)
		{
			ShowEncounterInfo(3);
		}

		private void f_ButtonEncounterInfo_352_Click(object sender, EventArgs e)
		{
			ShowEncounterInfo(4);
		}

		private void f_ButtonEncounterInfo_353_Click(object sender, EventArgs e)
		{
			ShowEncounterInfo(5);
		}
#endregion

		void ShowEncounterInfo(int index)
		{
			RaidData.Pokemon pokemon = m_PokemonInfo[index].ComboBoxName.SelectedItem as RaidData.Pokemon;
			if (pokemon == null)
			{
				CreateErrorDialog(Messages.Instance.ErrorMessage["InvalidPokemon"]);
				return;
			}
			PersonalInfo info = PersonalInfoProvider.GetPersonalInfo(pokemon);
			var abilityList = PKHeX.Core.Util.GetAbilitiesList(Messages.Instance.LangCode);

			// ポケモンの種類
			string str = pokemon.Key;
			str += "\n-----";

			// レイドの情報
			str += $"\n{Messages.Instance.SystemLabel["ListVCount"]} {pokemon.FlawlessIvs}";
			if (pokemon.Ability == 2)
			{
				str += $"\n{Messages.Instance.SystemLabel["HiddenFixed"]}";
			}
			else if (pokemon.Ability == 3)
			{
				str += $"\n{Messages.Instance.SystemLabel["NoHidden"]}";
			}
			else if (pokemon.Ability == 4)
			{
				str += $"\n{Messages.Instance.SystemLabel["HiddenPossible"]}";
			}
			str += "\n-----";

			// ポケモンの情報
			if (info.Genderless)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderNone"]}";
			}
			else if (info.OnlyFemale)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderFemale"]}";
			}
			else if (info.OnlyMale)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderMale"]}";
			}
			else if (pokemon.IsFixedGender)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderFixed"]}";
			}
			else if (info.Gender == 31)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderMF71"]}";
			}
			else if (info.Gender == 63)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderMF31"]}";
			}
			else if (info.Gender == 127)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderMF11"]}";
			}
			else if (info.Gender == 191)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderMF13"]}";
			}
			else if (info.Gender == 225)
			{
				str += $"\n{Messages.Instance.SystemLabel["GenderMF17"]}";
			}
			else
			{
				str += $"\n性別比率: {info.Gender}";
			}
			foreach (int slot in GetAbilitySlots(pokemon))
			{
				int label = slot == 2 ? 3 : slot;
				str += $"\n{Messages.Instance.Ability[label]}: {abilityList[info.Abilities[slot]]}";
			}

			MessageBox.Show(str, Messages.Instance.SystemMessage["EncounterInfoDialogTitle"], MessageBoxButtons.OK, MessageBoxIcon.Information);
		}

		void RefreshEventId()
		{
			foreach (var year in m_EventYearMenus)
			{
				year.Checked = false;
				foreach (ToolStripMenuItem item in year.DropDownItems)
				{
					item.Checked = item.Name == m_Preferences.EventId;
					if (item.Checked) year.Checked = true;
				}
			}
		}

		private void MenuItemEventIdSelect(object sender, EventArgs e)
		{
			m_Preferences.EventId = ((ToolStripMenuItem)sender).Name;
			RefreshEventId();
			if (m_CurrentDenIndex == -1) RefreshDen();
		}

		private async void UpdateEventToolStripMenuItem_Click(object sender, EventArgs e)
		{
			await RunOperation(async token =>
			{
				const string url = "https://raw.githubusercontent.com/rusted-coil/OneStar/master/Data/EventDen.json";
				string path = c_RaidData.EventPath;
				Directory.CreateDirectory(Path.GetDirectoryName(path));
				string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
				try
				{
					using (var client = new HttpClient())
					using (var response = await client.GetAsync(url, token))
					{
						response.EnsureSuccessStatusCode();
						using (var input = await response.Content.ReadAsStreamAsync())
						using (var output = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None, 8192, true))
							await input.CopyToAsync(output, 8192, token);
					}
					token.ThrowIfCancellationRequested();
					InstallEventRaidData(temp);
				}
				finally { File.Delete(temp); }
				MessageBox.Show(Messages.Instance.SystemMessage["UpdateEventDenSuccessed"]);
			});
		}

		internal void InstallEventRaidData(string stagedPath)
		{
			c_RaidData.InstallEventRaidData(stagedPath);
			RefreshEventRaidData();
			if (m_CurrentDenIndex == -1) RefreshDen();
		}

		static string EventYear(string id)
		{
			return id.Length >= 4 && id.Take(4).All(c => c >= '0' && c <= '9') ? id.Substring(0, 4) : null;
		}

		void RefreshEventRaidData()
		{
			foreach (var year in m_EventYearMenus) year.Dispose();
			m_EventYearMenus.Clear();

			var ids = c_RaidData.GetEventRaidIdList();
			var groups = ids.GroupBy(EventYear).OrderByDescending(group => group.Key, StringComparer.Ordinal);
			foreach (var group in groups)
			{
				var year = new ToolStripMenuItem(group.Key ?? Messages.Instance.SystemLabel["OtherEvents"]);
				foreach (string id in group)
				{
					var item = new ToolStripMenuItem(id.Replace("&", "&&"), null, MenuItemEventIdSelect) { Name = id };
					year.DropDownItems.Add(item);
				}
				f_StripMenuItemEventRaid.DropDownItems.Insert(m_EventYearMenus.Count, year);
				m_EventYearMenus.Add(year);
			}
			if (m_EventYearMenus.Count > 0 && !ids.Contains(m_Preferences.EventId))
				m_Preferences.EventId = m_EventYearMenus[0].DropDownItems[0].Name;
			RefreshEventId();
		}

		private async void f_MenuItemGpuTest_Click(object sender, EventArgs e)
		{
			await RunOperation(async token =>
			{
				if (!IsGpuAvailable())
					return;
				var searcher = new SeedSearcher(SeedSearcher.Mode.Cuda35);
				searcher.SetCondition(0, 31, 27, 3, 19, 18, 31, 1, 15, 0, 3, false, 3, 2);
				searcher.SetCondition(1, 31, 9, 31, 31, 15, 31, 1, 18, 0, 2, false, 3, 4);
				searcher.SetCondition(2, 31, 31, 31, 1, 31, 27, 1, 6, 0, 2, true, 4, 4);
				searcher.SetTargetCondition(27, 3, 19, 18, 9, 15);
				searcher.CudaLoopPartition = m_Preferences.GpuLoop + 1;
				await SearchImpl(searcher, 0, 0, token, 0xFA13E146EABEE283ul);
			});
		}

#region GPUスレッド分割数設定
		private void f_MenuItemGpuLoop21_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop21.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 8;
				f_MenuItemGpuLoop21.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop22_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop22.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 7;
				f_MenuItemGpuLoop22.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop23_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop23.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 6;
				f_MenuItemGpuLoop23.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop24_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop24.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 5;
				f_MenuItemGpuLoop24.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop25_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop25.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 4;
				f_MenuItemGpuLoop25.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop26_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop26.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 3;
				f_MenuItemGpuLoop26.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop27_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop27.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 2;
				f_MenuItemGpuLoop27.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop28_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop28.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 1;
				f_MenuItemGpuLoop28.Checked = true;
			}
		}

		private void f_MenuItemGpuLoop29_Click(object sender, EventArgs e)
		{
			if (f_MenuItemGpuLoop29.Checked == false)
			{
				foreach (var menuItem in m_MenuItemGpuLoopList)
				{
					menuItem.Checked = false;
				}
				m_Preferences.GpuLoop = 0;
				f_MenuItemGpuLoop29.Checked = true;
			}
		}
#endregion

		// ポケモン変更
#region ポケモンComboBox イベント定義
		private void f_ComboBoxPokemon_1_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshAbility(0);
		}

		private void f_ComboBoxPokemon_2_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshAbility(1);
		}

		private void f_ComboBoxPokemon_3_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshAbility(2);
		}

		private void f_ComboBoxPokemon_351_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshAbility(3);
		}

		private void f_ComboBoxPokemon_352_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshAbility(4);
		}

		private void f_ComboBoxPokemon_353_SelectedIndexChanged(object sender, EventArgs e)
		{
			RefreshAbility(5);
		}
#endregion

		static IEnumerable<int> GetAbilitySlots(RaidData.Pokemon pokemon)
		{
			return pokemon.Ability < 3 ? new[] { pokemon.Ability } :
				Enumerable.Range(0, pokemon.Ability == 4 ? 3 : 2);
		}

		void RefreshAbility(int index)
		{
			var combo = m_PokemonInfo[index].ComboBoxAbility;
			combo.Items.Clear();
			var pokemon = m_PokemonInfo[index].ComboBoxName.SelectedItem as RaidData.Pokemon;
			if (pokemon == null)
				return;
			var ids = PersonalInfoProvider.GetPersonalInfo(pokemon).Abilities;
			var names = PKHeX.Core.Util.GetAbilitiesList(Messages.Instance.LangCode);
			foreach (var group in GetAbilitySlots(pokemon).GroupBy(slot => ids[slot]))
			{
				int mask = group.Aggregate(0, (bits, slot) => bits | (1 << slot));
				int type = group.Count() == 1 ? group.First() : (8 | mask);
				combo.Items.Add(new PokemonFormUtility.AbilityItem(type, group.Key, names[group.Key]));
			}
			combo.SelectedIndex = 0;
		}

		private void f_MenuItemUseGpu_Click(object sender, EventArgs e)
		{
			bool current = f_MenuItemUseGpu.Checked;
			if (current == false)
			{
				// オンにする場合は使用可能チェック
				if (!IsGpuAvailable())
				{
					return;
				}
			}
			m_Preferences.IsUseGpu = !current;
			f_MenuItemUseGpu.Checked = !current;
		}

		private void f_CheckBoxShowResultTime_CheckedChanged(object sender, EventArgs e)
		{
			bool current = f_CheckBoxShowResultTime.Checked;
			if (m_Preferences.SearchShowDuration != current)
			{
				m_Preferences.SearchShowDuration = current;
			}
		}
		private void f_CheckBoxStop_CheckedChanged(object sender, EventArgs e)
		{
			bool current = f_CheckBoxStop.Checked;
			if (m_Preferences.SearchStop != current)
			{
				m_Preferences.SearchStop = current;
			}
		}

		private void f_CheckBoxListShiny_CheckedChanged(object sender, EventArgs e)
		{
			bool current = f_CheckBoxListShiny.Checked;
			if (m_Preferences.ListOnlyShiny != current)
			{
				m_Preferences.ListOnlyShiny = current;
			}
		}

		private void f_CheckBoxShowSeed_CheckedChanged(object sender, EventArgs e)
		{
			bool current = f_CheckBoxShowSeed.Checked;
			if (m_Preferences.ListShowSeed != current)
			{
				m_Preferences.ListShowSeed = current;
			}
		}

		private void f_CheckBoxShowEC_CheckedChanged(object sender, EventArgs e)
		{
			bool current = f_CheckBoxShowEC.Checked;
			if (m_Preferences.ListShowEC != current)
			{
				m_Preferences.ListShowEC = current;
			}
		}

		private void f_CheckBoxShowAbilityName_CheckedChanged(object sender, EventArgs e)
		{
			bool current = f_CheckBoxShowAbilityName.Checked;
			if (m_Preferences.ListShowAbilityName != current)
			{
				m_Preferences.ListShowAbilityName = current;
			}
		}

	}
}
