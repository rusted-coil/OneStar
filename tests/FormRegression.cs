using System;
using System.IO;
using System.Linq;
using System.Windows.Forms;

namespace OneStar.Tests
{
    internal static class FormRegression
    {
        internal static void Run()
        {
            string profile = Path.Combine(Path.GetTempPath(), "OneStar-form-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(profile);
            try
            {
                // Sword has a 2V-to-3V path only. Shield has an entirely empty encounter list.
                string customEvent = EventTable("test_Sw", Raid(1, 0), Raid(0, 1), Raid(2, 2), Raid(3, 3));
                File.WriteAllText(Path.Combine(profile, "EventDen.json"), EventData(customEvent));
                File.WriteAllText(Path.Combine(profile, "config.json"), "{}");
                string expectedError = null;
                using (var form = new MainForm(profile, message =>
                {
                    if (message != expectedError) throw new InvalidOperationException(message);
                    expectedError = null;
                }))
                {
                    if (!form.IsInitialized) throw new InvalidOperationException("Form did not initialize.");
                    var executable = System.Diagnostics.FileVersionInfo.GetVersionInfo(typeof(MainForm).Assembly.Location);
                    if (form.Text != "1-Star Seed Search " + executable.ProductVersion)
                        throw new InvalidOperationException("The window title and OneStar.exe product version differ.");
                    var den = Find<ComboBox>(form, "f_ComboBoxDenName");
                    var version = Find<ComboBox>(form, "f_ComboBoxGameVersion");
                    var rarity = Find<ComboBox>(form, "f_ComboBoxRarity");
                    var mode = Find<ComboBox>(form, "f_ComboBoxModeSelector_35");
                    var list = Find<ComboBox>(form, "f_ComboBoxPokemon_List");
                    var info = Find<Button>(form, "f_ButtonEncounterInfo_351");
                    var menu = Find<MenuStrip>(form, "menuStrip1");
                    var ability = Find<ComboBox>(form, "f_ComboBoxAbility_1");
                    var languages = new[] { "En", "Zh", "Zh_TW", "Jp" };

                    version.SelectedIndex = 0;
                    den.SelectedItem = Messages.Instance.Den.Single(pair => pair.Value == -1).Key;
                    CheckEventMenu(form, menu, list, profile, customEvent);
                    var item = ability.SelectedItem as PokemonFormUtility.AbilityItem;
                    if (ability.Items.Count != 1 || item?.Type != 15)
                        throw new InvalidOperationException("Gastly's ability must accept all three slots.");
                    var check = Find<Button>(form, "f_ButtonIvsCheck");
                    var label = Find<Label>(form, "f_LabelCheckResult");
                    FillIvs(form, "351", 31, 27, 3, 19, 18, 31);
                    CheckIvs(check);
                    if (label.Text != Messages.Instance.CheckIvsResult[0])
                        throw new InvalidOperationException("Recommended a 4V raid that cannot occur in this den.");
                    FillIvs(form, "351", 31, 7, 7, 4, 4, 31);
                    if (label.Text != "-") throw new InvalidOperationException("Outdated IV check after an edit.");
                    CheckIvs(check);
                    if (label.Text != Messages.Instance.CheckIvsResult[1])
                        throw new InvalidOperationException("The available 3V raid is missing.");

                    // Seed 1 at 2V/3V. An extra natural 31 in the first observation is identifiable.
                    FillIvs(form, "351", 31, 4, 15, 1, 31, 31);
                    CheckIvs(check);
                    if (label.Text != Messages.Instance.CheckIvsResult[4])
                        throw new InvalidOperationException("Additional perfect IV must prompt for the second raid.");
                    FillIvs(form, "352", 21, 31, 0, 21, 31, 31);
                    FillIvs(form, "353", 31, 31, 8, 14, 15, 27);
                    SetTraits(form, "351", 21, 3);
                    SetTraits(form, "352", 3, 3);
                    SetTraits(form, "353", 15, 0);
                    var highStar = form.ReadSearchConditions(true);
                    highStar.CalculateWindow(false, 3, 3, null, System.Threading.CancellationToken.None, 0x1607C7EB, 0x1607C7EC);
                    if (!highStar.Result.SequenceEqual(new[] { unchecked(1UL - 3 * 0x82A2B175229D6A5BUL) }))
                        throw new InvalidOperationException("Lost 2V/3V seed from the form.");

                    // Seed 0 with an extra 31 on the first day and a highest IV of 26 on the second.
                    var second = Find<ComboBox>(form, "f_ComboBoxPokemon_2");
                    second.SelectedItem = second.Items.Cast<RaidData.Pokemon>().Single(p => p.FlawlessIvs == 0);
                    Find<CheckBox>(form, "f_CheckBoxThirdEnable").Checked = false;
                    FillIvs(form, "1", 10, 4, 31, 25, 5, 31);
                    FillIvs(form, "2", 0, 26, 16, 6, 10, 3);
                    SetTraits(form, "1", 15, 2);
                    SetTraits(form, "2", 18, 1);
                    var lowStar = form.ReadSearchConditions(false);
                    lowStar.CalculateWindow(false, 2, 2, null, System.Threading.CancellationToken.None, 0xEC5842F, 0xEC58430);
                    if (!lowStar.Result.SequenceEqual(new[] { 0UL })) throw new InvalidOperationException("Lost seed 0 from the form.");
                    foreach (int invalidAttack in new[] { 25, 11 })
                    {
                        expectedError = Messages.Instance.ErrorMessage["CharacteristicMismatchZero"];
                        Find<TextBox>(form, "f_TextBoxIv1_2").Text = invalidAttack.ToString();
                        if (form.ReadSearchConditions(false) != null || expectedError != null)
                            throw new InvalidOperationException("Accepted impossible characteristic on a 0V encounter.");
                    }

                    version.SelectedIndex = 1;
                    if (label.Text != "-") throw new InvalidOperationException("Outdated IV check after a den change.");
                    foreach (var language in languages)
                    {
                        SwitchLanguage(menu, language);
                        if (list.Items.Count != 0 || mode.Items.Count != 0 || info.Enabled ||
                            Messages.Instance.Den[den.Text] != -1 || version.SelectedIndex != 1)
                            throw new InvalidOperationException("Empty event changed on switching to " + language);
                    }

                    den.SelectedItem = Messages.Instance.Den.Single(pair => pair.Value == 204).Key;
                    rarity.SelectedIndex = 1;
                    foreach (int game in new[] { 0, 1 })
                    {
                        version.SelectedIndex = game;
                        foreach (var language in languages)
                        {
                            SwitchLanguage(menu, language);
                            if (list.Items.Count == 0 || mode.SelectedIndex != -1 || mode.Items.Count != 0 ||
                                info.Enabled || Messages.Instance.Den[den.Text] != 204 || version.SelectedIndex != game)
                                throw new InvalidOperationException("Unsupported first raid became selectable in " + language);
                        }
                    }
                    CheckStartupWindow(form);
                }
            }
            finally
            {
                File.Delete(Path.Combine(profile, "config.json"));
                File.Delete(Path.Combine(profile, "EventDen.json"));
                Directory.Delete(profile);
            }
        }

        private static string EventTable(string id, params string[] entries) =>
            "\"" + id + "\":{\"Entries\":[" + string.Join(",", entries) + "]}";

        private static string EventData(params string[] tables) =>
            "{\"EventList\":{" + string.Join(",", tables) + "}}";

        private static void CheckEventMenu(MainForm form, MenuStrip menu, ComboBox encounters, string profile, string customEvent)
        {
            var root = (ToolStripMenuItem)menu.Items.Find("f_StripMenuItemEventRaid", true).Single();
            var sharedDates = new[] { "20211217_Sw", "20211119_Sh", "20211217_Sh" }
                .Select(id => EventTable(id, Raid(1, 0))).ToArray();
            string staged = Path.Combine(profile, "updated.json");
            try
            {
                File.WriteAllText(staged, EventData(sharedDates.Concat(new[] { customEvent, EventTable("20200101_Sh", Raid(1, 0)) }).ToArray()));
                form.InstallEventRaidData(staged);
                var other = Messages.Instance.SystemLabel["OtherEvents"];
                var labels = root.DropDownItems.Cast<ToolStripItem>().Select(item => item.Text);
                if (!labels.SequenceEqual(new[] { "2021", "2020", other, "", Messages.Instance.SystemLabel["UpdateEventDen"] }))
                    throw new InvalidOperationException("Event years or update command are out of order.");
                var dates = ((ToolStripMenuItem)root.DropDownItems[0]).DropDownItems.Cast<ToolStripMenuItem>();
                if (!dates.Select(item => item.Text).SequenceEqual(new[] { "20211217", "20211119" }))
                    throw new InvalidOperationException("Event dates were duplicated or are out of order.");
                CheckSelectedEvent(root, "test");

                root.DropDownItems.Find("20200101", true).Single().PerformClick();
                CheckSelectedEvent(root, "20200101");
                var saved = new Preferences(profile);
                if (!saved.Deserialize() || saved.EventId != "20200101" || encounters.Items.Count != 0)
                    throw new InvalidOperationException("Selecting a nested event did not update the saved ID and encounter list.");
                SwitchLanguage(menu, "En");
                CheckSelectedEvent(root, "20200101");
                if (root.DropDownItems[2].Text != Messages.Instance.SystemLabel["OtherEvents"])
                    throw new InvalidOperationException("The undated event group did not change language.");

                File.WriteAllText(staged, EventData(sharedDates.Concat(new[] { customEvent }).ToArray()));
                form.InstallEventRaidData(staged);
                CheckSelectedEvent(root, "20211217");
                if (encounters.Items.Count != 1) throw new InvalidOperationException("Removed event was not replaced by the latest date.");
                File.WriteAllText(staged, EventData(customEvent));
                form.InstallEventRaidData(staged);
                SwitchLanguage(menu, "Jp");
                CheckSelectedEvent(root, "test");
            }
            finally { File.Delete(staged); }
        }

        private static void CheckSelectedEvent(ToolStripMenuItem root, string id)
        {
            var years = root.DropDownItems.OfType<ToolStripMenuItem>().Where(year => year.HasDropDownItems);
            var selected = years.SelectMany(year => year.DropDownItems.Cast<ToolStripMenuItem>()).Single(item => item.Checked);
            if (selected.Name != id || !years.Single(year => year.Checked).DropDownItems.Contains(selected))
                throw new InvalidOperationException("The selected event and year do not agree.");
        }

        private static string Raid(int fixedCount, int rank)
        {
            var probabilities = new int[5];
            probabilities[rank] = 100;
            return $"{{\"Species\":92,\"FlawlessIvs\":{fixedCount},\"Ability\":4,\"Probabilities\":[{string.Join(",", probabilities)}]," +
                $"\"MinRank\":{rank},\"MaxRank\":{rank},\"AltForm\":0,\"Gender\":0,\"ShinyType\":0,\"Gigantamax\":false}}";
        }

        private static void FillIvs(Form form, string panel, params int[] ivs)
        {
            for (int stat = 0; stat < ivs.Length; stat++)
                Find<TextBox>(form, $"f_TextBoxIv{stat}_{panel}").Text = ivs[stat].ToString();
        }

        private static void SetTraits(Form form, string panel, int nature, int characteristic)
        {
            PokemonFormUtility.SelectNatureComboBox(Find<ComboBox>(form, "f_ComboBoxNature_" + panel), nature);
            PokemonFormUtility.SelectCharacteristicComboBox(Find<ComboBox>(form, "f_ComboBoxCharacteristic_" + panel), characteristic);
        }

        private static void CheckIvs(Button button)
        {
            // Raise the actual click while keeping the test window hidden.
            typeof(Button).GetMethod("OnClick", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
                .Invoke(button, new object[] { EventArgs.Empty });
        }

        private static void SwitchLanguage(MenuStrip menu, string language)
        {
            var previous = Messages.Instance;
            var item = (ToolStripMenuItem)menu.Items.Find("f_MenuItemLanguage" + language, true).Single();
            item.PerformClick();
            if (!item.Checked || ReferenceEquals(Messages.Instance, previous))
                throw new InvalidOperationException("Language menu did not apply " + language);
        }

        private static T Find<T>(Form form, string name) where T : Control =>
            (T)form.Controls.Find(name, true).Single();

        private static void CheckStartupWindow(MainForm form)
        {
            if (form.MainMenuStrip.Items.Find("f_StripMenuItemWindowSize", true).Length != 0)
                throw new InvalidOperationException("The window size menu is still visible.");

            // WinForms updates child bounds on native scrolling only after the form has been shown.
            form.Opacity = 0;
            form.ShowInTaskbar = false;
            form.Show();
            var search = Find<Button>(form, "f_ButtonStartSearch");
            var normal = form.Bounds;
            form.FitToWorkingArea(normal);
            if (form.Bounds != normal) throw new InvalidOperationException("The standard window size changed on an exact fit.");
            var tall = new System.Drawing.Rectangle(normal.Left, normal.Top, normal.Width - 50, normal.Height + 50);
            form.FitToWorkingArea(tall);
            if (form.Size != normal.Size) throw new InvalidOperationException("A tall monitor changed the standard size.");

            // Model a shorter monitor to the left of the primary one, with a taskbar at the top.
            var area = new System.Drawing.Rectangle(-normal.Width - 100, 40,
                normal.Width + SystemInformation.VerticalScrollBarWidth, normal.Height * 2 / 3);
            form.FitToWorkingArea(area);
            if (!area.Contains(form.Bounds) || form.Top != area.Top || form.Height != area.Height || !form.VerticalScroll.Visible)
                throw new InvalidOperationException("The window did not fit the shorter working area.");
            form.ScrollControlIntoView(search);
            if (!form.ClientRectangle.Contains(search.Bounds))
                throw new InvalidOperationException("The search button could not be reached by scrolling.");
        }
    }
}
