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
                File.WriteAllText(Path.Combine(profile, "EventDen.json"),
                    "{\"EventList\":{\"test_Sw\":{\"Entries\":[" +
                    string.Join(",", Raid(1, 0), Raid(0, 1), Raid(2, 2), Raid(3, 3)) + "]}}}");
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
                }
            }
            finally
            {
                File.Delete(Path.Combine(profile, "config.json"));
                File.Delete(Path.Combine(profile, "EventDen.json"));
                Directory.Delete(profile);
            }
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
    }
}
