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
                // One Sword-only Gastly slot gives Shield an entirely empty encounter list.
                File.WriteAllText(Path.Combine(profile, "EventDen.json"),
                    "{\"EventList\":{\"test_Sw\":{\"Entries\":[{\"Species\":92,\"FlawlessIvs\":1," +
                    "\"Ability\":4,\"Probabilities\":[100,0,0,0,0],\"MinRank\":0,\"MaxRank\":0," +
                    "\"AltForm\":0,\"Gender\":0,\"ShinyType\":0,\"Gigantamax\":false}]}}}");
                File.WriteAllText(Path.Combine(profile, "config.json"), "{}");
                using (var form = new MainForm(profile, message => { throw new InvalidOperationException(message); }))
                {
                    if (!form.IsInitialized) throw new InvalidOperationException("Form did not initialize.");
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

                    version.SelectedIndex = 1;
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
