using System.Collections.Generic;
using System.Linq;
using System.Windows.Forms;
using OneStarCalculator;

namespace OneStar
{
	class PokemonFormUtility
	{
		// 特性コンボボックスアイテムクラス
		public class AbilityItem
		{
			public int Type { get; private set; }
			public int Id { get; private set; }
			public string Name { get; private set; }

			public override string ToString() { return Name; }

			public AbilityItem(int type, int id, string name)
			{
				Type = type;
				Id = id;
				Name = name;
			}
		}

		// 4日目の2つの観測が共有する、連続した下位5ビットを取り出す。
		public static bool TryBuildTarget(int[] first, int firstFixed, int secondFixed, int[] second, out int[] target)
		{
			target = null;
			if (first == null || first.Length != 6 || (firstFixed != 2 && firstFixed != 3)
				|| secondFixed <= firstFixed || secondFixed > 4 || (second != null && second.Length != 6))
				return false;

			if (first.Any(iv => iv < 0 || iv > 31) || (second != null &&
				(second.Any(iv => iv < 0 || iv > 31) || second.Count(iv => iv == 31) < secondFixed)))
				return false;

			// 自然発生の31もある。同日の2匹で共通する31だけが最初の保証位置になり得る。
			int possibleSlots = 0;
			for (int stat = 0; stat < 6; ++stat)
			{
				if (first[stat] == 31 && (second == null || second[stat] == 31))
					possibleSlots |= 1 << stat;
			}
			for (int mask = possibleSlots; mask != 0; mask = (mask - 1) & possibleSlots)
			{
				var firstRolls = new List<int>(6);
				for (int stat = 0; stat < 6; ++stat)
					if ((mask & (1 << stat)) == 0) firstRolls.Add(first[stat]);
				if (firstRolls.Count != 6 - firstFixed) continue;

				var result = ExtendRolls(mask, firstRolls, firstFixed, secondFixed, second, out int[] candidate);
				if (second == null)
				{
					if (result == TargetResult.Complete) return true;
					continue;
				}
				if (result == TargetResult.Mismatch) continue;
				// 観測と矛盾しないすべての仮説が同じ連続値を確定できる必要がある。
				if (result == TargetResult.Incomplete || (target != null && !target.SequenceEqual(candidate)))
				{
					target = null;
					return false;
				}
				target = candidate;
			}
			return target != null;
		}

		private enum TargetResult { Mismatch, Incomplete, Complete }

		private static TargetResult ExtendRolls(int mask, List<int> firstRolls, int fixedCount, int secondFixed,
			int[] second, out int[] target)
		{
			target = null;
			int needed = 8 - fixedCount;
			int used = 0;
			while (fixedCount < secondFixed && used < firstRolls.Count)
			{
				int slot = firstRolls[used++] & 7;
				if (slot >= 6 || (mask & (1 << slot)) != 0) continue;
				if (second != null && second[slot] != 31) return TargetResult.Mismatch;
				mask |= 1 << slot;
				++fixedCount;
			}
			if (fixedCount < secondFixed) return TargetResult.Incomplete;
			bool complete = used + 6 - secondFixed >= needed;
			if (second == null) return complete ? TargetResult.Complete : TargetResult.Incomplete;

			var rolls = new List<int>(firstRolls.GetRange(0, used));
			for (int stat = 0; stat < 6; ++stat)
			{
				if ((mask & (1 << stat)) != 0) continue;
				int iv = second[stat];
				if (rolls.Count < firstRolls.Count && iv != firstRolls[rolls.Count])
					return TargetResult.Mismatch;
				rolls.Add(iv);
			}
			if (!complete) return TargetResult.Incomplete;
			target = rolls.GetRange(0, needed).ToArray();
			return TargetResult.Complete;
		}

		// 性格リストをコンボボックスにセット
		public static void SetNatureComboBox(ComboBox comboBox)
		{
			foreach (var key in Messages.Instance.Nature.Keys)
			{
				comboBox.Items.Add(key);
			}
			comboBox.SelectedIndex = 0;
		}

		// 性格IDのものを選択
		public static void SelectNatureComboBox(ComboBox comboBox, int nature)
		{
			string str = GetNatureString(nature);
			foreach (var item in comboBox.Items)
			{
				if (item.ToString() == str)
				{
					comboBox.SelectedItem = item;
				}
			}
		}

		// 個性リストをコンボボックスにセット
		public static void SetCharacteristicComboBox(ComboBox comboBox)
		{
			foreach (var key in Messages.Instance.Characteristic.Keys)
			{
				comboBox.Items.Add(key);
			}
			comboBox.SelectedIndex = 0;
		}

		// 個性IDのものを選択
		public static void SelectCharacteristicComboBox(ComboBox comboBox, int characteristic)
		{
			string str = GetCharacteristicString(characteristic);
			foreach (var item in comboBox.Items)
			{
				if (item.ToString() == str)
				{
					comboBox.SelectedItem = item;
				}
			}
		}

		// 特性リストをコンボボックスにセット
		public static void SetAbilityComboBox(ComboBox comboBox, int count, int initialIndex = 0)
		{
			for (int i = 0; i < count; ++i)
			{
				comboBox.Items.Add(Messages.Instance.Ability[i]);
			}
			comboBox.SelectedIndex = initialIndex;
		}

		public static string GetNatureString(int nature)
		{
			foreach (var pair in Messages.Instance.Nature)
			{
				if (pair.Value == nature)
				{
					return pair.Key;
				}
			}
			return "";
		}

		public static string GetCharacteristicString(int characteristic)
		{
			foreach (var pair in Messages.Instance.Characteristic)
			{
				if (pair.Value == characteristic)
				{
					return pair.Key;
				}
			}
			return "";
		}

		// 性格テーブル
		public class NatureTable
		{
			public uint Max { get; set; }
			public uint Pattern { get; set; }
			public int[] List { get; set; }
		}
		public static NatureTable[] NatureTableList = {
			new NatureTable{ Max = 0x1F, Pattern = 25, List = new int[]{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 ,17, 18, 19, 20, 21, 22, 23, 24 } },
			new NatureTable{ Max = 0xF, Pattern = 13, List = new int[]{ 3, 4, 2, 8, 9, 19, 22, 11, 13, 14, 0, 6, 24 } },
			new NatureTable{ Max = 0xF, Pattern = 12, List = new int[]{ 1, 5, 7, 10, 12, 15, 16, 17, 18, 20, 21, 23 } },
		};
	}
}
