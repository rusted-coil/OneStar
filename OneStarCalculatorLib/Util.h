#pragma once
#include "Type.h"

inline _u64 GetSignature(_u64 value)
{
	unsigned int a = (unsigned int)(value ^ (value >> 32));
	a = a ^ (a >> 16);
	a = a ^ (a >> 8);
	a = a ^ (a >> 4);
	a = a ^ (a >> 2);
	return (a ^ (a >> 1)) & 1;
}

struct PokemonData
{
	int ivs[6];
	int ability;
	int nature;
	int natureTableId;
	int characteristic;
	bool isNoGender;
	int abilityFlag;
	int flawlessIvs;

	bool IsCharacterized(int index) const // H A B "S" C D
	{
		switch (index)
		{
			case 0: return (ivs[0] == 31);
			case 1: return (ivs[1] == 31);
			case 2: return (ivs[2] == 31);
			case 3: return (ivs[5] == 31);
			case 4: return (ivs[3] == 31);
			case 5: return (ivs[4] == 31);
			default: return false;
		}
	}

	int CharacteristicMask() const
	{
		if (!IsCharacterized(characteristic))
			return 0;
		int mask = 1 << characteristic;
		for (int step = 1; step < 6; ++step)
		{
			const int start = (characteristic + 6 - step) % 6;
			if (IsCharacterized(start))
				break;
			mask |= 1 << start;
		}
		return mask;
	}

	int AbilityMask() const
	{
		if (ability == -1)
			return 3;
		if (ability >= 0 && ability <= 2)
			return 1 << ability;
		return (ability >= 9 && ability <= 15) ? (ability & 7) : 0;
	}

	bool IsValid() const
	{
		if (nature < 0 || nature >= 25 || natureTableId < 0 || natureTableId >= 3
			|| characteristic < 0 || characteristic >= 6 || flawlessIvs < 1 || flawlessIvs > 6
			|| abilityFlag < 0 || abilityFlag > 4
			|| !AbilityMask())
			return false;
		int perfect = 0;
		for (int iv : ivs)
		{
			if (iv < 0 || iv > 31)
				return false;
			perfect += (iv == 31);
		}
		return perfect >= flawlessIvs && IsCharacterized(characteristic);
	}
};

struct NatureTable
{
	_u32 randMax;
	_u32 patternCount;
	_u32 natureId[25];
};
