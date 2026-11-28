#include "Calculator.h"
#include "CpuSearch.h"
#include "ExceptionalSeeds.h"

namespace
{
	PokemonData observations[3]{};
	int observationCount;
	int characteristicMasks[3];
	struct FirstRaid
	{
		int guaranteedSlot;
		int rolledIvs[5]; // In draw order after the single guaranteed slot was selected.
	};
	FirstRaid firstRaids[6];
	int firstRaidCount;
	int requiredRerolls;
	std::vector<ExceptionalSeed> exceptionalSeeds;
	bool prepared;
	bool valid;

	bool UseAbilityBit()
	{
		const PokemonData& first = observations[0];
		return (first.abilityFlag == 3 && (first.ability == 0 || first.ability == 1))
			|| (first.abilityFlag == 4 && first.ability == 1);
	}

	_u64 BuildTarget(_u64 ivs, const FirstRaid& first)
	{
		const _u64 slot = (ivs >> 25) & 7;
		_u64 target = (slot << 3) | ((first.guaranteedSlot - slot) & 7);
		for (int i = 0; i < 5; ++i)
		{
			const _u64 guess = (ivs >> (5 * (4 - i))) & 31;
			target = (target << 10) | (guess << 5) | ((first.rolledIvs[i] - guess) & 31);
		}
		if (UseAbilityBit())
			target = (target << 1) | (observations[0].ability & 1);
		return target;
	}

	bool Verify(_u64 seed)
	{
		// The next day's IVs are independent of the first day's linear constraints.
		// Checking them first rejects most free-bit combinations cheaply.
		_u64 nextSeed = seed;
		for (int i = 1; i < observationCount; ++i)
		{
			nextSeed += 0x82a2b175229d6a5bull;
			XoroshiroState rng;
			rng.SetSeed(nextSeed);
			const unsigned int ec = rng.NextEncounterId();
			if (!MatchesCharacteristic(characteristicMasks[i], ec) || !MatchesRaid(rng, observations[i]))
				return false;
		}
		XoroshiroState first;
		first.SetSeed(seed);
		const unsigned int ec = first.Next(0xFFFFFFFFu);
		return ec != 0xFFFFFFFFu && MatchesCharacteristic(characteristicMasks[0], ec)
			&& MatchesRaid(first, observations[0], requiredRerolls, false);
	}
}

void Set12Condition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5,
	int ability, int nature, int natureTableId, int characteristic, bool isNoGender, int abilityFlag, int flawlessIvs)
{
	prepared = false;
	if (index < 0 || index >= 3)
		return;
	observationCount = index == 2 ? 3 : 2;
	observations[index] = {{iv0, iv1, iv2, iv3, iv4, iv5}, ability, nature, natureTableId,
		characteristic, isNoGender, abilityFlag, flawlessIvs};
}

void Prepare(int rerolls)
{
	prepared = rerolls >= 0 && observationCount >= 2;
	valid = prepared;
	if (!prepared)
		return;
	for (int i = 0; i < observationCount; ++i)
	{
		valid = valid && observations[i].IsValid();
		characteristicMasks[i] = observations[i].CharacteristicMask();
	}
	valid = valid && observations[0].flawlessIvs == 1;
	if (!valid)
		return;
	requiredRerolls = rerolls;
	firstRaidCount = 0;
	exceptionalSeeds.clear();
	for (int slot = 0; slot < 6; ++slot)
	{
		if (observations[0].ivs[slot] != 31) continue;
		FirstRaid& first = firstRaids[firstRaidCount++];
		first.guaranteedSlot = slot;
		int draw = 0;
		for (int stat = 0; stat < 6; ++stat)
			if (stat != slot) first.rolledIvs[draw++] = observations[0].ivs[stat];
		auto extra = FindExceptionalLowStarSeeds(observations, observationCount, first.rolledIvs, slot, rerolls);
		exceptionalSeeds.insert(exceptionalSeeds.end(), extra.begin(), extra.end());
	}
	const int length = UseAbilityBit() ? 57 : 56;
	g_ConstantTermVector = 0;
	InitializeTransformationMatrix(3ull + rerolls);
	int bit = 0;
	for (int i = 0; i < 6; ++i, ++bit)
	{
		int index = 61 + (i / 3) * 64 + (i % 3);
		g_InputMatrix[bit] = GetMatrixMultiplier(index);
		if (GetMatrixConst(index) != 0)
		{
			g_ConstantTermVector |= (1ull << (length - 1 - bit));
		}
	}
	for (int a = 0; a < 5; ++a)
	{
		ProceedTransformationMatrix();
		for (int i = 0; i < 10; ++i, ++bit)
		{
			int index = 59 + (i / 5) * 64 + (i % 5);
			g_InputMatrix[bit] = GetMatrixMultiplier(index);
			if (GetMatrixConst(index) != 0)
			{
				g_ConstantTermVector |= (1ull << (length - 1 - bit));
			}
		}
	}
	if (UseAbilityBit())
	{
		ProceedTransformationMatrix();

		g_InputMatrix[56] = GetMatrixMultiplier(63) ^ GetMatrixMultiplier(127);
		if((GetMatrixConst(63) ^ GetMatrixConst(127)) != 0)
		{
			g_ConstantTermVector |= 1;
		}
	}

	CalculateInverseMatrix(length);
	CalculateCoefficientData(length);
}

int SearchRange(_u32 begin, _u32 end, _u64* results, int capacity, int stopAfterFirst)
{
	if (!prepared || begin > end || end > (1u << 28) || capacity < 0 || (capacity && !results))
		return -1;
	if (!valid)
		return 0;
	int count = 0;
	for (int i = 0; i < firstRaidCount; ++i)
	{
		const FirstRaid& first = firstRaids[i];
		count = SearchCpuRange(begin, end, results, capacity, stopAfterFirst,
			[&first](_u64 ivs) { return BuildTarget(ivs, first); }, Verify, count);
		if (count < 0 || (stopAfterFirst && count)) return count;
	}
	return AppendExceptionalSeeds(exceptionalSeeds, begin, end, results, capacity, stopAfterFirst, count);
}

_u64 Search(_u64 ivs)
{
	_u64 seed = 0;
	if (ivs < (1ull << 28))
		SearchRange(static_cast<_u32>(ivs), static_cast<_u32>(ivs + 1), &seed, 1, 1);
	return seed;
}
