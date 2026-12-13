#include "SixivCalculator.h"
#include "CpuSearch.h"
#include "ExceptionalSeeds.h"

namespace
{
	PokemonData observations[3]{};
	int targetIvs[6]{};
	int fixedIvs;
	int requiredRerolls;
	int firstEcMask, nextEcMask;
	bool allowedEc[2][6];
	std::vector<ExceptionalSeed> exceptionalSeeds;
	bool prepared;
	bool valid;

	_u64 BuildTarget(_u64 ivs)
	{
		_u64 target = 0;
		for (int i = 0; i < fixedIvs; ++i)
		{
			const _u64 guess = (ivs >> (5 * (fixedIvs - 1 - i))) & 31;
			target = (target << 10) | (guess << 5) | ((targetIvs[i] - guess) & 31);
		}
		return target;
	}

	bool Verify(_u64 seed)
	{
		const _u64 nextSeed = seed + 0x82a2b175229d6a5bull;
		const _u32 firstEc = static_cast<_u32>(nextSeed);
		const _u32 nextEc = firstEc + 0x229d6a5bu;
		if (firstEc == 0xFFFFFFFFu)
			return false;
		if (nextEc != 0xFFFFFFFFu && !allowedEc[nextEc < firstEc][firstEc % 6])
			return false;
		XoroshiroState first, next;
		first.SetSeed(seed);
		first.Next();
		next.SetSeed(nextSeed);
		next.Next();
		if (nextEc == 0xFFFFFFFFu && (!MatchesCharacteristic(firstEcMask, firstEc)
			|| !MatchesCharacteristic(nextEcMask, next.NextEncounterId())))
			return false;
		// The other day is independent from the observations used to build the matrix.
		return MatchesRaid(next, observations[2])
			&& MatchesRaid(first, observations[0], requiredRerolls, false)
			&& MatchesRaid(first, observations[1]);
	}
}

void Set35Condition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5,
	int ability, int nature, int natureTableId, int characteristic, bool isNoGender, int abilityFlag, int flawlessIvs)
{
	prepared = false;
	if (index < 0 || index >= 3)
		return;
	observations[index] = {{iv0, iv1, iv2, iv3, iv4, iv5}, ability, nature, natureTableId,
		characteristic, isNoGender, abilityFlag, flawlessIvs};
}

void SetTargetCondition6(int iv1, int iv2, int iv3, int iv4, int iv5, int iv6)
{
	fixedIvs = 6;
	const int values[] = {iv1, iv2, iv3, iv4, iv5, iv6};
	for (int i = 0; i < 6; ++i)
		targetIvs[i] = values[i];
	prepared = false;
}

void SetTargetCondition5(int iv1, int iv2, int iv3, int iv4, int iv5)
{
	SetTargetCondition6(iv1, iv2, iv3, iv4, iv5, 0);
	fixedIvs = 5;
}

void PrepareSix(int ivOffset)
{
	prepared = ivOffset >= 0 && (fixedIvs == 5 || fixedIvs == 6);
	valid = prepared;
	if (!prepared)
		return;
	for (const auto& pokemon : observations)
		valid = valid && pokemon.IsValid();
	for (int i = 0; i < fixedIvs; ++i)
		valid = valid && targetIvs[i] >= 0 && targetIvs[i] <= 31;
	firstEcMask = observations[0].CharacteristicMask() & observations[1].CharacteristicMask();
	nextEcMask = observations[2].CharacteristicMask();
	// The next raw EC is the first EC plus the daily constant modulo 2^32.
	// One remainder tests both days once the carry from this addition is known.
	for (int carry = 0; carry < 2; ++carry)
	{
		const int shift = (0x229d6a5bull + 6 - carry * ((1ull << 32) % 6)) % 6;
		for (int residue = 0; residue < 6; ++residue)
			allowedEc[carry][residue] = MatchesCharacteristic(firstEcMask, residue)
				&& MatchesCharacteristic(nextEcMask, residue + shift);
	}
	valid = valid && firstEcMask && nextEcMask && observations[0].flawlessIvs == 8 - fixedIvs;
	if (!valid)
		return;
	requiredRerolls = ivOffset;
	exceptionalSeeds = FindExceptionalRaidSeeds(observations, fixedIvs, targetIvs, ivOffset);
	PrepareRaidMatrix(fixedIvs, ivOffset);
}

int SearchSixRange(_u32 begin, _u32 end, _u64* results, int capacity, int stopAfterFirst)
{
	if (!prepared || begin > end || end > (1u << (5 * fixedIvs)) || capacity < 0 || (capacity && !results))
		return -1;
	if (!valid)
		return 0;
	const int count = SearchCpuRange(begin, end, results, capacity, stopAfterFirst, BuildTarget, Verify);
	return AppendExceptionalSeeds(exceptionalSeeds, begin, end, results, capacity, stopAfterFirst, count);
}

_u64 SearchSix(_u64 ivs)
{
	_u64 seed = 0;
	if (ivs < (1ull << 30))
		SearchSixRange(static_cast<_u32>(ivs), static_cast<_u32>(ivs + 1), &seed, 1, 1);
	return seed;
}
