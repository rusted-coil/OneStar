#pragma once
#include "Data.h"
#include "XoroshiroState.h"
#include <climits>

inline bool MatchesCharacteristic(int mask, unsigned int ec)
{
	return (mask & (1 << (ec % 6))) != 0;
}

// rng is positioned after the EC. fixedRerolls counts rejected IV-slot draws only.
inline bool MatchesRaid(XoroshiroState rng, const PokemonData& pokemon, int fixedRerolls = -1, bool allowRejectedIds = true)
{
	if (allowRejectedIds)
	{
		rng.NextEncounterId(); // OTID
		rng.NextEncounterId(); // PID
	}
	else if (rng.Next(0xFFFFFFFFu) == 0xFFFFFFFFu || rng.Next(0xFFFFFFFFu) == 0xFFFFFFFFu)
		return false; // Covered by the exceptional-header solver.

	unsigned int fixed = 0;
	int rerolls = 0;
	for (int count = 0; count < pokemon.flawlessIvs;)
	{
		const unsigned int slot = rng.Next(7);
		const unsigned int bit = 1u << slot;
		if (slot >= 6 || (fixed & bit))
		{
			++rerolls;
			continue;
		}
		if (pokemon.ivs[slot] != 31)
			return false;
		fixed |= bit;
		++count;
	}
	if (fixedRerolls >= 0 && fixedRerolls != rerolls)
		return false;
	for (int i = 0; i < 6; ++i)
		if (!(fixed & (1u << i)) && rng.Next(31) != static_cast<unsigned int>(pokemon.ivs[i]))
			return false;

	unsigned int slot = pokemon.abilityFlag;
	if (slot == 4)
	{
		do {
			slot = rng.Next(3);
		} while (slot >= 3);
	}
	else if (slot == 3)
		slot = rng.Next(1);
	if (!(pokemon.AbilityMask() & (1 << slot)))
		return false;
	if (!pokemon.isNoGender)
		while (rng.Next(255) >= 253) {}
	const NatureTable& table = c_NatureTable[pokemon.natureTableId];
	unsigned int nature;
	do {
		nature = rng.Next(table.randMax);
	} while (nature >= table.patternCount);
	return table.natureId[nature] == static_cast<unsigned int>(pokemon.nature);
}

template<class BuildTarget, class Verify>
int SearchCpuRange(_u32 begin, _u32 end, _u64* results, int capacity, int stopAfterFirst,
	BuildTarget buildTarget, Verify verify)
{
	if (begin > end || capacity < 0 || (capacity && !results))
		return -1;
	int count = 0;
	const int extraBits = (64 - g_MatrixRank > 14) ? 64 - g_MatrixRank - 14 : 0;
	const _u64 blocks = 1ull << extraBits;
	for (_u32 ivs = begin; ivs < end; ++ivs)
	{
		const _u64 target = buildTarget(ivs) ^ g_ConstantTermVector;
		bool consistent = true;
		for (int i = 0; i < g_ConsistencyCount; ++i)
			if (GetSignature(target & g_ConsistencyMasks[i]))
			{
				consistent = false;
				break;
			}
		if (!consistent)
			continue;
		const _u64 base = ApplyAnswerMatrix(target);
		for (_u64 block = 0; block < blocks; ++block)
		{
			_u64 blockSeed = base;
			for (int bit = 0; bit < extraBits; ++bit)
				if (block & (1ull << bit))
					blockSeed ^= GetFreeBitOffset(bit + 14);
			for (int pattern = 0; pattern < g_CachedPatternCount; ++pattern)
			{
				const _u64 candidate = blockSeed ^ g_SeedOffsets[pattern];
				if (!verify(candidate))
					continue;
				if (count == INT_MAX)
					return -1;
				if (count < capacity)
					results[count] = candidate;
				++count;
				if (stopAfterFirst)
					return count;
			}
		}
	}
	return count;
}
