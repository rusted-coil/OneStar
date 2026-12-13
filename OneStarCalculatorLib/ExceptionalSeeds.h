#pragma once
#include "Util.h"
#include <vector>

struct ExceptionalSeed
{
	_u32 parameter;
	_u64 seed;
};

// These functions use the shared equation workspace. Call before preparing the normal matrix.
std::vector<ExceptionalSeed> FindExceptionalRaidSeeds(const PokemonData* three,
	int fixedIvs, const int* targetIvs, int rerolls);
std::vector<ExceptionalSeed> FindExceptionalLowStarSeeds(const PokemonData* observations,
	int count, const int* remainingIvs, int guaranteedSlot, int rerolls);

int AppendExceptionalSeeds(const std::vector<ExceptionalSeed>& extra, _u32 begin, _u32 end,
	_u64* results, int capacity, int stopAfterFirst, int count);
