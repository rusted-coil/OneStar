#include "ExceptionalSeeds.h"
#include "CpuSearch.h"
#include <algorithm>
#include <array>

namespace
{
	struct Equations
	{
		std::array<_u64, 64> rows{};
		_u64 constant = 0;
		int count = 0;

		void Add(_u64 row, int bit)
		{
			rows[count++] = row;
			constant = (constant << 1) | bit;
		}

		void Prepare() const
		{
			std::copy_n(rows.begin(), count, g_InputMatrix);
			g_ConstantTermVector = constant;
			CalculateInverseMatrix(count);
			CalculateCoefficientData(count);
		}
	};

	// For a 32-bit sum to be FFFFFFFF its addends must be bitwise complements:
	// no carry can start at bit zero or propagate to the next bit.
	void AddRejectedDraw(Equations& system, int position)
	{
		InitializeTransformationMatrix(position);
		for (int i = 32; i < 64; ++i)
			system.Add(GetMatrixMultiplier(i) ^ GetMatrixMultiplier(i + 64),
				GetMatrixConst(i) ^ GetMatrixConst(i + 64));
	}

	struct RaidSearch
	{
		const PokemonData* pokemon;
		int count;
		int targetCount; // zero for the single guaranteed IV mode
		const int* target;
		int guaranteedSlot; // The low-star hypothesis, or -1 for five/six-IV searches.
		int rerolls;
		std::vector<ExceptionalSeed> matches;

		// Recover the parameter at the *actual* observation position, then check every
		// draw and field. This also rejects algebraic solutions with the wrong header.
		bool Match(_u64 seed, _u32& parameter) const
		{
			XoroshiroState rng;
			rng.SetSeed(seed);
			const unsigned int ec = rng.NextEncounterId();
			if (!MatchesCharacteristic(pokemon[0].CharacteristicMask(), ec)
				|| !MatchesRaid(rng, pokemon[0], rerolls))
				return false;
			if (targetCount)
			{
				if (!MatchesCharacteristic(pokemon[1].CharacteristicMask(), ec)
					|| !MatchesRaid(rng, pokemon[1]))
					return false;
			}
			for (int i = targetCount ? 2 : 1; i < count; ++i)
			{
				XoroshiroState other;
				const int day = targetCount ? 1 : i;
				other.SetSeed(seed + day * 0x82a2b175229d6a5bull);
				if (!MatchesCharacteristic(pokemon[i].CharacteristicMask(), other.NextEncounterId())
					|| !MatchesRaid(other, pokemon[i]))
					return false;
			}
			rng.NextEncounterId();
			rng.NextEncounterId();
			unsigned int fixed = 0;
			parameter = 0;
			for (int n = 0; n < pokemon[0].flawlessIvs;)
			{
				const _u32 raw = static_cast<_u32>(rng.m_S1 & 7);
				const unsigned int slot = rng.Next(7);
				if (slot >= 6 || (fixed & (1u << slot)))
					continue;
				fixed |= 1u << slot;
				++n;
				if (guaranteedSlot >= 0)
				{
					if (slot != static_cast<unsigned int>(guaranteedSlot))
						return false;
					parameter = raw;
				}
			}
			for (int i = 0; i < (targetCount ? targetCount : 5); ++i)
			{
				parameter = (parameter << 5) | static_cast<_u32>(rng.m_S1 & 31);
				if (rng.Next(31) != static_cast<unsigned int>(target[i]))
					return false;
			}
			return true;
		}

		void AddIfMatched(_u64 seed)
		{
			_u32 parameter;
			if (Match(seed, parameter) && std::none_of(matches.begin(), matches.end(),
				[seed](const ExceptionalSeed& match) { return match.seed == seed; }))
				matches.push_back({parameter, seed});
		}

		void Run()
		{
			// The first rejection must occur in the first three raw draws. If it is the
			// only one, the entire IV sequence is displaced by exactly one draw.
			for (int rejected = 0; rejected < 3; ++rejected)
			{
				Equations system;
				AddRejectedDraw(system, rejected);
				InitializeTransformationMatrix(4ull + pokemon[0].flawlessIvs + rerolls);
				for (int iv = 0; iv < 3; ++iv)
				{
					for (int limb = 0; limb < 2; ++limb)
						for (int i = 59; i < 64; ++i)
							system.Add(GetMatrixMultiplier(i + 64 * limb), GetMatrixConst(i + 64 * limb));
					ProceedTransformationMatrix();
				}
				system.Prepare();
				SearchCpuRange(0, 1u << 15, nullptr, 0, 0,
					[this](_u32 prefix) {
						_u64 rhs = 0xFFFFFFFFull;
						for (int i = 0; i < 3; ++i)
						{
							const _u32 guess = (prefix >> (10 - 5 * i)) & 31;
							rhs = (rhs << 10) | (guess << 5) | ((target[i] - guess) & 31);
						}
						return rhs;
					},
					[this](_u64 seed) { AddIfMatched(seed); return false; });
			}
			// With two or more rejections, the first two must be among the first four
			// draws. These two 32-bit constraints leave at most 64 possible seeds per pair.
			for (int first = 0; first < 3; ++first)
				for (int second = first + 1; second < 4; ++second)
				{
					Equations system;
					AddRejectedDraw(system, first);
					AddRejectedDraw(system, second);
					system.Prepare();
					SearchCpuRange(0, 1, nullptr, 0, 0, [](_u32) { return ~0ull; },
						[this](_u64 seed) { AddIfMatched(seed); return false; });
				}
		}
	};
}

std::vector<ExceptionalSeed> FindExceptionalRaidSeeds(const PokemonData* three, int fixedIvs,
	const int* targetIvs, int rerolls)
{
	RaidSearch search{three, 3, fixedIvs, targetIvs, -1, rerolls, {}};
	search.Run();
	return search.matches;
}

std::vector<ExceptionalSeed> FindExceptionalLowStarSeeds(const PokemonData* observations,
	int count, const int* remainingIvs, int guaranteedSlot, int rerolls)
{
	RaidSearch search{observations, count, 0, remainingIvs, guaranteedSlot, rerolls, {}};
	search.Run();
	return search.matches;
}

int AppendExceptionalSeeds(const std::vector<ExceptionalSeed>& extra, _u32 begin, _u32 end,
	_u64* results, int capacity, int stopAfterFirst, int count)
{
	if (count < 0 || (stopAfterFirst && count))
		return count;
	for (const auto& match : extra)
	{
		if (match.parameter < begin || match.parameter >= end)
			continue;
		if (count == INT_MAX)
			return -1;
		if (count < capacity)
			results[count] = match.seed;
		++count;
		if (stopAfterFirst)
			break;
	}
	return count;
}
