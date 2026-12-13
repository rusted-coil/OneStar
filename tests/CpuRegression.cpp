#include "../OneStarCalculatorLib/Calculator.h"
#include "../OneStarCalculatorLib/SixivCalculator.h"
#include "../OneStarCalculatorLib/CpuSearch.h"
#include <cstdio>
#include <cstdlib>
#include <set>

static void Check(bool condition, const char* message)
{
	if (!condition)
	{
		std::fprintf(stderr, "%s\n", message);
		std::exit(1);
	}
}

static void CheckMatrix(int offset, int expectedRank)
{
	// Build the right-hand side by running the actual 128-bit transition forward.
	const _u64 seed = 0xA7B6D3205F49108Eull;
	XoroshiroState rng;
	rng.SetSeed(seed);
	for (int i = 0; i < 5 + offset; ++i)
		rng.Next();
	_u64 rhs = 0;
	for (int i = 0; i < 6; ++i)
	{
		rhs = (rhs << 10) | ((rng.m_S1 & 31) << 5) | (rng.m_S0 & 31);
		rng.Next();
	}
	PrepareRaidMatrix(6, offset);
	Check(g_MatrixRank == expectedRank, "Unexpected matrix rank");
	_u64 solutions[64];
	const int count = SearchCpuRange(0, 1, solutions, 64, 0,
		[rhs](_u64) { return rhs; }, [](_u64) { return true; });
	std::set<_u64> distinct(solutions, solutions + count);
	Check(count == (1 << (64 - expectedRank)) && distinct.size() == count && distinct.count(seed),
		"Elimination lost or duplicated a solution");
	for (_u64 solution : distinct)
	{
		XoroshiroState state;
		state.SetSeed(solution);
		for (int i = 0; i < 5 + offset; ++i)
			state.Next();
		_u64 actual = 0;
		for (int i = 0; i < 6; ++i)
		{
			actual = (actual << 10) | ((state.m_S1 & 31) << 5) | (state.m_S0 & 31);
			state.Next();
		}
		Check(actual == rhs, "Returned seed does not solve its input equations");
	}
	Check(SearchCpuRange(0, 1, solutions, 1, 0, [rhs](_u64) { return rhs; },
		[](_u64) { return true; }) == count, "Capacity changed the match count");
	if (g_ConsistencyCount)
	{
		_u64 mask = g_ConsistencyMasks[0];
		const _u64 inconsistent = rhs ^ (mask & (0ull - mask));
		Check(SearchCpuRange(0, 1, nullptr, 0, 0, [inconsistent](_u64) { return inconsistent; },
			[](_u64) { return true; }) == 0, "Inconsistent RHS was accepted");
	}
}

static void CheckLargeNullspace()
{
	// Fifteen free bits cross the 16,384-entry table boundary.
	const int rank = 49;
	for (int i = 0; i < rank; ++i)
		g_InputMatrix[i] = 1ull << (63 - i);
	g_ConstantTermVector = 0;
	CalculateInverseMatrix(rank);
	CalculateCoefficientData(rank);
	std::set<_u64> distinct;
	const int count = SearchCpuRange(0, 1, nullptr, 0, 0, [](_u64) { return 0ull; },
		[&distinct](_u64 seed) { distinct.insert(seed); return true; });
	Check(count == 32768 && distinct.size() == 32768 && *distinct.rbegin() == 32767,
		"High free-bit patterns were omitted or duplicated");
}

static void CheckZeroGuaranteedIvs()
{
	// A converted encounter table can specify zero guaranteed IVs on a later day.
	// The second raid for seed A has HP 26 as its maximum ("Takes plenty of siestas").
	Set12Condition(1, 26,4,7,5,15,24, 0,14,1,0,false,3,0);
	Set12Condition(0, 31,29,27,5,8,8, 1,4,0,0,true,3,1);
	Prepare(0);
	Check(Search(0x32F3663) == 0xA, "Valid zero-guaranteed-IV raid lost");

	// This zero-guaranteed raid instead rolled a perfect Sp. Atk naturally.
	Set12Condition(0, 30,4,31,5,9,14, 1,11,0,2,true,3,1);
	Set12Condition(1, 11,18,17,31,13,22, 0,2,1,4,false,3,0);
	Prepare(1);
	Check(Search(0x1CF74DA) == 0x1B, "Natural 31 was rejected on a zero-guaranteed raid");

	// The first raw EC is FFFFFFFF, so this seed is recovered by the exceptional solver.
	Set35Condition(0, 10,16,18,31,31,28, 1,23,0,4,true,3,2);
	Set35Condition(1, 31,18,31,31,31,28, 1,0,1,0,false,3,4);
	Set35Condition(2, 3,8,22,6,20,26, 1,17,2,3,false,4,0);
	SetTargetCondition6(10,16,18,28,9,23);
	PrepareSix(1);
	Check(SearchSix(0x2EA734DF) == 0xCDD6295A4ull, "Exceptional seed lost with zero guaranteed IVs");
}

static void CheckNaturalPerfectIvs()
{
	_u64 result;
	// Speed and Sp. Def are both 31, but only one came from the guaranteed draw.
	Set12Condition(0, 22,29,23,20,31,31, 0,1,0,3,false,4,1);
	Set12Condition(1, 31,31,10,31,20,15, 0,23,2,4,true,3,3);
	Set12Condition(2, 31,30,31,31,31,2, 2,24,0,4,false,2,4);
	Prepare(0);
	Check(SearchRange(0x36FF0EB, 0x36FF0EC, &result, 1, 0) == 1 && result == 1,
		"Natural perfect IV rejected or double-counted on the first low-star raid");

	// Adjacent 31s give identical rolls after removing either stat. The first EC
	// is rejected here; the exceptional solver must also identify the actual slot.
	Set12Condition(0, 10,21,31,31,13,14, 2,6,0,2,false,4,1);
	Set12Condition(1, 8,26,3,31,31,31, 0,1,2,3,true,3,3);
	Set12Condition(2, 31,22,31,28,31,31, 2,16,0,2,false,2,4);
	Prepare(0);
	Check(SearchRange(0x2FDD0A, 0x2FDD0B, &result, 1, 0) == 1 && result == 0x4DD6295A4ull,
		"Exceptional seed rejected or double-counted across guaranteed-slot hypotheses");
}

static void CheckCharacteristicMasks()
{
	// Generate every placement of tied maxima and explicitly follow the game's cyclic tie-break.
	const int order[] = {0, 1, 2, 5, 3, 4};
	PokemonData raid{};
	for (int highest = 1; highest <= 31; ++highest)
		for (int tied = 1; tied < 64; ++tied)
		{
			for (int stat = 0; stat < 6; ++stat)
				raid.ivs[stat] = tied & (1 << stat) ? highest : highest - 1;
			for (int observed = 0; observed < 6; ++observed)
			{
				raid.characteristic = observed;
				int expected = 0;
				for (int start = 0; start < 6; ++start)
				{
					int selected = start;
					while (raid.ivs[order[selected]] != highest) selected = (selected + 1) % 6;
					if (selected == observed && highest % 5 == 1) expected |= 1 << start;
				}
				Check(raid.CharacteristicMask() == expected && raid.IsValid() == (expected != 0),
					"Incorrect characteristic or EC tie-break for an unforced IV spread");
			}
		}
}

int main()
{
	_u64 result = 0;
	// Amped Toxtricity on day 2; Low Key on day 3. Normal ability slots are indistinguishable.
	Set12Condition(0, 31,9,29,29,30,16, 1,22,0,0,true,3,1);
	Set12Condition(1, 26,31,15,31,31,5, 15,13,1,5,true,3,3);
	Set12Condition(2, 31,31,4,16,31,31, 1,7,2,0,true,3,3);
	Prepare(0);
	Check(SearchRange(0x27CA312, 0x27CA313, &result, 1, 0) == 1 && result == 0x123,
		"Toxtricity raid or ambiguous ability mismatch");
	Set12Condition(1, 26,31,15,31,31,5, 1,13,1,1,true,3,3);
	Prepare(0);
	Check(Search(0x27CA312) == 0, "Incorrect characteristic was accepted");

	// Internal seed zero must occupy a result slot like every other valid 64-bit seed.
	Set35Condition(0, 25,5,31,31,31,18, 1,15,0,2,true,3,2);
	Set35Condition(1, 5,31,31,31,31,18, 1,15,0,1,true,3,3);
	Set35Condition(2, 31,11,31,31,6,19, 0,11,1,2,true,3,3);
	SetTargetCondition6(25,5,31,18,7,15);
	PrepareSix(3);
	result = ~0ull;
	Check(SearchSixRange(0x217C44A, 0x217C44B, &result, 1, 1) == 1 && result == 0,
		"Internal seed zero was dropped");
	Check(SearchSixRange(8, 7, &result, 1, 1) == -1, "Invalid range accepted");

	// The first raw EC of the following day is FFFFFFFF and must be redrawn.
	Set35Condition(0, 31,31,21,31,22,3, 1,20,0,4,true,3,2);
	Set35Condition(1, 31,22,3,31,23,31, 0,20,0,3,true,3,3);
	Set35Condition(2, 31,31,29,11,16,31, 1,0,1,1,true,3,3);
	SetTargetCondition6(31,21,22,3,23,26);
	PrepareSix(1);
	Check(SearchSix(0x31F70F3D) == 0xBAC52B49, "Rejected EC shifted the following day's raid");

	// A rejected EC on the first day moves the position of *all* observed IVs.
	Set35Condition(0, 31,12,29,30,31,24, 0,9,0,5,true,3,2);
	Set35Condition(1, 31,30,24,10,31,31, 1,14,0,5,true,3,3);
	Set35Condition(2, 31,10,31,31,23,2, 1,13,0,0,true,3,3);
	SetTargetCondition6(12,29,30,24,10,9);
	PrepareSix(1);
	Check(SearchSixRange(0xE9C0905, 0xE9C0906, &result, 1, 0) == 1 && result == 0xDD6295A4,
		"First-day EC rejection was omitted or duplicated");
	Set12Condition(0, 31,28,12,29,30,24, 0,9,0,0,true,3,1);
	Set12Condition(1, 31,10,31,31,23,2, 1,13,0,0,true,3,3);
	Prepare(1);
	Check(Search(0x1C3A702) == 0xDD6295A4, "Low-star exceptional EC missing");

	// The PID rejects two consecutive raw outputs before the first IV slot.
	Set35Condition(0, 31,12,11,12,31,16, 0,22,0,5,true,3,2);
	Set35Condition(1, 31,12,16,31,31,4, 0,4,0,4,true,3,3);
	Set35Condition(2, 31,20,31,8,26,31, 1,3,0,2,true,3,3);
	SetTargetCondition6(12,11,12,16,4,22);
	PrepareSix(0);
	Check(SearchSix(0x24ECD59E) == 0x580CC7E32E1D38ull, "Second PID rejection not recovered");

	Set35Condition(0, 24,31,25,31,19,18, 0,8,0,1,true,4,2);
	Set35Condition(1, 31,31,31,31,31,31, 0,8,0,5,true,4,4);
	Set35Condition(2, 31,14,31,31,22,12, 2,9,0,0,true,4,3);
	SetTargetCondition6(24,25,19,18,31,31);
	PrepareSix(21);
	Check(SearchSix(0x2524A150) == 0x148CABA2, "Rank-59 raid seed lost");
	CheckMatrix(0, 60);
	CheckMatrix(21, 59);
	CheckMatrix(65, 59); // Exercises the matrix jump as well as the dependent equation.
	CheckLargeNullspace();
	CheckZeroGuaranteedIvs();
	CheckNaturalPerfectIvs();
	CheckCharacteristicMasks();
	std::puts("CPU search regression tests passed.");
}
