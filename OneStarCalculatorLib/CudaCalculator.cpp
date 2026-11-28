#include "CudaCalculator.h"
#include "CudaProcess.cuh"
#include "Data.h"
#include <algorithm>
#include <cstdio>

namespace
{
	enum class Stage { Idle, Configuring, Initialized, Prepared };
	Stage stage = Stage::Idle;
	CudaInput input{};
	int observations = 0;
	int fixedIvs = 0;
	int freeBits = 0;
	std::vector<ExceptionalSeed> exceptional;
	thread_local char errorMessage[256]{};

	int SetTarget(const int* ivs, int count)
	{
		if (stage != Stage::Configuring)
			return CudaError("Initialize the CUDA search before setting target IVs.");
		for (int i = 0; i < count; ++i)
			if (ivs[i] < 0 || ivs[i] > 31)
				return CudaError("Target IVs must be in the range 0..31.");
		std::copy_n(ivs, count, input.ivs);
		fixedIvs = count;
		return 0;
	}
}

int CudaError(const char* message)
{
	std::snprintf(errorMessage, sizeof(errorMessage), "%s", message);
	return -1;
}

int CheckCuda(cudaError_t status, const char* operation)
{
	if (status == cudaSuccess) return 0;
	std::snprintf(errorMessage, sizeof(errorMessage), "%s: %s", operation, cudaGetErrorString(status));
	return -1;
}

const char* GetCudaErrorMessage() { return errorMessage; }

int GetCudaDeviceCount()
{
	int count = 0;
	const auto status = cudaGetDeviceCount(&count);
	if (status == cudaErrorNoDevice) return 0;
	if (CheckCuda(status, "cudaGetDeviceCount")) return -1;
	return count;
}

int CudaInitialize()
{
	if (stage != Stage::Idle)
		return CudaError("A CUDA search is already active.");
	InitializeConstData();
	input = {};
	std::copy_n(c_NatureTable, 3, input.natures);
	observations = 0;
	fixedIvs = 0;
	errorMessage[0] = 0;
	stage = Stage::Configuring;
	return 0;
}

int SetCudaCondition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5,
	int ability, int nature, int natureTableId, int characteristic, bool isNoGender,
	int abilityFlag, int flawlessIvs)
{
	if (stage != Stage::Configuring || index < 0 || index >= 3)
		return CudaError("Expected a CUDA observation index in the range 0..2 during setup.");
	PokemonData pokemon{{iv0, iv1, iv2, iv3, iv4, iv5}, ability, nature, natureTableId,
		characteristic, isNoGender, abilityFlag, flawlessIvs};
	if (!pokemon.IsValid())
		return CudaError("Invalid observed IVs, ability, nature, characteristic or guaranteed IV count.");
	input.ecMasks[index] = pokemon.CharacteristicMask();
	input.abilityMasks[index] = pokemon.AbilityMask();
	input.pokemon[index] = pokemon;
	observations |= 1 << index;
	return 0;
}

int SetCudaTargetCondition6(int a, int b, int c, int d, int e, int f)
{
	const int ivs[] = {a, b, c, d, e, f};
	return SetTarget(ivs, 6);
}

int SetCudaTargetCondition5(int a, int b, int c, int d, int e)
{
	const int ivs[] = {a, b, c, d, e};
	return SetTarget(ivs, 5);
}

int CudaCalcInitialize()
{
	if (stage != Stage::Configuring || observations != 7 || fixedIvs == 0)
		return CudaError("A CUDA search requires three observations and five or six target IVs.");
	if (input.pokemon[0].flawlessIvs != 8 - fixedIvs)
		return CudaError("The first observation has the wrong guaranteed IV count for the search mode.");
	stage = Stage::Initialized;
	return 0;
}

int PrepareCuda(int ivOffset)
{
	if ((stage != Stage::Initialized && stage != Stage::Prepared) || ivOffset < 0)
		return CudaError("PrepareCuda requires an initialized search and a nonnegative reroll count.");
	stage = Stage::Initialized;
	ClearCudaResults();
	try
	{
		exceptional = FindExceptionalRaidSeeds(input.pokemon, fixedIvs, input.ivs, ivOffset);
	}
	catch (const std::exception&)
	{
		return CudaError("Unable to prepare the rejected EC, OTID or PID seed search.");
	}
	PrepareRaidMatrix(fixedIvs, ivOffset);
	freeBits = 64 - g_MatrixRank;
	input.rerolls = ivOffset;
	input.constantTerm = g_ConstantTermVector;
	input.consistencyCount = g_ConsistencyCount;
	std::copy_n(g_AnswerFlag, 64, input.answerFlags);
	std::copy_n(g_ConsistencyMasks, g_ConsistencyCount, input.consistencyMasks);
	if (UploadCudaInput(input, g_SeedOffsets, g_CachedPatternCount)) return -1;
	stage = Stage::Prepared;
	return 0;
}

int SearchCuda(_u32 partitionIndex, int partitionBits)
{
	return SearchCudaCancelable(partitionIndex, partitionBits, nullptr);
}

int SearchCudaCancelable(_u32 partitionIndex, int partitionBits, CudaCancelCallback cancelled)
{
	ClearCudaResults();
	const int targetBits = fixedIvs * 5;
	if (stage != Stage::Prepared || partitionBits < 0 || partitionBits > targetBits ||
		partitionIndex >= (1u << partitionBits))
		return CudaError("CUDA search partition is outside the prepared search space.");
	const _u32 count = 1u << (targetBits - partitionBits);
	return RunCudaPartition(fixedIvs, partitionIndex * count, count, freeBits, exceptional, cancelled);
}

int CudaCalcFinalize()
{
	stage = Stage::Idle;
	std::vector<ExceptionalSeed>().swap(exceptional);
	return ReleaseCudaResources();
}

int CudaFinalize() { return CudaCalcFinalize(); }
