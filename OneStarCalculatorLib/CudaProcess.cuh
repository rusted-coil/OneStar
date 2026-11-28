#pragma once
#include "Util.h"
#include "CudaCalculator.h"
#include "ExceptionalSeeds.h"
#include <cuda_runtime.h>

struct CudaInput
{
	_u64 constantTerm;
	_u64 answerFlags[64];
	_u64 consistencyMasks[64];
	int consistencyCount;
	int ivs[6];
	int rerolls;
	int ecMasks[3];
	int abilityMasks[3];
	PokemonData pokemon[3];
	NatureTable natures[3];
};

int CudaError(const char* message);
int CheckCuda(cudaError_t status, const char* operation);
int UploadCudaInput(const CudaInput& input, const _u64* offsets, unsigned offsetCount);
int RunCudaPartition(int fixedIvs, _u32 first, _u32 count, int freeBits,
	const std::vector<ExceptionalSeed>& exceptional, CudaCancelCallback cancelled);
void ClearCudaResults();
int ReleaseCudaResources();
