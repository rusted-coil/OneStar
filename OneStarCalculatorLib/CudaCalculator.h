#pragma once
#include "Type.h"

using CudaCancelCallback = int (__cdecl*)();

extern "C"
{
	__declspec(dllexport) int GetCudaDeviceCount();
	__declspec(dllexport) const char* GetCudaErrorMessage();
	__declspec(dllexport) int CudaInitialize();
	__declspec(dllexport) int SetCudaCondition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5, int ability, int nature, int natureTableId, int characteristic, bool isNoGender, int abilityFlag, int flawlessIvs);
	__declspec(dllexport) int SetCudaTargetCondition6(int iv1, int iv2, int iv3, int iv4, int iv5, int iv6);
	__declspec(dllexport) int SetCudaTargetCondition5(int iv1, int iv2, int iv3, int iv4, int iv5);
	__declspec(dllexport) int CudaCalcInitialize();
	__declspec(dllexport) int PrepareCuda(int ivOffset);
	__declspec(dllexport) int SearchCuda(_u32 partitionIndex, int partitionBits);
	// 0 = complete, 1 = canceled with no results, -1 = failure.
	__declspec(dllexport) int SearchCudaCancelable(_u32 partitionIndex, int partitionBits, CudaCancelCallback cancelled);
	__declspec(dllexport) int GetResultCount();
	__declspec(dllexport) _u64 GetResult(int index);
	__declspec(dllexport) int CudaCalcFinalize();
	__declspec(dllexport) int CudaFinalize();
}
