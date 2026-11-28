#pragma once
#include "Type.h"
#include "Util.h"

extern const NatureTable c_NatureTable[3];
extern _u64 g_InputMatrix[64];
extern _u64 g_ConstantTermVector;
extern _u64 g_AnswerFlag[64];
extern _u64 g_SeedOffsets[0x4000];
extern int g_MatrixRank;
extern int g_ConsistencyCount;
extern _u64 g_ConsistencyMasks[64];
extern int g_CachedPatternCount;

void InitializeTransformationMatrix(_u64 steps = 1);
void ProceedTransformationMatrix();
_u64 GetMatrixMultiplier(int index);
short GetMatrixConst(int index);

void PrepareRaidMatrix(int fixedIvs, int ivOffset);
void CalculateInverseMatrix(int length);
void CalculateCoefficientData(int length);
_u64 GetFreeBitOffset(int bit);
_u64 ApplyAnswerMatrix(_u64 target);

extern "C"
{
	__declspec(dllexport) void InitializeConstData();
}
