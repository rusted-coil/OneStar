#include "Data.h"
#include "Const.h"
#include <algorithm>
#include <array>

const NatureTable c_NatureTable[3] = {
	{31, 25, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}},
	{15, 13, {3, 4, 2, 8, 9, 19, 22, 11, 13, 14, 0, 6, 24}},
	{15, 12, {1, 5, 7, 10, 12, 15, 16, 17, 18, 20, 21, 23}}
};

// Kept for callers of previous DLL versions. The table is now initialized before any CUDA upload.
void InitializeConstData() {}

_u64 g_InputMatrix[64];
_u64 g_ConstantTermVector;
_u64 g_AnswerFlag[64];
_u64 g_SeedOffsets[0x4000];
int g_MatrixRank;
int g_ConsistencyCount;
_u64 g_ConsistencyMasks[64];
int g_CachedPatternCount;

namespace
{
	using Matrix = std::array<_u64, 256>;
	Matrix transformation;
	int pivotColumns[64];
	int freeColumns[64];
	_u64 freeOffsets[64];
	_u64 answerBytes[8][256];

	// Each selected row contributes its two 64-bit words to the product over GF(2).
	Matrix Multiply(const _u64* left, const Matrix& right)
	{
		Matrix product{};
		for (int row = 0; row < 128; ++row)
		{
			for (int column = 0; column < 128; ++column)
			{
				if (left[2 * row + column / 64] & (1ull << (63 - column % 64)))
				{
					product[2 * row] ^= right[2 * column];
					product[2 * row + 1] ^= right[2 * column + 1];
				}
			}
		}
		return product;
	}
}

void ProceedTransformationMatrix()
{
	transformation = Multiply(Const::c_N, transformation);
}

void InitializeTransformationMatrix(_u64 steps)
{
	// Most searches use small offsets; avoid constructing dense powers for these.
	if (steps > 0 && steps <= 64)
	{
		std::copy_n(Const::c_N, 256, transformation.begin());
		for (_u64 i = 1; i < steps; ++i)
			ProceedTransformationMatrix();
		return;
	}

	transformation.fill(0);
	for (int i = 0; i < 128; ++i)
		transformation[2 * i + i / 64] = 1ull << (63 - i % 64);
	Matrix power;
	std::copy_n(Const::c_N, 256, power.begin());
	while (steps)
	{
		if (steps & 1)
			transformation = Multiply(power.data(), transformation);
		steps >>= 1;
		if (steps)
			power = Multiply(power.data(), power);
	}
}

_u64 GetMatrixMultiplier(int index)
{
	return transformation[index * 2 + 1];
}

short GetMatrixConst(int index)
{
	return static_cast<short>(GetSignature(transformation[index * 2] & Const::c_XoroshiroConst));
}

void CalculateInverseMatrix(int length)
{
	_u64 rhs[64]{};
	for (int row = 0; row < length; ++row)
		rhs[row] = 1ull << (length - 1 - row);

	g_MatrixRank = 0;
	int freeCount = 0;
	for (int col = 0; col < 64; ++col)
	{
		const _u64 bit = 1ull << (63 - col);
		int pivot = g_MatrixRank;
		while (pivot < length && !(g_InputMatrix[pivot] & bit))
			++pivot;
		if (pivot == length)
		{
			freeColumns[freeCount++] = col;
			continue;
		}

		std::swap(g_InputMatrix[pivot], g_InputMatrix[g_MatrixRank]);
		std::swap(rhs[pivot], rhs[g_MatrixRank]);
		for (int row = 0; row < length; ++row)
		{
			if (row != g_MatrixRank && (g_InputMatrix[row] & bit))
			{
				g_InputMatrix[row] ^= g_InputMatrix[g_MatrixRank];
				rhs[row] ^= rhs[g_MatrixRank];
			}
		}
		pivotColumns[g_MatrixRank++] = col;
	}

	// Zero rows of the reduced system impose parity checks on the RHS.
	g_ConsistencyCount = length - g_MatrixRank;
	std::copy_n(rhs + g_MatrixRank, g_ConsistencyCount, g_ConsistencyMasks);
	std::fill_n(g_AnswerFlag, 64, 0ull);
	for (int row = 0; row < g_MatrixRank; ++row)
		g_AnswerFlag[pivotColumns[row]] = rhs[row];

	for (int bit = 0; bit < freeCount; ++bit)
	{
		const _u64 freeBit = 1ull << (63 - freeColumns[freeCount - 1 - bit]);
		_u64 offset = freeBit;
		for (int row = 0; row < g_MatrixRank; ++row)
		{
			if (g_InputMatrix[row] & freeBit)
				offset |= 1ull << (63 - pivotColumns[row]);
		}
		freeOffsets[bit] = offset;
	}
}

_u64 GetFreeBitOffset(int bit)
{
	return freeOffsets[bit];
}

void CalculateCoefficientData(int)
{
	const int freeCount = 64 - g_MatrixRank;
	const int cachedBits = std::min(14, freeCount);
	g_CachedPatternCount = 1 << cachedBits;
	g_SeedOffsets[0] = 0;
	for (int bit = 0; bit < cachedBits; ++bit)
	{
		const int half = 1 << bit;
		for (int i = 0; i < half; ++i)
			g_SeedOffsets[half + i] = g_SeedOffsets[i] ^ freeOffsets[bit];
	}

	for (int byte = 0; byte < 8; ++byte)
	{
		answerBytes[byte][0] = 0;
		for (int bit = 0; bit < 8; ++bit)
		{
			const _u64 targetBit = 1ull << (8 * byte + bit);
			_u64 column = 0;
			for (int row = 0; row < 64; ++row)
				if (g_AnswerFlag[row] & targetBit)
					column |= 1ull << (63 - row);
			for (int i = 0; i < (1 << bit); ++i)
				answerBytes[byte][(1 << bit) + i] = answerBytes[byte][i] ^ column;
		}
	}
}

_u64 ApplyAnswerMatrix(_u64 target)
{
	_u64 seed = 0;
	for (int byte = 0; byte < 8; ++byte)
	{
		seed ^= answerBytes[byte][target & 255];
		target >>= 8;
	}
	return seed;
}

void PrepareRaidMatrix(int fixedIvs, int ivOffset)
{
	const int length = 10 * fixedIvs;
	g_ConstantTermVector = 0;
	InitializeTransformationMatrix(11ull - fixedIvs + ivOffset);
	for (int iv = 0; iv < fixedIvs; ++iv)
	{
		for (int i = 0; i < 10; ++i)
		{
			const int index = 59 + (i / 5) * 64 + i % 5;
			const int row = iv * 10 + i;
			g_InputMatrix[row] = GetMatrixMultiplier(index);
			g_ConstantTermVector |= static_cast<_u64>(GetMatrixConst(index)) << (length - 1 - row);
		}
		ProceedTransformationMatrix();
	}
	CalculateInverseMatrix(length);
	CalculateCoefficientData(length);
}
