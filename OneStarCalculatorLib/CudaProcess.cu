#include "CudaCalculator.h"
#include "CudaProcess.cuh"
#include "Data.h"
#include <algorithm>
#include <climits>
#include <new>
#include <vector>

namespace
{
	constexpr _u64 dayStep = 0x82a2b175229d6a5bull;
	constexpr unsigned threadsPerBlock = 256;
	constexpr unsigned offsetsPerBlock = 1024;
	__constant__ CudaInput conditions;
	_u64* deviceOffsets = nullptr;
	unsigned int* deviceCount = nullptr;
	_u64* deviceResults = nullptr;
	unsigned resultCapacity = 0;
	std::vector<_u64> results;

	struct RaidRng
	{
		_u64 s0, s1;

		__device__ __forceinline__ _u32 Next()
		{
			const _u32 value = static_cast<_u32>(s0 + s1);
			s1 ^= s0;
			s0 = ((s0 << 24) | (s0 >> 40)) ^ s1 ^ (s1 << 16);
			s1 = (s1 << 37) | (s1 >> 27);
			return value;
		}

		__device__ __forceinline__ _u32 Draw(_u32 mask, _u32 limit)
		{
			_u32 value;
			do { value = Next() & mask; } while (value >= limit);
			return value;
		}
	};

	__device__ __forceinline__ int Parity(_u64 value)
	{
		return __popc(static_cast<unsigned>(value) ^ static_cast<unsigned>(value >> 32)) & 1;
	}

	__device__ __forceinline__ bool CheckHeader(RaidRng& rng, int ecMask)
	{
		const _u32 ec = rng.Draw(0xffffffffu, 0xffffffffu);
		if (!(ecMask & (1 << (ec % 6)))) return false;
		rng.Draw(0xffffffffu, 0xffffffffu); // OTID
		rng.Draw(0xffffffffu, 0xffffffffu); // PID
		return true;
	}

	template<int Observation>
	__device__ __forceinline__ bool Matches(RaidRng rng)
	{
		const PokemonData& pokemon = conditions.pokemon[Observation];
		unsigned used = 0xc0; // The generator rejects indices 6 and 7 and previously used slots.
		unsigned draws = 0;
		for (int i = 0; i < pokemon.flawlessIvs; ++i)
		{
			unsigned index;
			do
			{
				index = rng.Next() & 7;
				++draws;
			} while (used & (1u << index));
			if (pokemon.ivs[index] != 31) return false;
			used |= 1u << index;
		}
		if (Observation == 0 && draws - pokemon.flawlessIvs != conditions.rerolls) return false;
		for (int i = 0; i < 6; ++i)
			if (!(used & (1u << i)) && (rng.Next() & 31u) != pokemon.ivs[i]) return false;

		unsigned ability = pokemon.abilityFlag;
		if (ability == 3) ability = rng.Next() & 1;
		else if (ability == 4) ability = rng.Draw(3, 3);
		if (!(conditions.abilityMasks[Observation] & (1u << ability))) return false;
		if (!pokemon.isNoGender) rng.Draw(255, 253);

		const NatureTable& table = conditions.natures[pokemon.natureTableId];
		return table.natureId[rng.Draw(table.randMax, table.patternCount)] == pokemon.nature;
	}

	__device__ __forceinline__ bool MatchesSeed(_u64 seed)
	{
		const int sameDayMask = conditions.ecMasks[0] & conditions.ecMasks[1];
		const _u32 ec = static_cast<_u32>(seed + dayStep);
		const _u32 nextEc = static_cast<_u32>(seed + 2 * dayStep);
		// Usually the EC alone rules out a seed. Defer RNG construction on that path.
		if (ec == 0xffffffffu || !(sameDayMask & (1 << (ec % 6)))) return false;
		if (nextEc != 0xffffffffu && !(conditions.ecMasks[2] & (1 << (nextEc % 6)))) return false;
		RaidRng next{seed + dayStep, dayStep};
		if (!CheckHeader(next, conditions.ecMasks[2]) || !Matches<2>(next)) return false;
		RaidRng first{seed, dayStep};
		first.Next();
		// Rejected first-day header draws shift the IV matrix and use the host's exceptional search.
		if (first.Next() == 0xffffffffu || first.Next() == 0xffffffffu) return false;
		return Matches<0>(first) && Matches<1>(first);
	}

	template<int FixedIvs>
	__global__ void SearchKernel(_u32 first, _u32 count, const _u64* offsets,
		unsigned offsetCount, _u64 highOffset, unsigned int* found, _u64* output, unsigned capacity)
	{
		extern __shared__ _u64 sharedOffsets[];
		const unsigned groupStart = blockIdx.y * offsetsPerBlock;
		const unsigned remaining = offsetCount - groupStart;
		const unsigned groupSize = remaining < offsetsPerBlock ? remaining : offsetsPerBlock;
		for (unsigned i = threadIdx.x; i < groupSize; i += blockDim.x)
			sharedOffsets[i] = offsets[groupStart + i];
		__syncthreads();

		const _u32 id = blockIdx.x * blockDim.x + threadIdx.x;
		if (id >= count) return;
		const _u32 param = first + id;
		_u64 target = 0;
		#pragma unroll
		for (int i = 0; i < FixedIvs; ++i)
		{
			const unsigned left = (param >> (5 * (FixedIvs - 1 - i))) & 31;
			const unsigned right = (conditions.ivs[i] - left) & 31;
			target = (target << 10) | (left << 5) | right;
		}
		target ^= conditions.constantTerm;
		for (int i = 0; i < conditions.consistencyCount; ++i)
			if (Parity(conditions.consistencyMasks[i] & target)) return;

		unsigned upper = 0, lower = 0;
		for (int i = 0; i < 32; ++i)
		{
			upper = (upper << 1) | Parity(conditions.answerFlags[i] & target);
			lower = (lower << 1) | Parity(conditions.answerFlags[i + 32] & target);
		}
		const _u64 base = ((_u64(upper) << 32) | lower) ^ highOffset;
		for (unsigned i = 0; i < groupSize; ++i)
		{
			const _u64 seed = base ^ sharedOffsets[i];
			if (MatchesSeed(seed))
			{
				const unsigned slot = atomicAdd(found, 1u);
				if (slot < capacity) output[slot] = seed;
			}
		}
	}

	int ReserveResults(unsigned capacity)
	{
		if (resultCapacity >= capacity) return 0;
		_u64* replacement = nullptr;
		if (CheckCuda(cudaMalloc(&replacement, sizeof(_u64) * capacity), "allocate CUDA result buffer")) return -1;
		auto status = deviceResults ? cudaFree(deviceResults) : cudaSuccess;
		deviceResults = replacement;
		resultCapacity = capacity;
		return CheckCuda(status, "release previous CUDA result buffer");
	}

	int Launch(int fixedIvs, _u32 first, _u32 count, unsigned offsetCount, _u64 highOffset,
		CudaCancelCallback cancelled)
	{
		const dim3 grid((count + threadsPerBlock - 1) / threadsPerBlock,
			(offsetCount + offsetsPerBlock - 1) / offsetsPerBlock);
		const unsigned sharedBytes = std::min(offsetCount, offsetsPerBlock) * sizeof(_u64);
		for (;;)
		{
			if (cancelled && cancelled()) return 1;
			if (CheckCuda(cudaMemset(deviceCount, 0, sizeof(*deviceCount)), "reset CUDA result count")) return -1;
			if (fixedIvs == 5)
				SearchKernel<5><<<grid, threadsPerBlock, sharedBytes>>>(first, count, deviceOffsets, offsetCount,
					highOffset, deviceCount, deviceResults, resultCapacity);
			else
				SearchKernel<6><<<grid, threadsPerBlock, sharedBytes>>>(first, count, deviceOffsets, offsetCount,
					highOffset, deviceCount, deviceResults, resultCapacity);
			if (CheckCuda(cudaGetLastError(), "launch CUDA search kernel")) return -1;
			unsigned found;
			if (CheckCuda(cudaMemcpy(&found, deviceCount, sizeof(found), cudaMemcpyDeviceToHost),
				"complete CUDA search and read result count")) return -1;
			if (found > INT_MAX - results.size()) return CudaError("Too many CUDA results for the result API.");
			if (found > resultCapacity)
			{
				if (ReserveResults(std::max(32u, found))) return -1;
				continue; // Re-run this bounded kernel so all matches are returned.
			}
			if (!found) return 0;
			const auto start = results.size();
			results.resize(start + found);
			return CheckCuda(cudaMemcpy(results.data() + start, deviceResults, found * sizeof(_u64),
				cudaMemcpyDeviceToHost), "read CUDA search results");
		}
	}
}

int UploadCudaInput(const CudaInput& input, const _u64* offsets, unsigned offsetCount)
{
	if (!deviceOffsets && CheckCuda(cudaMalloc(&deviceOffsets, (1u << 14) * sizeof(_u64)), "allocate CUDA seed offsets"))
		return -1;
	if (!deviceCount && CheckCuda(cudaMalloc(&deviceCount, sizeof(*deviceCount)), "allocate CUDA result count"))
		return -1;
	if (CheckCuda(cudaMemcpyToSymbol(conditions, &input, sizeof(input)), "upload CUDA search conditions")) return -1;
	return CheckCuda(cudaMemcpy(deviceOffsets, offsets, offsetCount * sizeof(_u64), cudaMemcpyHostToDevice),
		"upload CUDA seed offsets");
}

int RunCudaPartition(int fixedIvs, _u32 first, _u32 count, int freeBits,
	const std::vector<ExceptionalSeed>& exceptional, CudaCancelCallback cancelled)
{
	const int lowBits = std::min(freeBits, 14);
	const unsigned offsetCount = 1u << lowBits;
	const _u64 highGroups = 1ull << (freeBits - lowBits);
	// Bound each launch, including the default unsplit partition on Windows display adapters.
	// At most 2^28 candidate seeds per launch also prevents the atomic count overflowing.
	const _u32 batchSize = std::min(1u << 21, 1u << (28 - lowBits));
	try
	{
		for (_u64 group = 0; group < highGroups; ++group)
		{
			_u64 highOffset = 0;
			for (int bit = lowBits; bit < freeBits; ++bit)
				if ((group >> (bit - lowBits)) & 1) highOffset ^= GetFreeBitOffset(bit);
			for (_u32 scanned = 0; scanned < count; )
			{
				const _u32 batch = std::min(batchSize, count - scanned);
				const int status = Launch(fixedIvs, first + scanned, batch, offsetCount, highOffset, cancelled);
				if (status != 0)
				{
					results.clear();
					return status;
				}
				scanned += batch;
			}
		}
		if (cancelled && cancelled())
		{
			results.clear();
			return 1;
		}
		for (const auto& match : exceptional)
		{
			if (match.parameter < first || match.parameter >= first + count) continue;
			if (results.size() == INT_MAX)
			{
				results.clear();
				return CudaError("Too many CUDA results for the result API.");
			}
			results.push_back(match.seed);
		}
	}
	catch (const std::exception&)
	{
		results.clear();
		return CudaError("Unable to allocate the host result buffer.");
	}
	return 0;
}

int GetResultCount() { return static_cast<int>(results.size()); }

_u64 GetResult(int index)
{
	if (index < 0 || static_cast<size_t>(index) >= results.size()) return 0;
	return results[index];
}

void ClearCudaResults() { results.clear(); }

int ReleaseCudaResources()
{
	cudaError_t firstError = cudaSuccess;
	for (void* allocation : {static_cast<void*>(deviceResults), static_cast<void*>(deviceCount),
		static_cast<void*>(deviceOffsets)})
	{
		if (allocation)
		{
			const auto error = cudaFree(allocation);
			if (firstError == cudaSuccess) firstError = error;
		}
	}
	deviceResults = nullptr;
	deviceCount = nullptr;
	deviceOffsets = nullptr;
	resultCapacity = 0;
	std::vector<_u64>().swap(results);
	return CheckCuda(firstError, "release CUDA search resources");
}
