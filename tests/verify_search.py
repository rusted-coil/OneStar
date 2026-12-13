"""Check the CPU and optional CUDA search against independently generated Sword/Shield raids.

Example (64-bit Python on Windows):
    python tests/verify_search.py OneStar/bin/Release/x64/OneStarCalculatorLib.dll --gpu
    python tests/verify_search.py OneStar/bin/Release/x64-cpu/OneStarCalculatorLib.dll
"""

import argparse
import ctypes as ct
import random
from pathlib import Path
from typing import NamedTuple


DAY = 0x82A2B175229D6A5B
U64 = (1 << 64) - 1
RANDOM_SEED = 0xD638BD
CHARACTERISTIC_ORDER = (0, 1, 2, 5, 3, 4)  # HP, Attack, Defense, Speed, Sp. Atk, Sp. Def
NATURES = (tuple(range(25)), (3, 4, 2, 8, 9, 19, 22, 11, 13, 14, 0, 6, 24),
           (1, 5, 7, 10, 12, 15, 16, 17, 18, 20, 21, 23))


class Rules(NamedTuple):
    perfect: int
    ability_flag: int
    nature_table: int
    fixed_gender: bool


class Raid(NamedTuple):
    ivs: tuple
    ability: int
    nature: int
    characteristic: int


class Rng:
    def __init__(self, first, second=DAY):
        self.first = first & U64
        self.second = second

    def next(self):
        a, b = self.first, self.second
        output = (a + b) & U64
        b ^= a
        self.first = (((a << 24) | (a >> 40)) ^ b ^ (b << 16)) & U64
        self.second = ((b << 37) | (b >> 27)) & U64
        return output

    def below(self, limit):
        mask = (1 << (limit - 1).bit_length()) - 1
        while True:
            value = self.next() & mask
            if value < limit:
                return value


def generate(seed, rules, target_count=0):
    """Generate one complete observation and record the argument at the real IV position."""
    rng = Rng(seed)
    ec = rng.below(0xFFFFFFFF)
    rng.below(0xFFFFFFFF)  # OTID
    rng.below(0xFFFFFFFF)  # PID
    slots = set()
    draws = 0
    while len(slots) < rules.perfect:
        draws += 1
        slot = rng.next() & 7
        if slot < 6:
            slots.add(slot)

    trace = Rng(rng.first, rng.second)
    argument = 0
    target = []
    for _ in range(target_count):
        argument = (argument << 5) | (trace.second & 31)
        target.append(trace.below(32))

    ivs = tuple(31 if slot in slots else rng.below(32) for slot in range(6))
    ability = rules.ability_flag
    if ability >= 3:
        ability = rng.below(2 if ability == 3 else 3)
    if not rules.fixed_gender:
        rng.below(253)
    table = NATURES[rules.nature_table]
    nature = table[rng.below(len(table))]
    characteristic = ec % 6
    while ivs[CHARACTERISTIC_ORDER[characteristic]] != max(ivs):
        characteristic = (characteristic + 1) % 6
    return Raid(ivs, ability, nature, characteristic), draws - rules.perfect, argument, tuple(target)


def packets(seed, rules, length):
    return [generate(seed, rules[0], length), generate(seed, rules[1]), generate(seed + DAY, rules[2])]


class NativeSearch:
    def __init__(self, path, gpu):
        self.dll = ct.CDLL(str(path.resolve()))

        def bind(name, result, *args):
            method = getattr(self.dll, name)
            method.argtypes, method.restype = args, result
            return method

        register_args = [ct.c_int] * 11 + [ct.c_bool, ct.c_int, ct.c_int]
        self.set_cpu = bind("Set35Condition", None, *register_args)
        self.prepare_cpu = bind("PrepareSix", None, ct.c_int)
        self.search_cpu = bind("SearchSixRange", ct.c_int, ct.c_uint32, ct.c_uint32,
                               ct.POINTER(ct.c_uint64), ct.c_int, ct.c_int)
        self.cpu_targets = {n: bind("SetTargetCondition" + str(n), None, *([ct.c_int] * n)) for n in (5, 6)}
        self.gpu = gpu
        if gpu:
            if bind("GetCudaDeviceCount", ct.c_int)() <= 0:
                raise RuntimeError("No CUDA device available from the supplied DLL.")
            self.cuda_message = bind("GetCudaErrorMessage", ct.c_char_p)
            self.init_gpu = bind("CudaInitialize", ct.c_int)
            self.set_gpu = bind("SetCudaCondition", ct.c_int, *register_args)
            self.gpu_targets = {n: bind("SetCudaTargetCondition" + str(n), ct.c_int, *([ct.c_int] * n)) for n in (5, 6)}
            self.start_gpu = bind("CudaCalcInitialize", ct.c_int)
            self.prepare_gpu = bind("PrepareCuda", ct.c_int, ct.c_int)
            self.search_gpu = bind("SearchCuda", ct.c_int, ct.c_uint32, ct.c_int)
            self.count_gpu = bind("GetResultCount", ct.c_int)
            self.result_gpu = bind("GetResult", ct.c_uint64, ct.c_int)
            self.finish_gpu = bind("CudaCalcFinalize", ct.c_int)

    def check_cuda(self, status):
        if status != 0:
            raise RuntimeError(self.cuda_message().decode(errors="replace"))

    def cpu_results(self, rows, target, rerolls, begin):
        for row in rows:
            self.set_cpu(*row)
        self.cpu_targets[len(target)](*target)
        results = []
        for deviation in (rerolls, rerolls + 1):
            self.prepare_cpu(deviation)
            buffer = (ct.c_uint64 * 16)()
            count = self.search_cpu(begin, begin + 4, buffer, len(buffer), 0)
            if count > len(buffer):
                buffer = (ct.c_uint64 * count)()
                if self.search_cpu(begin, begin + 4, buffer, len(buffer), 0) != count:
                    raise RuntimeError("CPU count changed while fetching results.")
            if count < 0:
                raise RuntimeError("CPU search failed.")
            results.append(sorted(buffer[:count]))
        return results

    def gpu_results(self, rows, target, rerolls, begin):
        self.check_cuda(self.init_gpu())
        try:
            for row in rows:
                self.check_cuda(self.set_gpu(*row))
            self.check_cuda(self.gpu_targets[len(target)](*target))
            self.check_cuda(self.start_gpu())
            results = []
            for deviation in (rerolls, rerolls + 1):
                self.check_cuda(self.prepare_gpu(deviation))
                self.check_cuda(self.search_gpu(begin >> 2, 5 * len(target) - 2))
                results.append(sorted(self.result_gpu(i) for i in range(self.count_gpu())))
            return results
        finally:
            self.check_cuda(self.finish_gpu())


def verify(native, seed, rules, observations):
    expected = [entry[0] for entry in observations]
    _, rerolls, argument, target = observations[0]
    begin = argument & ~3
    rows = [(i, *raid.ivs, raid.ability, raid.nature, rule.nature_table, raid.characteristic,
             rule.fixed_gender, rule.ability_flag, rule.perfect) for i, (raid, rule) in enumerate(zip(expected, rules))]
    cpu = native.cpu_results(rows, target, rerolls, begin)
    if native.gpu and cpu != native.gpu_results(rows, target, rerolls, begin):
        raise ValueError("CPU and CUDA seed sets differ")
    if seed not in cpu[0] or seed in cpu[1]:
        raise ValueError("known seed missing or accepted with the wrong reroll count")
    for offset, matches in enumerate(cpu):
        if len(set(matches)) != len(matches):
            raise ValueError("duplicate seed returned")
        for match in matches:
            actual = packets(match, rules, len(target))
            _, found_rerolls, found_arg, found_target = actual[0]
            if ([entry[0] for entry in actual] != expected or found_rerolls != rerolls + offset
                    or found_target != target or not begin <= found_arg < begin + 4):
                raise ValueError(f"returned seed {match:016X} does not reproduce its observations or partition")
    return len(cpu[0]), len(cpu[1])


def run_cases(native, samples, zero_perfect):
    randomizer = random.Random(RANDOM_SEED)
    edges = [0, 1, 2, U64, U64 - DAY + 1, 0x00580CC7E32E1D38, 0x148CABA2]
    checked = positives = controls = 0
    sample = 0
    while checked < samples:
        seed = randomizer.getrandbits(64)
        if sample < len(edges):
            seed = edges[sample]
        elif sample % 16 in (0, 1):
            # Force the first raw EC of the first or following day to FFFFFFFF.
            seed = (seed & 0xFFFFFFFF00000000) | (0xDD6295A4 if sample % 16 == 0 else 0xBAC52B49)
        length = 5 + sample % 2
        perfect = 8 - length
        rules = [Rules(perfect, sample % 5, sample % 3, sample % 2 == 0),
                 Rules(randomizer.randint(perfect + 1, 6), randomizer.randrange(5),
                       randomizer.randrange(3), bool(randomizer.randrange(2))),
                 Rules(0 if zero_perfect else randomizer.randint(1, 6), randomizer.randrange(5),
                       randomizer.randrange(3), bool(randomizer.randrange(2)))]
        observations = packets(seed, rules, length)
        sample += 1
        # The UI's six characteristic phrases all describe maximum IVs congruent to 1 mod 5.
        if zero_perfect and max(observations[2][0].ivs) % 5 != 1:
            continue
        try:
            found, other = verify(native, seed, rules, observations)
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(f"seed={seed:016X}, rules={rules}, first={observations[0]}: {error}") from error
        positives += found
        controls += other
        checked += 1
    return positives, controls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path, help="built OneStarCalculatorLib.dll matching the bitness of Python")
    parser.add_argument("--gpu", action="store_true", help="also compare every seed with the CUDA partition")
    args = parser.parse_args()
    native = NativeSearch(args.dll, args.gpu)
    for samples, zero_perfect in ((256, False), (96, True)):
        positive, other = run_cases(native, samples, zero_perfect)
        mode = "zero guaranteed IVs on day 2" if zero_perfect else "one or more guaranteed IVs"
        print(f"{samples} {mode}: {positive} matching seeds, {other} matching the shifted reroll count; all verified.")
