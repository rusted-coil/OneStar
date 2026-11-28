using System;
using System.Threading;

namespace OneStarCalculator
{
    public partial class SeedSearcher
    {
        // Configuration is copied on change, so a running search sees one consistent snapshot.
        private sealed class Setup
        {
            public readonly Action<Mode>[] Observations;
            public readonly int[] Target;

            public Setup(Action<Mode>[] observations = null, int[] target = null)
            {
                Observations = observations ?? new Action<Mode>[3];
                Target = target;
            }

            public Setup WithTarget(int[] ivs)
            {
                if (ivs == null || (ivs.Length != 5 && ivs.Length != 6) || Array.Exists(ivs, iv => iv < 0 || iv > 31))
                    throw new ArgumentException("Expected five or six IVs between 0 and 31.", nameof(ivs));
                return new Setup(Observations, (int[])ivs.Clone());
            }

            public Setup WithCondition(int index, int hp, int atk, int def, int spa, int spd, int spe,
                int ability, int nature, int natureTableId, int characteristic, bool noGender, int abilityFlag, int flawlessIvs,
                bool disableThird = false)
            {
                if (index < 0 || index >= Observations.Length) throw new ArgumentOutOfRangeException(nameof(index));
                var copy = (Action<Mode>[])Observations.Clone();
                if (disableThird) copy[2] = null;
                copy[index] = mode =>
                {
                    if (mode == Mode.Star12)
                        NativeMethods.Set12Condition(index, hp, atk, def, spa, spd, spe, ability, nature, natureTableId, characteristic, noGender, abilityFlag, flawlessIvs);
                    else if (mode == Mode.Cuda35)
                        CheckCuda(NativeMethods.SetCudaCondition(index, hp, atk, def, spa, spd, spe, ability, nature, natureTableId, characteristic, noGender, abilityFlag, flawlessIvs));
                    else
                        NativeMethods.Set35Condition(index, hp, atk, def, spa, spd, spe, ability, nature, natureTableId, characteristic, noGender, abilityFlag, flawlessIvs);
                };
                return new Setup(copy, Target);
            }

            public void Apply(Mode mode)
            {
                if (Observations[0] == null || Observations[1] == null || (mode != Mode.Star12 && Observations[2] == null))
                    throw new InvalidOperationException("Missing raid observations.");
                foreach (var observation in Observations)
                    observation?.Invoke(mode);
                if (mode == Mode.Star12) return;
                if (Target == null || (mode == Mode.Star35_5 && Target.Length != 5) || (mode == Mode.Star35_6 && Target.Length != 6))
                    throw new InvalidOperationException("Missing or incompatible target IVs.");
                var v = Target;
                if (mode == Mode.Cuda35)
                    CheckCuda(v.Length == 5 ? NativeMethods.SetCudaTargetCondition5(v[0], v[1], v[2], v[3], v[4])
                                            : NativeMethods.SetCudaTargetCondition6(v[0], v[1], v[2], v[3], v[4], v[5]));
                else if (v.Length == 5)
                    NativeMethods.SetTargetCondition5(v[0], v[1], v[2], v[3], v[4]);
                else
                    NativeMethods.SetTargetCondition6(v[0], v[1], v[2], v[3], v[4], v[5]);
            }
        }

        private readonly object setupLock = new object();
        private volatile Setup setup;

        public void SetCondition(int index, int hp, int atk, int def, int spa, int spd, int spe,
            int ability, int nature, int natureTableId, int characteristic, bool noGender, int abilityFlag, int flawlessIvs)
        {
            lock (setupLock)
                setup = (setup ?? new Setup()).WithCondition(index, hp, atk, def, spa, spd, spe, ability, nature, natureTableId, characteristic, noGender, abilityFlag, flawlessIvs);
        }

        public void SetTargetCondition(params int[] ivs)
        {
            lock (setupLock)
                setup = (setup ?? new Setup()).WithTarget(ivs);
        }

        // Original static API. Its configuration follows the caller into Task.Run without
        // touching the shared native solver until Calculate acquires the search gate.
        private static readonly AsyncLocal<Setup> Legacy12 = new AsyncLocal<Setup>();
        private static readonly AsyncLocal<Setup> Legacy35 = new AsyncLocal<Setup>();
        private static readonly AsyncLocal<Setup> LegacyGpu = new AsyncLocal<Setup>();

        public static void Set12Condition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5,
            int ability, int nature, int natureTableId, int characteristic, bool noGender, int abilityFlag, int flawlessIvs)
        {
            var previous = Legacy12.Value ?? new Setup();
            Legacy12.Value = previous.WithCondition(index, iv0, iv1, iv2, iv3, iv4, iv5, ability, nature,
                natureTableId, characteristic, noGender, abilityFlag, flawlessIvs, disableThird: index != 2);
        }

        public static void Set35Condition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5,
            int ability, int nature, int natureTableId, int characteristic, bool noGender, int abilityFlag, int flawlessIvs)
        {
            var previous = Legacy35.Value ?? new Setup();
            Legacy35.Value = previous.WithCondition(index, iv0, iv1, iv2, iv3, iv4, iv5, ability, nature, natureTableId, characteristic, noGender, abilityFlag, flawlessIvs);
        }

        public static void SetCudaCondition(int index, int iv0, int iv1, int iv2, int iv3, int iv4, int iv5,
            int ability, int nature, int natureTableId, int characteristic, bool noGender, int abilityFlag, int flawlessIvs)
        {
            var previous = LegacyGpu.Value ?? new Setup();
            LegacyGpu.Value = previous.WithCondition(index, iv0, iv1, iv2, iv3, iv4, iv5, ability, nature, natureTableId, characteristic, noGender, abilityFlag, flawlessIvs);
        }

        public static void SetTargetCondition5(int iv1, int iv2, int iv3, int iv4, int iv5)
        {
            Legacy35.Value = (Legacy35.Value ?? new Setup()).WithTarget(new[] { iv1, iv2, iv3, iv4, iv5 });
        }

        public static void SetTargetCondition6(int iv1, int iv2, int iv3, int iv4, int iv5, int iv6)
        {
            Legacy35.Value = (Legacy35.Value ?? new Setup()).WithTarget(new[] { iv1, iv2, iv3, iv4, iv5, iv6 });
        }

        public static void SetCudaTargetCondition5(int iv1, int iv2, int iv3, int iv4, int iv5)
        {
            LegacyGpu.Value = (LegacyGpu.Value ?? new Setup()).WithTarget(new[] { iv1, iv2, iv3, iv4, iv5 });
        }

        public static void SetCudaTargetCondition6(int iv1, int iv2, int iv3, int iv4, int iv5, int iv6)
        {
            LegacyGpu.Value = (LegacyGpu.Value ?? new Setup()).WithTarget(new[] { iv1, iv2, iv3, iv4, iv5, iv6 });
        }

        public static void CudaInitialize() { LegacyGpu.Value = new Setup(); }
        public static void CudaFinalize() { LegacyGpu.Value = null; }
    }
}
