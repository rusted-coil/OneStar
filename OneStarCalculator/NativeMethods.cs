using System;
using System.Runtime.InteropServices;

namespace OneStarCalculator
{
    internal static class NativeMethods
    {
        private const string Library = "OneStarCalculatorLib.dll";

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void InitializeConstData();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void Prepare(int rerolls);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void PrepareSix(int rerolls);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void Set12Condition(int index, int hp, int atk, int def, int spa, int spd, int spe,
            int ability, int nature, int natureTableId, int characteristic,
            [MarshalAs(UnmanagedType.I1)] bool noGender, int abilityFlag, int flawlessIvs);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void Set35Condition(int index, int hp, int atk, int def, int spa, int spd, int spe,
            int ability, int nature, int natureTableId, int characteristic,
            [MarshalAs(UnmanagedType.I1)] bool noGender, int abilityFlag, int flawlessIvs);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SetCudaCondition(int index, int hp, int atk, int def, int spa, int spd, int spe,
            int ability, int nature, int natureTableId, int characteristic,
            [MarshalAs(UnmanagedType.I1)] bool noGender, int abilityFlag, int flawlessIvs);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void SetTargetCondition5(int a, int b, int c, int d, int e);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern void SetTargetCondition6(int a, int b, int c, int d, int e, int f);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SetCudaTargetCondition5(int a, int b, int c, int d, int e);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SetCudaTargetCondition6(int a, int b, int c, int d, int e, int f);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SearchRange(uint begin, uint end, [Out] ulong[] results, int capacity, int firstOnly);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SearchSixRange(uint begin, uint end, [Out] ulong[] results, int capacity, int firstOnly);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int GetCudaDeviceCount();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern IntPtr GetCudaErrorMessage();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int CudaInitialize();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int CudaCalcInitialize();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int PrepareCuda(int rerolls);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SearchCuda(uint index, int partitionBits);

        [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
        internal delegate int CancellationProbe();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int SearchCudaCancelable(uint index, int partitionBits, CancellationProbe cancelled);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int GetResultCount();

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern ulong GetResult(int index);

        [DllImport(Library, CallingConvention = CallingConvention.Cdecl, ExactSpelling = true)]
        internal static extern int CudaCalcFinalize();
    }
}
