// The UI can query a CPU-only build before offering CUDA searches.
extern "C" __declspec(dllexport) int GetCudaDeviceCount()
{
    return 0;
}
