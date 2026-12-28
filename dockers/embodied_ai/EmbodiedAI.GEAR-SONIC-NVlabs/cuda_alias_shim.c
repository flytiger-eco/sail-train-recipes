/* PPU CUDA compatibility wrapper; see the recipe change table. */
#include <stddef.h>

typedef struct cudaDeviceProp cudaDeviceProp;
typedef struct cudaGraph_st* cudaGraph_t;
typedef struct CUstream_st* cudaStream_t;
enum cudaStreamCaptureStatus { CAPTURE_STATUS_NONE = 0 };

int cudaGetDeviceProperties(struct cudaDeviceProp*, int);

int cudaGetDeviceProperties_v2(struct cudaDeviceProp* prop, int device) {
    return cudaGetDeviceProperties(prop, device);
}

int cudaStreamGetCaptureInfo(cudaStream_t, enum cudaStreamCaptureStatus*, cudaGraph_t*);

int cudaStreamGetCaptureInfo_v2(cudaStream_t stream, enum cudaStreamCaptureStatus* status,
                                cudaGraph_t* graph, unsigned long long* id,
                                cudaGraph_t* dependencies, size_t* numDependencies) {
    if (id) { *id = 0; }
    if (dependencies) { *dependencies = NULL; }
    if (numDependencies) { *numDependencies = 0; }
    return cudaStreamGetCaptureInfo(stream, status, graph);
}
