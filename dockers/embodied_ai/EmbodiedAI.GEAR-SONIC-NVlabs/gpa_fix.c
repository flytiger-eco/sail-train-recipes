#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <unistd.h>
#include <stdint.h>
#include <string.h>

/* PPU CUDA compatibility wrapper; see the recipe change table. */
typedef int (*gpa_t)(const char *, void **, uint32_t, uint64_t, void **);
typedef void *(*dlsym_t)(void *, const char *);

static gpa_t real_gpa;
static dlsym_t real_dlsym;
static int inited = 0;

static int gpa_wrapper(const char *name, void **pfn, uint32_t version,
                       uint64_t flags, void **driverEntryPoint) {
    if (!real_gpa) {
        dprintf(2, "[GPAFIX] real cuGetProcAddress not captured yet\n");
        if (pfn) *pfn = NULL;
        return 500;
    }
    int rc = real_gpa(name, pfn, version, flags, driverEntryPoint);
    if (rc == 0 && pfn && *pfn == NULL) {
        dprintf(2, "[GPAFIX] name=\"%s\" ver=%u rc=0 pfn=NULL -> fix rc=500\n",
                name ? name : "(null)", version);
        return 500;
    }
    if (rc == 0 && pfn && name && *pfn != NULL &&
        (strcmp(name, "cuGetProcAddress") == 0 ||
         strcmp(name, "cuGetProcAddress_v2") == 0)) {
        dprintf(2, "[GPAFIX] self-ref name=\"%s\" -> wrapper\n", name);
        *pfn = (void *)&gpa_wrapper;
    }
    return rc;
}

static void init(void) {
    if (!inited) {
        inited = 1;
        real_dlsym = (dlsym_t)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
        dprintf(2, "[GPAFIX] ready\n");
    }
}

void *dlsym(void *handle, const char *name) {
    init();
    void *res = real_dlsym(handle, name);
    if (res && name && (strcmp(name, "cuGetProcAddress") == 0 ||
                        strcmp(name, "cuGetProcAddress_v2") == 0)) {
        if (!real_gpa) real_gpa = (gpa_t)res;
        dprintf(2, "[GPAFIX] hook %s handle=%p real=%p\n", name, handle, res);
        res = (void *)&gpa_wrapper;
    }
    return res;
}
