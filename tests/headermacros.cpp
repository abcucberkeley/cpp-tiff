// The public GPU header behind the macros of X11's headers, which a program may include first: it must compile (built into
// lenderFormTest, whose build fails otherwise)
#define None 0L
#define Always 2
#define Status int
#define Bool int
#define Success 0
#include "gpureadtiff.h"

static_assert(GpuTiffScratch::NoReason == 0 && GpuTiffScratch::AskAlways == 1, "the values are part of the interface");
