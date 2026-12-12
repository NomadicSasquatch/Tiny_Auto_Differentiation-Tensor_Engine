#include "dataset.h"
#include "graph.h"
#include "arena.h"
#include "model.h"
#include "nn.h"
// there is no need for optim (actually how do we do BGD or mini BGD)

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// NOTE: Kind of ditched the dataset struct, maybe could add a load_dataset kind of logic

enum { WIDTH = 28, PIXELS = WIDTH * WIDTH, CLASSES = 10 };
_Static_assert(SIZE_MAX / PIXELS >= 60000, "MNIST requires larger size_t");

typedef struct {
	int count;
	unsigned char* images;
	unsigned char* labels;
} Mnist;

static FILE* open_idx(const char* directory, const char* name) {
	char path[4096];
	int length = snprintf(path, sizeof(path), "%s/%s", directory, name);

	if(length < 0 || (size_t) length >= sizeof(path)) {
		fatal("Idx path is too long %s/%s", directory, path);
	}

	FILE* file = fopen(path, "rb");

	if(!file) {
		fatal("file cannot be opened %s: %s", path, strerror(errno));
	}

	return file;
}






