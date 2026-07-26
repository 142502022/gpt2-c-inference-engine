#ifndef WEIGHTS_H
#define WEIGHTS_H

#include "transformer.h"

/* Load all model weights */
void load_gpt2(GPT2 *m, const char *dir);

/* Free all allocated weights */
void free_gpt2(GPT2 *m);

#endif