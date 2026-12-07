#ifndef MODEL_H
#define MODEL_H

#include "nn.h"
#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void run_train(const MLP* nn);
void run_inference(const MLP* nn);


static void model_write(FILE* f, const void* data, size_t size, size_t count) {
    if(fwrite(data, size, count, f) != count) {
        fatal("save_model: write failed length check");
    }
}

static void model_read(FILE* f, void* data, size_t size, size_t count) {
    if(fread(data, size, count, f) != count) {
        fatal("load_model: read failed length check");
    }
}

// TODO: Probably should have some kind of checks for whether the model that we are trying to save is valid, ie number of layers, shape mismatches etc
static void save_model(const char* file_path, const MLP* nn) {
    FILE* f = fopen(file_path, "wb");
    if(!f) {
        fatal("save_model: failed to open %s", file_path);
    }

    const char header[8] = "TMLP001";
    model_write(f, header, 1, 8);
    model_write(f, &nn->layers, sizeof(int), 1);
    model_write(f, &nn->hidden_activation, sizeof(Activation), 1);

    for(int l = 0; l < nn->num_layers; l++) {
        Linear* layer = &nn->layers[l];
        Tensor* W = layer->weight;
        Tensor* b = layer->bias;

        int64_t w0 = W->shape[0], w1 = W->shape[1];
        int64_t b0 = b->shape[0], b1 = b->shape[1];

        model_write(f, &w0, sizeof(int64_t), 1);
        model_write(f, &w1, sizeof(int64_t), 1);
        model_write(f, W->data, sizeof(float), (size_t) (w0 * w1));

        model_write(f, &b0, sizeof(int64_t), 1);
        model_write(f, &b1, sizeof(int64_t), 1);
        model_write(f, b->data, sizeof(float), (size_t) (b0 * b1));
    }

    if(fclose(f) != 0) {
        fatal("save_model: close failed");
    }
}

static void load_model(const char* file_path, MLP* nn, Arena* param_arena) {
    FILE* f = fopen(file_path, "rb");

    if(!f) {
        fatal("load_model: failed to open %s", file_path);
    }

    char header[8];
    model_read(f, header, 1, 8);
    
    if(memcmp(header, "TMLP001", 8) != 0) {
        fatal("load_model: mismatched/unsupported model/file header");
    }

    model_read(f, &nn->num_layers, sizeof(int), 1);
    model_read(f, &nn->hidden_activation, sizeof(Activation), 1);

    nn->layers = (Linear*) calloc((size_t) nn->num_layers, sizeof(Linear));

    if(!nn->layers) {
        fatal("load_model: calloc failed for nn->layers");
    }

    for(int l = 0; l < nn->num_layers; l++) {
        Linear* layer = &nn->layers[l];
        int64_t w_shape[2], b_shape[2];

        model_read(f, w_shape, sizeof(int64_t), 2);

        layer->in_features = (size_t) w_shape[0];
        layer->out_features = (size_t) w_shape[1];
        layer->weight = tensor_new(param_arena, 2, w_shape);

        model_read(f, layer->weight->data, sizeof(float), total_elems(layer->weight));
        model_read(f, b_shape, sizeof(int64_t), 2);

        layer->bias = tensor_new(param_arena, 2, b_shape);

        model_read(f, layer->bias->data, sizeof(float), total_elems(layer->bias));

        layer->weight->grad = tensor_zeroes_like(param_arena, layer->weight);
        layer->bias->grad = tensor_zeroes_like(param_arena, layer->bias);

        for(size_t i = 0; i < total_elems(layer->weight); i++) {
            if(!isfinite(layer->weight->data[i])) {
                fatal("load_model: non finite weight");
            }
        }
        for(size_t i = 0; i < total_elems(layer->bias); i++) {
            if(!isfinite(layer->bias->data[i])) {
                fatal("load_model: non finite bias");
            }
        }
    }

    if(fgetc(f) != EOF || ferror(f)) {
        fatal("load_model: unexpected trailing data or read error");
    }

    fclose(f);
}

#endif
