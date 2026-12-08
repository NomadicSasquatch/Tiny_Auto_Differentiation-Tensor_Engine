#include "dataset.h"
#include "probhelper.h"
#include "arena.h"


void generate_dataset(Dataset* dataset, Arena* arena, int data_dims, int num_data_points, int num_classes, DatasetShape shape, uint32_t* state) {
    dataset->num_classes = num_classes;
    dataset->num_data_points = num_data_points;
    dataset->data_dims = data_dims;
    // We set the class datapoints to be of simulating shape num_classes X num_data_points * data_dims
    dataset->class_dpoints = arena_alloc(arena, sizeof(float) * (size_t) num_classes * num_data_points * data_dims, alignof(float));

    if(shape == DATA_XOR) {

    }
    else if(shape == DATA_TMOONS) {

    }
    else if(shape == DATA_SPIRAL) {
        // TODO: We only take 2D for now (3D 1 for class)? dims are [class x data_dims]
        if(data_dims != 2) {
            printf("DATA_SPIRAL only allows for 2D plane!");
            
            return;
        }

        // Rotations and std hardcoded for now - for future improvements (or not)
        float rotations = 0.1;
        float noise_std = 0.2;
 
        // t_max (double) max parameter value (controls spiral length ie how many turns), take it as [2 pi, 4 pi] 
        // b (double) radial scale (r = b*t), take it as [0.5, 1.5], with bigger b == more spacing between spirals == easier
        // offset helps with even turning angles per class
        
        double t_max = 2 * PI * rotations;
        double b = 1.0;
        for(int i = 0; i < dataset->num_classes; i++) {
            double offset = 2.0 * PI * (double) i / (double) num_classes;

            for(int j = 0; j < dataset->num_data_points; j++) {
                double t = t_max * rand_uniform01(state);
                double r = b * t;
                double theta = t + offset;

                double x = r * cos(theta);
                double y = r * sin(theta);

                x += rand_normal(state, 0, noise_std);
                y += rand_normal(state, 0, noise_std);

                // Pseudo row major strides (since 2 dim is hardcoded)
                // TODO: Change this to invovle the first dimension for the class idx
                size_t tmp_idx = ((size_t) i * num_data_points + j) + data_dims;
                dataset->class_dpoints[tmp_idx] = x;
                dataset->class_dpoints[tmp_idx + 1] = y;
            }
        }
    }
    else if(shape == DATA_FPETALS) {

    }
    else {
        fatal("generate_dataset cannot run: unkown dataset shape %d", (int) shape);
    }
}

void free_dataset(Dataset* dataset) {
    if(!dataset) {
        return;
    }

    dataset->class_dpoints = NULL;
    dataset->num_classes = 0;
    dataset->num_data_points = 0;
    // free arena
}

// Fisher-Yates shuffle, again like in pathfinder repo :^)
void shuffle_indexes(int* shuffle_arr, int arr_size, uint32_t* rng) {
    for(int i = arr_size - 1; i > 0; i--) {
        int j = (int)(rand_uniform01(rng) * (float)(i + 1));
        int tmp = shuffle_arr[i];
        shuffle_arr[i] = shuffle_arr[j];
        shuffle_arr[j] = tmp;
    }
}
