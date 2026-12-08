#define _POSIX_C_SOURCE 200809L
#include "dataset.h"
#include "probhelper.h"
#include "arena.h"


void generate_dataset(Dataset* dataset, Arena* arena, int data_dims, int num_data_points, int num_classes, DatasetShape type, uint32_t* state) {
    dataset->num_classes = num_classes;
    dataset->num_data_points = num_data_points;
    dataset->data_dims = data_dims;
    int64_t total_points = (int64_t) num_classes * num_data_points * data_dims;
    // We set the class datapoints to be of simulating type num_classes X num_data_points * data_dims
    dataset->class_dpoints = arena_alloc(arena, sizeof(float) * (size_t) total_points, alignof(float));
    
    int64_t shape[3] = { num_classes, num_data_points, data_dims };
    memcpy(dataset->shape, shape, sizeof(shape));

    dataset->stride[2] = 1;
    dataset->stride[1] = dataset->stride[2] * dataset->shape[2];
    dataset->stride[0] = dataset->stride[1] * dataset->shape[1];

    if(type == DATA_XOR) {

    }
    else if(type == DATA_TMOONS) {

    }
    else if(type == DATA_SPIRAL) {
        // TODO: We only take 2D for now (3D 1 for class)? dims are [class x data_dims]
        if(data_dims != 2) {
            printf("DATA_SPIRAL only allows for 2D plane!");
            
            return;
        }

        // Rotations and std hardcoded for now - for future improvements (or not)
        float rotations = 1.0f;
        float noise_std = 0.2f;
 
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

                size_t tmp_idx = ((size_t) i * num_data_points + j) * data_dims;
                dataset->class_dpoints[tmp_idx] = x;
                dataset->class_dpoints[tmp_idx + 1] = y;
            }
        }
    }
    else if(type == DATA_FPETALS) {

    }
    else {
        fatal("generate_dataset cannot run: unkown dataset type %d", (int) type);
    }
}

void plot_dataset(Dataset* dataset) {
    FILE *gp = popen("gnuplot -persistent", "w");

    if (!gp) {
        perror("popen");
        return;
    }

    fprintf(gp, "set title 'Samples by class'\n");
    fprintf(gp, "set xlabel 'Feature %d'\n", 1);
    fprintf(gp, "set ylabel 'Feature %d'\n", 1);

    /* Declare one inline dataset per class. */
    fprintf(gp, "plot ");
    for (int c = 0; c < dataset->num_classes; ++c) {
        fprintf(gp, "%s'-' using 1:2 with points title 'Class %d'",
                c == 0 ? "" : ", ", c);
    }
    fprintf(gp, "\n");

    /* Supply the datasets in the same order as the plot command. */
    for (int i = 0; i < dataset->num_classes; ++i) {
        for (int j = 0; j < dataset->num_data_points; ++j) {
            size_t tmp_idx = ((size_t) i * dataset->num_data_points + j) * dataset->data_dims;
            fprintf(gp, "%.17g %.17g\n", dataset->class_dpoints[tmp_idx], dataset->class_dpoints[tmp_idx+1]); 
        }
        fprintf(gp, "e\n");
    }

    int write_failed = fflush(gp) == EOF || ferror(gp);
    int status = pclose(gp);

    if (write_failed || status != 0) {
        fprintf(stderr, "Failed to send the plot to gnuplot or run it\n");
        return;
    }

    return;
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
