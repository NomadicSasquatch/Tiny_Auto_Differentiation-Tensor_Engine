#include "graph.h"

// graph capacity is hardcoded to a small value initially first, reinitialisation is done through realloc if size >= capacity
void graph_init(Graph* graph, Arena* arena) {
    if(!graph) {
        fatal("graph_init: Graph is not allocated");
    }
    if(!arena) {
        fatal("graph_init: Arena is not allocated");
    }

    graph->arena = arena;
    graph->size = 0;
    graph->capacity = 16;
    graph->nodes = arena_alloc(arena, graph->capacity * sizeof(Node*), alignof(Node*));
}

// this part is a little sus, since there is no check with the arena at all
static void graph_size_validity_check(Graph* graph) {
    if(graph->size < graph->capacity) {
        return;
    }

    size_t new_capacity = (graph->capacity == 0)? 16 : 2 * graph->capacity;
    Node** new_nodes = arena_alloc(graph->arena, new_capacity * sizeof(Node*), alignof(Node*));

    if(graph->size > 0 && graph->nodes) {
        memcpy(new_nodes, graph->nodes, graph->size * sizeof(Node*));
    }

    graph->capacity = new_capacity;
    graph->nodes = new_nodes;
}

static int ptr_in_arena(const Arena* arena, const void* p) {
    if(!arena || !arena->base) {
        printf("ptr_in_arena: Arena is not allocated.");
        return 0;
    }

    uintptr_t start = (uintptr_t) arena->base;
    uintptr_t end = (uintptr_t) arena->curr;
    uintptr_t curr = (uintptr_t) p;

    return (curr >= start && curr< end);
}

void graph_free(Graph* graph) {
    if(!graph) {
        return;
    }

    memset(graph, 0, sizeof(*graph));
}

Node* graph_add_input(Graph* graph, Tensor* tensor) {
    if(!graph || !tensor) {
        printf("graph_add_input: graph/tensor is not initialised.");
        return NULL;
    }
    // NOTE: Lowkey why is there a check of the raw graph before the actual allocation of new elements into arena? Check for more or all isntances of graph_size_validity_check
    graph_size_validity_check(graph);
    Node* node = arena_alloc(graph->arena, sizeof(Node), alignof(Node));
    memset(node, 0, sizeof(Node));

    node->operation = OP_INPUT;
    node->out = tensor;
    node->inputs = NULL;
    node->n_input = 0;
    node->topo_index = (int) graph->size;

    graph->nodes[graph->size++] = node;
    node->users = NULL;

    return node;
}

static void ensure_same_shape(const Tensor* a, const Tensor* b) {
    if(a->ndim != b->ndim) {
        fatal("shape mismatch: %d ndim of left arg tensor vs %d ndim of right arg tensor", a->ndim, b->ndim);
    }

    for(int i = 0; i < a->ndim; i++) {
        if(a->shape[i] != b->shape[i]) {
            fatal("shape mismatch at dim %d: %d ndim of left arg tensor vs %d ndim of right arg tensor", i, a->ndim, b->ndim);
        }
    }
}

static Tensor* infer_and_alloc_output(Graph* graph, Op op, int n_inputs, Node** inputs) {
    if(!graph) {
        fatal("infer_and_alloc_output cannot run: graph is NULL");
    }
    if(!graph->arena) {
        fatal("infer_and_alloc_output cannot run: arena is NULL");
    }

    Tensor* A = inputs[0]->out;
    Tensor* B = NULL;
    if(n_inputs == 2) B = inputs[1]->out;

    if(op == OP_ADD || op == OP_MUL || op == OP_SUB) {
        if(n_inputs != 2) {
            fatal("infer_and_alloc_output: 2 Inputs is expected, but %d inputs received", n_inputs);
        }
        ensure_same_shape(A, B);

        return tensor_new(graph->arena, A->ndim, A->shape);
    }
    else if(op == OP_MATMUL) {
        if(n_inputs != 2) {
            fatal("infer_and_alloc_output: 2 Inputs is expected, but %d inputs received", n_inputs);
        }
        if(A->ndim != 2 || B->ndim !=2) {
            fatal("infer_and_alloc_output cannot run: matmul must involve 2 dimensional tensors");
        }

        int64_t ad1 = A->shape[0], ad2 = A->shape[1];
        int64_t bd1 = B->shape[0], bd2 = B->shape[1];

        if(ad2 != bd1) {
            fatal("infer_and_alloc_output cannot run: matmul shape mismatch, %d vs %d", ad2, bd1);
        }

        int64_t output_shape[2] = {ad1, bd2};
        
        return tensor_new(graph->arena, 2, output_shape);
    }
    if (op == OP_RELU || op == OP_SOFTMAX || op == OP_SIGMOID || op == OP_TANH) {
        if (n_inputs != 1) {
            fatal("infer_and_alloc_output: unary op expects 1 input (got %d)", n_inputs);
        }
        return tensor_new(graph->arena, A->ndim, A->shape);
    }

    fatal("infer_and_alloc_output cannot run: OP type index (%d) is not supported", (int) op);

    return NULL;
}

Node* add_node(Graph* graph, Op op, int n_inputs, Node** inputs) {
    if(!graph || !inputs) {
        printf("add_node: graph/inputs is not initialised.");
        return NULL;
    }
    if(n_inputs <= 0) fatal("add_node: n_inputs must be > 0");
    if(op == OP_INPUT) fatal("add_node: OP_INPUT is reserved for leaves");

    graph_size_validity_check(graph);

    Node* output_node = arena_alloc(graph->arena, sizeof(Node), alignof(Node));
    memset(output_node, 0, sizeof(Node));

    output_node->operation = op;
    output_node->n_input = n_inputs;
    output_node->inputs = arena_alloc(graph->arena, (size_t) n_inputs * sizeof(Node*), alignof(Node*));

    for(int i = 0; i < n_inputs; i++) {
        output_node->inputs[i] = inputs[i];
        
        // For each input, we are constructing the order - ie putting the output node as a child in the dependency graph of every input that is found for this node
        NodeUse* user = arena_alloc(graph->arena, sizeof(NodeUse), alignof(NodeUse));
        user->user = output_node;
        user->next = inputs[i]->users;
        inputs[i]->users = user;
    }

    output_node->out = infer_and_alloc_output(graph, op, n_inputs, inputs);
    output_node->topo_index = (int) graph->size;
    graph->nodes[graph->size++] = output_node;

    return output_node;
}

// can consider to sort the order within the graph and not have another allocated space
void topological_sort(Graph* graph, Node*** output_order, size_t* total_outputs) {
    if(!graph || !output_order || !total_outputs) {
        printf("topological sort error: one of the inputs is NULL");

        return;
    }

    size_t total_nodes = graph->size;
    size_t order_idx = 0;
    Node** order = arena_alloc(graph->arena, total_nodes * sizeof(Node*), alignof(Node*));
    
    int* in_degree = arena_alloc(graph->arena, total_nodes * sizeof(int), alignof(int));
    memset(in_degree, 0, total_nodes * sizeof(int));

    size_t head = 0, tail = 0;
    Node** queue = arena_alloc(graph->arena, total_nodes * sizeof(Node*), alignof(Node*));
    
    for(size_t i = 0; i < total_nodes; i++) {
        graph->nodes[i]->topo_index = (int) i;

        Node* tmp_node = graph->nodes[i];
        in_degree[i] = tmp_node->n_input;
    }

    for(size_t i = 0; i < total_nodes; i++) {
        if(in_degree[i] == 0) {
            queue[tail++] = graph->nodes[i];
        }
    }

    while(head < tail) {
        Node* src_node = queue[head++];
        order[order_idx++] = src_node;

        for(NodeUse* u = src_node->users; u; u = u->next) {
            Node* child = u->user;
            const size_t idx = child->topo_index;

            if (idx >= total_nodes) {
                fatal("topological_sort: topo_index out of bounds");
            }
            if(--in_degree[idx] == 0) {
                queue[tail++] = child;
            }
        }
    }

    if(order_idx != total_nodes) {
        fatal("topological sort cannot run: graph has a cycle or disconnected nodes");
    }

    *output_order = order;
    *total_outputs = total_nodes;
}

// consider sorted graph order
void graph_forward_pass(Node* const* order, size_t order_size) {
    if (!order && order_size != 0) {
        fatal("graph_forward_pass: order is NULL");
    }

    for (size_t i = 0; i < order_size; i++) {
        Node* curr_node = order[i];
        if (curr_node->operation == OP_INPUT) {
            continue;
        }

        const OpKernel* k = get_opkernel(curr_node->operation);
        if (!k || !k->forward) {
            fatal("graph_forward_pass cannot run: missing forward kernel for op %d", (int)curr_node->operation);
        }

        k->forward(curr_node);
    }
}

// Make sure that there is something to propagate
void ensure_grad(Arena* arena, Tensor* tensor) {
    if (!tensor) return;
    if (!tensor->grad) {
        if (!arena) {
            fatal("ensure_grad cannot run: arena is NULL");
        }
        tensor->grad = tensor_zeroes_like(arena, tensor);
    }
}

void graph_ensure_grad(Graph* graph, Tensor* tensor) {
    if (!tensor) return;
    if (tensor->grad) return;

    if (ptr_in_arena(graph->arena, tensor)) {
        tensor->grad = tensor_zeroes_like(graph->arena, tensor);
        return;
    }

    // If we get here, theres probably a parameter tensor living in a persistent arena, allocating its grad in the scratch arena would leave a dangling pointer after arena_reset().
    fatal("graph_backward: encountered a non-graph tensor with grad==NULL.");
}

// Consider sorted graph order
// Loss param is the output loss scalar
void graph_backward_pass(Graph* graph, Node* const* order, size_t order_size, Tensor* loss) {
    if(!graph || !order || !loss) {
        fatal("graph_backward_pass cannot run: input is NULL");
    }

    if(!loss->grad) {
        if(total_elems(loss) != 1) {
            fatal("graph_backward_pass: vector input needs an upstream gradient");
        }

        graph_ensure_grad(graph, loss);
        loss->grad->data[0] = 1.0f;
    }

    for(size_t i = order_size; i >= 0; i--) {
        Node* node = order[i - 1];

        if(node->operation == OP_INPUT) {
            continue;
        }

        graph_ensure_grad(graph, node->out);
        // Again, this loop considers the possibility that there are more than one inputs per node, but now everything is hard coded to 2 inputs, since fused kernels are not considered
        for(int j = 0; j < node->n_input; j++) {
            graph_ensure_grad(graph, node->inputs[j]->out);
        }

        const OpKernel* curr_opp = get_opkernel(node->operation);
        if(!curr_opp) {
            fatal("graph_backward_pass cannot run: op is out of bounds/not registered, op index: %d", (int) node->operation);
        }
        if(!curr_opp->backward) {
            fatal("graph_backward_pass cannot run: op backpropagation is missing, op index: %d", (int) node->operation);
        }

        curr_opp->backward(node);
    }
}

// void graph_optimiser_pass(Graph* graph, Node** order, size_t order_size, Optimiser optimiser_type) {
//     if(!graph || !order) {
//         fatal("graph_optimiser_pass cannot run: input is NULL");
//     }

//     for(size_t i = order_size - 1; i >= 0; i--) {
//         Node* node = order[i];

        
//     }
// }

#ifdef DGRAPH_SELFTEST_MAIN
#include "op.h"

int main() {


    return 0;
}
#endif
