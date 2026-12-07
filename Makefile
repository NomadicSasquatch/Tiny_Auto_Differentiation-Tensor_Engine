CC := gcc
CFLAGS := -std=c11 -Wall -Wextra -Werror -g -O2
CPPFLAGS := -Iinclude
LDLIBS := -lm

OBJDIR := build/obj
BINDIR := build/bin

CORE_SRCS := \
  src/core/arena.c src/core/graph.c src/core/prob_helper.c \
  src/core/op.c src/core/tensor.c src/core/utils.c

DATA_SRCS := src/data/dataset.c
NN_SRCS := src/nn/loss.c src/nn/nn.c src/nn/optim.c

OPS_SRCS = \
  src/ops/add.c src/ops/matmul.c src/ops/mul.c \
  src/ops/relu.c src/ops/softmax.c src/ops/sub.c

LIB_SRCS := $(CORE_SRCS) $(DATA_SRCS) $(NN_SRCS) $(OPS_SRCS)
TRAIN_SRC := src/model/train.c

TRAIN_OBJS := $(patsubst %.c,$(OBJDIR)/%.o,$(LIB_SRCS) $(TRAIN_SRC))

.PHONY: all clean run selftest-arena selftest-tensor selftest-registry selftest-add selftest-sub selftest-mul selftest-matmul selftest-relu selftest-softmax

all: $(BINDIR)/train

# generic object build rule (keeps directory structure under build/obj/)
$(OBJDIR)/%.o: %.c $(wildcard include/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BINDIR)/train: $(TRAIN_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(TRAIN_OBJS) -o $@ $(LDLIBS)

run: $(BINDIR)/train
	./$(BINDIR)/train $(ARGS)

clean:
	rm -rf build

# self smoketests compile the SAME .c as a standalone program in the guarded main blokcs
selftest-utils: $(BINDIR)/utils_selftest
	@./$(BINDIR)/utils_selftest; status=$$?; test $$status -eq 1

$(BINDIR)/utils_selftest: src/core/utils.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DUTILS_SELFTEST_MAIN $< -o $@


selftest-arena: $(BINDIR)/arena_selftest
	./$(BINDIR)/arena_selftest

$(BINDIR)/arena_selftest: src/core/arena.c src/core/utils.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DARENA_SELFTEST_MAIN $^ -o $@


selftest-tensor: $(BINDIR)/tensor_selftest
	./$(BINDIR)/tensor_selftest

$(BINDIR)/tensor_selftest: src/core/tensor.c src/core/arena.c src/core/utils.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DTENSOR_SELFTEST_MAIN $^ -o $@

selftest-graph: check

# better way to aggregate? OPS START
selftest-add: $(BINDIR)/add_selftest
	./$(BINDIR)/add_selftest

$(BINDIR)/add_selftest: src/ops/add.c src/core/tensor.c src/core/arena.c src/core/utils.c src/core/op.c src/core/graph.c src/core/tester.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DADD_SELFTEST_MAIN $^ -o $@ $(LDLIBS)

selftest-sub: $(BINDIR)/sub_selftest
	./$(BINDIR)/sub_selftest
 
$(BINDIR)/sub_selftest: src/ops/sub.c src/core/tensor.c src/core/arena.c src/core/utils.c src/core/op.c src/core/graph.c src/core/tester.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DSUB_SELFTEST_MAIN $^ -o $@ $(LDLIBS)

selftest-mul: $(BINDIR)/mul_selftest
	./$(BINDIR)/mul_selftest

$(BINDIR)/mul_selftest: src/ops/mul.c src/core/tensor.c src/core/arena.c src/core/utils.c src/core/op.c src/core/graph.c src/core/tester.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMUL_SELFTEST_MAIN $^ -o $@ $(LDLIBS)

selftest-matmul: $(BINDIR)/matmul_selftest
	./$(BINDIR)/matmul_selftest

$(BINDIR)/matmul_selftest: src/ops/matmul.c src/core/tensor.c src/core/arena.c src/core/utils.c src/core/op.c src/core/graph.c src/core/tester.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DMATMUL_SELFTEST_MAIN $^ -o $@ $(LDLIBS)

selftest-relu: $(BINDIR)/relu_selftest
	./$(BINDIR)/relu_selftest

$(BINDIR)/relu_selftest: src/ops/relu.c src/core/tensor.c src/core/arena.c src/core/utils.c src/core/op.c src/core/graph.c src/core/tester.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DRELU_SELFTEST_MAIN $^ -o $@ $(LDLIBS)

selftest-softmax: $(BINDIR)/softmax_selftest
	./$(BINDIR)/softmax_selftest

$(BINDIR)/softmax_selftest: src/ops/softmax.c src/core/tensor.c src/core/arena.c src/core/utils.c src/core/op.c src/core/graph.c src/core/tester.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -DSOFTMAX_SELFTEST_MAIN $^ -o $@ $(LDLIBS)

selftest-registry: \
	selftest-add \
	selftest-sub \
	selftest-mul \
	selftest-matmul \
	selftest-relu \
	selftest-softmax
# OPS END

.PHONY: check

check: $(BIN_DIR)/training_test
	./$(BIN_DIR)/training_test

$(BIN_DIR)/training_test: tests/test_training.c $(LIB_SRCS) $(wildcard include/*.h)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) tests/test_training.c $(LIB_SRCS) -o $@ $(LDLIBS)
