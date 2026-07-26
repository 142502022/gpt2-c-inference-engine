CC       = gcc
CFLAGS   = -std=c99 -O2 -Wall -D_POSIX_C_SOURCE=199309L -Iinclude
LDFLAGS  = -lm -lpthread
UNAME_S  := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
LDFLAGS  += -lrt
endif

SRC_DIR   = src
BUILD_DIR = build

SRC    = $(wildcard $(SRC_DIR)/*.c)
OBJ    = $(patsubst $(SRC_DIR)/%.c, $(BUILD_DIR)/%.o, $(SRC))
TARGET = $(BUILD_DIR)/engine

PYTHON = python3
PORT   = 5001




all: $(TARGET)

$(TARGET): $(OBJ)
	$(CC) $(OBJ) -o $(TARGET) $(LDFLAGS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

run: all
	./$(TARGET) ../weights ../tests/test_vectors/sample_tokens.txt 4

app: all
	cd ../backend && PORT=$(PORT) $(PYTHON) -B app.py

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all run app clean
