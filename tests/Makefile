# Unit tests for the buffer-aware policy header added by the server patch.
CXX ?= g++
CXXFLAGS ?= -std=c++17 -Wall -Wextra -O1
INC = -I../third_party/llama.cpp/tools/server

test: test_policy
	./test_policy

test_policy: test_policy.cpp ../third_party/llama.cpp/tools/server/server-buffer-aware.h
	$(CXX) $(CXXFLAGS) $(INC) -o $@ $<

clean:
	rm -f test_policy
.PHONY: test clean
