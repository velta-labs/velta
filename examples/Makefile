ifeq ($(shell uname -s),Darwin)
LIB := libvelta.1.dylib
RPATH := @loader_path
else
LIB := libvelta.so.1
RPATH := $$ORIGIN
endif

cpp_minimal: cpp_minimal.cpp cpp_options.h ../runtime/velta.h ../runtime/$(LIB)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I../runtime $< \
		../runtime/$(LIB) -Wl,-rpath,'$(RPATH)/../runtime' -o $@

.PHONY: runtime clean
../runtime/$(LIB): runtime
runtime:
	$(MAKE) -C ../runtime $(LIB)

clean:
	rm -f cpp_minimal
