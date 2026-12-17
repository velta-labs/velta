# Apple Metal plugin. The shaders are embedded with #embed, so the dylib is self-contained.
# #embed needs Clang 19 or later (Apple clang 17, Xcode 16.3). Tested with Apple clang 21.0.0.
CXX = clang++
FLAGS = -std=c++17 -O3 -fobjc-arc -fPIC -fvisibility=hidden -Wall -Wextra -Werror
RUNTIME = ../../runtime
include $(RUNTIME)/abi.mk

libvelta_metal.dylib: backend.mm abi.hpp shaders.metal $(ABI_DEPS) Makefile
	$(CXX) $(FLAGS) $(ABI_FLAGS) -dynamiclib -install_name @rpath/libvelta_metal.dylib -I$(RUNTIME) \
		backend.mm -framework Metal -framework Foundation -o $@.$$$$ && mv $@.$$$$ $@

.PHONY: clean
clean:
	rm -f libvelta_metal.dylib libvelta_metal.dylib.[0-9]*
