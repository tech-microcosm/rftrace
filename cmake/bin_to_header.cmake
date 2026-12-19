# CMake helper invoked at build time to embed a binary .spv/.optixir file as a C++ header.
# Usage: cmake -DIN_FILE=... -DOUT_FILE=... -DSYMBOL=... [-DNAMESPACE=...] -P bin_to_header.cmake
if(NOT DEFINED NAMESPACE)
    set(NAMESPACE "rftrace_optix")
endif()

file(READ "${IN_FILE}" _hex HEX)
string(LENGTH "${_hex}" _hex_len)
math(EXPR _byte_len "${_hex_len} / 2")

# Insert "0x" and ", " between every two hex characters.
string(REGEX REPLACE "([0-9a-fA-F][0-9a-fA-F])" "0x\\1," _bytes "${_hex}")

file(WRITE "${OUT_FILE}"
"#pragma once\n#include <cstddef>\nnamespace ${NAMESPACE} {\n"
"inline constexpr unsigned char ${SYMBOL}[] = {\n${_bytes}\n};\n"
"inline constexpr std::size_t ${SYMBOL}_size = ${_byte_len};\n"
"} // namespace ${NAMESPACE}\n"
)
