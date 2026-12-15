#include <Kokkos_Core.hpp>
extern "C" void akol_init() { if (!Kokkos::is_initialized()) Kokkos::initialize(); }
