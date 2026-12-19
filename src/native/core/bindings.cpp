#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "core/types.hpp"

namespace nb = nanobind;
using namespace rftrace;

NB_MODULE(_core, m) {
    m.doc() = "Shared RFTrace native backend descriptors and timing stats";

    nb::class_<Capabilities>(m, "Capabilities")
        .def_ro("backend_name", &Capabilities::backend_name)
        .def_ro("backend_version", &Capabilities::backend_version)
        .def_ro("device_type", &Capabilities::device_type)
        .def_ro("precision", &Capabilities::precision)
        .def_ro("two_sided", &Capabilities::two_sided)
        .def_ro("watertight", &Capabilities::watertight)
        .def_ro("supports_closest_hit", &Capabilities::supports_closest_hit)
        .def_ro("supports_any_hit", &Capabilities::supports_any_hit)
        .def_ro("supports_packet_rays", &Capabilities::supports_packet_rays)
        .def_ro("supports_analytic_spheres", &Capabilities::supports_analytic_spheres)
        .def_ro("max_threads", &Capabilities::max_threads)
        .def_ro("detail", &Capabilities::detail);

    nb::class_<BuildStats>(m, "BuildStats")
        .def_ro("build_time_s", &BuildStats::build_time_s)
        .def_ro("upload_time_s", &BuildStats::upload_time_s)
        .def_ro("device_init_time_s", &BuildStats::device_init_time_s)
        .def_ro("accel_bytes", &BuildStats::accel_bytes)
        .def_ro("peak_build_bytes", &BuildStats::peak_build_bytes)
        .def_ro("num_vertices", &BuildStats::num_vertices)
        .def_ro("num_triangles", &BuildStats::num_triangles)
        .def_ro("timing_method", &BuildStats::timing_method);

    nb::class_<QueryStats>(m, "QueryStats")
        .def_ro("traversal_time_s", &QueryStats::traversal_time_s)
        .def_ro("end_to_end_time_s", &QueryStats::end_to_end_time_s)
        .def_ro("h2d_time_s", &QueryStats::h2d_time_s)
        .def_ro("d2h_time_s", &QueryStats::d2h_time_s)
        .def_ro("num_rays", &QueryStats::num_rays)
        .def_ro("num_hits", &QueryStats::num_hits)
        .def_ro("device_peak_bytes", &QueryStats::device_peak_bytes)
        .def_ro("num_threads", &QueryStats::num_threads)
        .def_ro("packet_size", &QueryStats::packet_size)
        .def_ro("coherent_hint", &QueryStats::coherent_hint)
        .def_ro("query_type", &QueryStats::query_type)
        .def_ro("timing_method", &QueryStats::timing_method);
}
