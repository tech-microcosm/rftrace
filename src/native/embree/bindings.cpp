#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "embree/embree_backend.hpp"

namespace nb = nanobind;
using namespace rftrace;

namespace {

using ConstFloat2D = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstFloat1D = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstUint2D = nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using ConstUint1D = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

using MutFloat1D = nb::ndarray<float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutInt1D = nb::ndarray<int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutBool1D = nb::ndarray<bool, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

RayBatchView make_ray_view(const ConstFloat2D& origins,
                           const ConstFloat2D& directions,
                           const ConstFloat1D& tmin,
                           const ConstFloat1D& tmax) {
    const std::size_t n = origins.shape(0);
    if (origins.shape(1) != 3 || directions.shape(0) != n || directions.shape(1) != 3) {
        throw std::invalid_argument("origins and directions must have shape (R, 3)");
    }
    if (tmin.shape(0) != n || tmax.shape(0) != n) {
        throw std::invalid_argument("tmin and tmax must have shape (R,)");
    }
    return RayBatchView{origins.data(), directions.data(), tmin.data(), tmax.data(), n};
}

}  // namespace

NB_MODULE(_embree, m) {
    m.doc() = "RFTrace native Embree 4 acceleration backend (nanobind, zero-copy NumPy)";
    nb::module_::import_("rftrace._core");

    nb::class_<EmbreeConfig>(m, "EmbreeConfig")
        .def(nb::init<>())
        .def_rw("build_quality", &EmbreeConfig::build_quality)
        .def_rw("robust", &EmbreeConfig::robust)
        .def_rw("compact", &EmbreeConfig::compact)
        .def_rw("num_threads", &EmbreeConfig::num_threads)
        .def_rw("packet_size", &EmbreeConfig::packet_size)
        .def_rw("coherent_hint", &EmbreeConfig::coherent_hint)
        .def_rw("max_memory_bytes", &EmbreeConfig::max_memory_bytes);

    nb::class_<EmbreeBackend>(m, "EmbreeSession")
        .def(nb::init<const EmbreeConfig&>(), nb::arg("config") = EmbreeConfig())
        .def(
            "build",
            [](EmbreeBackend& self, ConstFloat2D vertices, ConstUint2D indices,
               ConstUint1D geom_ids) {
                if (vertices.shape(1) != 3) {
                    throw std::invalid_argument("vertices must have shape (N, 3)");
                }
                if (indices.shape(1) != 3) {
                    throw std::invalid_argument("indices must have shape (M, 3)");
                }
                if (geom_ids.shape(0) != indices.shape(0)) {
                    throw std::invalid_argument("geom_ids must have shape (M,)");
                }
                const float* v = vertices.data();
                const uint32_t* idx = indices.data();
                const uint32_t* gids = geom_ids.data();
                const std::size_t nv = vertices.shape(0);
                const std::size_t nt = indices.shape(0);
                nb::gil_scoped_release release;
                return self.build(v, nv, idx, nt, gids);
            },
            nb::arg("vertices"), nb::arg("indices"), nb::arg("geom_ids"))
        .def("clear", &EmbreeBackend::clear)
        .def("has_scene", &EmbreeBackend::has_scene)
        .def("capabilities", &EmbreeBackend::capabilities)
        .def("last_build_stats", &EmbreeBackend::last_build_stats)
        .def(
            "closest_hit_into",
            [](const EmbreeBackend& self, ConstFloat2D origins, ConstFloat2D directions,
               ConstFloat1D tmin, ConstFloat1D tmax, MutFloat1D out_t, MutInt1D out_prim,
               MutInt1D out_geom, MutFloat1D out_u, MutFloat1D out_v, int packet_size,
               std::optional<bool> coherent_hint) {
                const RayBatchView rays = make_ray_view(origins, directions, tmin, tmax);
                const std::size_t n = rays.count;
                if (out_t.shape(0) != n || out_prim.shape(0) != n || out_geom.shape(0) != n ||
                    out_u.shape(0) != n || out_v.shape(0) != n) {
                    throw std::invalid_argument("output arrays must have shape (R,)");
                }
                ClosestHitView out{out_t.data(), out_prim.data(), out_geom.data(), out_u.data(),
                                   out_v.data()};
                const int coh = coherent_hint.has_value() ? (*coherent_hint ? 1 : 0) : -1;
                nb::gil_scoped_release release;
                return self.closest_hit(rays, out, packet_size, coh);
            },
            nb::arg("origins"), nb::arg("directions"), nb::arg("tmin"), nb::arg("tmax"),
            nb::arg("out_t"), nb::arg("out_prim"), nb::arg("out_geom"), nb::arg("out_u"),
            nb::arg("out_v"), nb::arg("packet_size") = 0, nb::arg("coherent_hint") = std::nullopt)
        .def(
            "any_hit_into",
            [](const EmbreeBackend& self, ConstFloat2D origins, ConstFloat2D directions,
               ConstFloat1D tmin, ConstFloat1D tmax, MutBool1D out_hit, int packet_size,
               std::optional<bool> coherent_hint) {
                const RayBatchView rays = make_ray_view(origins, directions, tmin, tmax);
                if (out_hit.shape(0) != rays.count) {
                    throw std::invalid_argument("out_hit must have shape (R,)");
                }
                static_assert(sizeof(bool) == sizeof(uint8_t), "bool must be 1 byte");
                AnyHitView out{reinterpret_cast<uint8_t*>(out_hit.data())};
                const int coh = coherent_hint.has_value() ? (*coherent_hint ? 1 : 0) : -1;
                nb::gil_scoped_release release;
                return self.any_hit(rays, out, packet_size, coh);
            },
            nb::arg("origins"), nb::arg("directions"), nb::arg("tmin"), nb::arg("tmax"),
            nb::arg("out_hit"), nb::arg("packet_size") = 0,
            nb::arg("coherent_hint") = std::nullopt);
}
