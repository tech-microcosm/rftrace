#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <stdexcept>

#include "optix/optix_backend.hpp"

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

NB_MODULE(_optix, m) {
    m.doc() = "RFTrace native NVIDIA OptiX 9.1 GPU acceleration backend (nanobind, zero-copy NumPy)";
    nb::module_::import_("rftrace._core");

    nb::class_<OptiXConfig>(m, "OptiXConfig")
        .def(nb::init<>())
        .def_rw("build_preference", &OptiXConfig::build_preference)
        .def_rw("compact", &OptiXConfig::compact)
        .def_rw("max_rays_per_launch", &OptiXConfig::max_rays_per_launch)
        .def_rw("ray_budget_bytes", &OptiXConfig::ray_budget_bytes)
        .def_rw("max_vram_bytes", &OptiXConfig::max_vram_bytes)
        .def_rw("validation_mode", &OptiXConfig::validation_mode);

    nb::class_<OptiXBackend>(m, "OptiXSession")
        .def(nb::init<const OptiXConfig&>(), nb::arg("config") = OptiXConfig())
        .def(
            "build",
            [](OptiXBackend& self, ConstFloat2D vertices, ConstUint2D indices,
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
        .def("clear", &OptiXBackend::clear)
        .def("release_ray_buffers", &OptiXBackend::release_ray_buffers)
        .def("has_scene", &OptiXBackend::has_scene)
        .def("resident_device_bytes", &OptiXBackend::resident_device_bytes)
        .def("capabilities", &OptiXBackend::capabilities)
        .def("last_build_stats", &OptiXBackend::last_build_stats)
        .def(
            "closest_hit_into",
            [](const OptiXBackend& self, ConstFloat2D origins, ConstFloat2D directions,
               ConstFloat1D tmin, ConstFloat1D tmax, MutFloat1D out_t, MutInt1D out_prim,
               MutInt1D out_geom, MutFloat1D out_u, MutFloat1D out_v) {
                const RayBatchView rays = make_ray_view(origins, directions, tmin, tmax);
                const std::size_t n = rays.count;
                if (out_t.shape(0) != n || out_prim.shape(0) != n || out_geom.shape(0) != n ||
                    out_u.shape(0) != n || out_v.shape(0) != n) {
                    throw std::invalid_argument("output arrays must have shape (R,)");
                }
                ClosestHitView out{out_t.data(), out_prim.data(), out_geom.data(), out_u.data(),
                                   out_v.data()};
                nb::gil_scoped_release release;
                return self.closest_hit(rays, out);
            },
            nb::arg("origins"), nb::arg("directions"), nb::arg("tmin"), nb::arg("tmax"),
            nb::arg("out_t"), nb::arg("out_prim"), nb::arg("out_geom"), nb::arg("out_u"),
            nb::arg("out_v"))
        .def(
            "any_hit_into",
            [](const OptiXBackend& self, ConstFloat2D origins, ConstFloat2D directions,
               ConstFloat1D tmin, ConstFloat1D tmax, MutBool1D out_hit) {
                const RayBatchView rays = make_ray_view(origins, directions, tmin, tmax);
                if (out_hit.shape(0) != rays.count) {
                    throw std::invalid_argument("out_hit must have shape (R,)");
                }
                static_assert(sizeof(bool) == sizeof(uint8_t), "bool must be 1 byte");
                AnyHitView out{reinterpret_cast<uint8_t*>(out_hit.data())};
                nb::gil_scoped_release release;
                return self.any_hit(rays, out);
            },
            nb::arg("origins"), nb::arg("directions"), nb::arg("tmin"), nb::arg("tmax"),
            nb::arg("out_hit"));
}
